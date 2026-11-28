# AMD AI League — Match 3: Offline Multimodal RAG

An evidence-grounded retrieval-augmented generation container for the AMD AI League Retrieval-Augmented Generation match. It indexes a mixed corpus once, then answers ten questions in separate short-lived CLI processes while a resident Qwen3-VL model stays loaded on the AMD GPU behind a local Unix socket.

> **Important:** Local unit tests do not validate ROCm, GPU VRAM, OCR quality, image size or the competition harness. Final validation requires an approved AMD GPU running the exact mandated base image.

## Challenge contract at a glance

- Base image must be exactly `rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0`.
- Startup plus model load plus `--index`: at most 600 seconds.
- Each query invocation: at most 30 seconds.
- Ten-query run: at most 600 seconds after startup.
- Uncompressed image size: at most 60 GiB.
- Actual GPU use: peak VRAM between 1 and 48 GiB (upper tolerance as specified by the contract).
- No outbound network during evaluation. Model weights must be baked into the image.
- Output: `/app/output/<query-id>_output.json` with `answer` (string), `citations` (list of corpus-relative paths), and `confidence` (number).
- A refusal is `{"answer":"","citations":[],"confidence":0.0}`. Do not guess.

## Why this architecture

1. `--index /app/corpus` starts a resident Qwen3-VL-4B-Instruct worker on `cuda:0` (ROCm exposes its HIP device through PyTorch's CUDA API), verifies GPU use, and parses the complete corpus.
2. Text formats are parsed locally: PDF, DOCX, XLSX, CSV, TXT, LOG and Python source.
3. PNG/JPG files and scanned PDF pages are transcribed by the resident vision-language model during indexing.
4. A persisted sparse BM25 index is built. It excludes withdrawn/superseded documents by default, chunks CSV/XLSX records separately, and catches errors per file so one encrypted, unreadable or unsupported file cannot abort the walk.
5. Every later `--query` process reads the persisted index, retrieves evidence and sends it to the already-resident worker. Log-to-root-cause questions use a log-first, exact-ticket second hop; direct ticket lookups do not add unnecessary sources.
6. The model must return a JSON answer and the *minimal necessary exact citation set*. The application filters citations to retrieved corpus-relative paths, requires the normalised answer value to occur in at least one cited retrieved text/OCR chunk, and refuses when evidence is absent. This literal-support guard is conservative but is not a full semantic entailment proof.

The model is `Qwen/Qwen3-VL-4B-Instruct`; the container pins `transformers==5.24.1`, a published release dated November 24, 2026. The Hugging Face repository currently lists approximately 8.89 GB of model files, leaving room under the 60 GiB uncompressed image ceiling alongside the mandated ~29.2 GiB base, but the final image size must still be measured. Model size is not a substitute for a measured Docker history/image size.

## Local development on Windows

Your Ryzen 5 5600G / 8 GB RAM desktop is suitable for parsing, tests, retrieval development and Git. It is **not** a supported ROCm target for this model, so do not try to load Qwen3-VL locally.

```powershell
Set-Location D:\RWZ
Expand-Archive -LiteralPath "$HOME\Downloads\amd-ai-league-rag.zip" -DestinationPath D:\RWZ -Force
Set-Location D:\RWZ\amd-ai-league-rag
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-test.txt
$testTemp = Join-Path $PWD ".venv\pytest-temp"
New-Item -ItemType Directory -Force -Path $testTemp | Out-Null
$env:TEMP = (Resolve-Path $testTemp).Path
$env:TMP = $env:TEMP
python -m pytest -q --basetemp "$env:TEMP\pytest-run"
```

The Windows test suite uses mocked image/model calls. The current local suite contains 40 tests and includes deterministic retrieval smoke tests over all ten sample questions; image text is injected in those tests, so they do not measure real VLM OCR accuracy. The sample corpus and `sample-questions.json` are provided in `sample-data/` for parser/retrieval checks. The sample answers must never be hardcoded into `app/`.

## GitHub workflow

Create an **empty public repository** named `amd-ai-league-rag` under your `FayroSyrup` account. Do not add a README, license or .gitignore on GitHub. Then:

```powershell
git init -b main
git config user.name "Fayroz Tasnim Rowza"
git config user.email "fayroztasnim@gmail.com"
git remote add origin https://github.com/FayroSyrup/amd-ai-league-rag.git
.\scripts\push-milestones.ps1
```

The script runs tests before each milestone, creates a focused commit and immediately pushes it. If a test or push fails, it stops. Fix the issue and rerun it; completed commits are detected and not recreated.

## AMD GPU / Docker workflow

The Dockerfile downloads the public model during **image build**, when network access is available. Evaluation has no outbound network. No model download occurs at runtime.

```bash
# On an approved AMD GPU Linux environment with Docker and network access:
docker build --progress=plain -t ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1 .

# Check uncompressed size (the challenge limit is 60 GiB):
docker history --no-trunc --format '{{.Size}}' ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1

docker run -d --name mc3-rag --network none --device=/dev/kfd --device=/dev/dri --ipc=host --group-add video --cap-drop DAC_OVERRIDE ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1

# Copy sample corpus in and build the index (startup/index budget: 600 s):
docker exec mc3-rag mkdir -p /app/corpus /app/output
docker cp sample-data/mc3-corpus/. mc3-rag:/app/corpus/
# Enforce the unreadable-file case in the Linux container (Windows chmod is ineffective).
docker exec mc3-rag chmod 000 /app/corpus/vendor/internal_audit.txt

# Verify this process sees a real ROCm GPU before spending time indexing.
docker exec mc3-rag python3 /app/tools/verify_rocm.py

# Index once; this loads the model and uses it to OCR image files.
docker exec mc3-rag python3 /app/app.py --index /app/corpus

# Example query:
docker exec mc3-rag python3 /app/app.py --corpus /app/corpus --query-id query_01 --query "What is the maximum junction temperature of the TQ-40?"
docker exec mc3-rag cat /app/output/query_01_output.json

# Benchmark all ten public sample questions:
docker exec mc3-rag python3 /app/tools/benchmark_sample.py --corpus /app/corpus --questions /app/sample-questions.json

# Run the provided contract self-check on the image:
python3 selfcheck.py ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1 sample-data/mc3-corpus

docker rm -f mc3-rag
```

The Docker run above is an example for a Linux AMD host. The actual AMD League environment may provide the device bindings differently; follow its host instructions. Do not run this on the Windows desktop and infer GPU readiness from a container that has no AMD device.

## Submission

1. Ensure the real AMD GPU is detected (`torch.cuda.is_available()` is true and `torch.version.hip` is populated).
2. Ensure `amd-smi` shows genuine model VRAM use in the required range; do not allocate dummy VRAM.
3. Complete index + ten-query benchmark within the limits.
4. Run the official `selfcheck.py`.
5. Push the image to a public registry (GHCR is suitable) and submit the image reference through the LabLab Match 3 submission form.
6. Keep a copy of logs, image digest, sample benchmark report and submission confirmation.

## Full step-by-step runbook

See [`docs/submission-runbook.md`](docs/submission-runbook.md) for the complete Windows setup, commit/push sequence, AMD GPU commands, benchmark, Docker checks and LabLab submission steps.

## Limits and known uncertainties

- We cannot validate actual model inference, image OCR quality, ROCm runtime, container image size or performance on a non-AMD host. These are explicit final gates, not implied by unit tests.
- The sample questions are only a smoke benchmark. The graded corpus and questions are different and harder.
- The unreadable file test must be run on Linux with the relevant capability dropped. Windows `chmod` does not enforce POSIX mode bits.
- The encrypted PDF is deliberately not opened or decrypted. Its only-answer question must be refused with an empty answer and empty citations.
