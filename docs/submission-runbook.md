# Match 3 — complete build, GPU validation and submission runbook

This project is split into two phases:

- **Windows/local phase:** source code, parsing, retrieval, tests, Git commits and pushes. No AMD GPU is needed.
- **AMD Linux GPU phase:** real Qwen3-VL inference, image OCR, container build, VRAM/timing validation and final registry submission. A real supported ROCm GPU is mandatory for the challenge.

Your Ryzen 5 5600G integrated Radeon is not a supported ROCm target for this model. The current Windows environment is therefore not suitable for the GPU phase.

## A. Windows local setup

From PowerShell after downloading and extracting the project into `D:\RWZ\amd-ai-league-rag`:

```powershell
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
python app\app.py --help
```

Expected local result: **40 passed**. The vision model is mocked in these tests; that result does not validate OCR accuracy, ROCm, GPU VRAM or the Docker image. Do not run `tools/verify_rocm.py` on your Windows desktop; it is intended for the ROCm container on a supported AMD GPU host.

## B. Create the public GitHub repository and push milestone commits

1. Create an **empty public** repository named `amd-ai-league-rag` under `FayroSyrup`. Do not add a README, license or `.gitignore` on GitHub.
2. In PowerShell at the project root, run:

```powershell
git init -b main
git config user.name "Fayroz Tasnim Rowza"
git config user.email "fayroztasnim@gmail.com"
git remote add origin https://github.com/FayroSyrup/amd-ai-league-rag.git
.\scripts\push-milestones.ps1
```

The script runs the full local tests before each milestone, stages only that milestone's files, commits, and immediately pushes to `origin/main`. It stops if tests or a push fail. If interrupted, rerun it after fixing the issue; completed commits are not recreated. Confirm the final result with:

```powershell
git status
git log --oneline --decorate -10
```

## C. What still requires an approved AMD GPU

The following cannot be validated on your current PC:

1. Loading Qwen3-VL on ROCm/HIP.
2. OCR transcription of the supplied PNG/JPG and any scanned PDF pages.
3. The resident-worker lifecycle and fresh-process query behaviour on the real harness.
4. Peak VRAM within 1–48 GiB.
5. Startup/index within 600 seconds, each query within 30 seconds and all ten queries within 600 seconds.
6. Uncompressed Docker image size at or below 60 GiB.
7. Offline execution with `--network none` and the actual unreadable-file permission case.

**GPU access status:** the dedicated League notebook portal has shown “No hackathon ongoing currently” in your account, while your Developer Cloud Droplet page showed no GPUs available and no editable region selector. LabLab was emailed at `community@lablab.build` to ask for an approved route. Do not launch a paid Droplet or add a payment method just to try to bypass the capacity message. Resume this section when LabLab or AMD provides an approved, working AMD GPU environment.

## D. Build and test on an approved Linux AMD GPU host

First verify the host exposes an AMD GPU and Docker. On the host (not in Windows PowerShell):

```bash
ls -l /dev/kfd /dev/dri
amd-smi list
```

Clone the public repository and enter it:

```bash
git clone https://github.com/FayroSyrup/amd-ai-league-rag.git
cd amd-ai-league-rag
```

Build the image while network access is available. The `FROM` line must remain exactly as specified in the Dockerfile; the model weights are downloaded at build time and baked into the image.

```bash
docker build --progress=plain -t ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1 .
```

Check the image's uncompressed size (the `Size` field from `docker image inspect` is in bytes):

```bash
docker image inspect --format '{{.Size}}' ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1
docker history --no-trunc ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1
```

The image must be no larger than 60 GiB uncompressed. Do not infer compliance from the compressed download size.

Start the container with networking disabled and the real AMD device nodes exposed:

```bash
docker run -d \
  --name mc3-rag \
  --network none \
  --device=/dev/kfd \
  --device=/dev/dri \
  --ipc=host \
  --group-add video \
  --cap-drop DAC_OVERRIDE \
  ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1
```

Copy the supplied sample corpus in, recreate its unreadable file, verify ROCm, then index exactly once:

```bash
docker exec mc3-rag mkdir -p /app/corpus /app/output
docker cp sample-data/mc3-corpus/. mc3-rag:/app/corpus/
docker exec mc3-rag chmod 000 /app/corpus/vendor/internal_audit.txt
docker exec mc3-rag python3 /app/tools/verify_rocm.py
docker exec mc3-rag python3 /app/app.py --index /app/corpus
```

While indexing and answering queries, monitor real used VRAM from a second host terminal:

```bash
watch -n1 'amd-smi metric --mem | grep USED_VRAM'
```

The measured **peak used VRAM** must be at least 1 GiB and no more than the 48 GiB ceiling plus the contract's stated tolerance. Do not create a dummy allocation; only real model inference counts.

Run all ten public smoke questions. The script starts a fresh Python process per query, checks answer and exact citation sets, removes stale outputs, records latencies and enforces the 600-second total budget:

```bash
docker exec mc3-rag python3 /app/tools/benchmark_sample.py \
  --corpus /app/corpus \
  --questions /app/sample-questions.json
```

The sample kit expects **10/10** for its public test set. This is a smoke test only; the graded corpus and questions are different and harder.

Run the supplied contract self-check from the host, with Docker access and the AMD device nodes present:

```bash
python3 selfcheck.py ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1 sample-data/mc3-corpus
```

The self-check starts a clean no-network container, copies the sample corpus, sets the unreadable file mode, runs `--index`, runs one query and validates its output contract. It does not replace the full ten-question benchmark or your `amd-smi` monitoring.

After collecting the logs and benchmark report, stop and remove the test container:

```bash
docker rm -f mc3-rag
```

## E. Publish the image and submit Match 3

For GHCR, create a GitHub Personal Access Token with package-write permission. Keep it private; never commit it to Git. Log in from the AMD GPU host:

```bash
echo "$GHCR_PAT" | docker login ghcr.io -u FayroSyrup --password-stdin
docker push ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1
docker inspect --format='{{index .RepoDigests 0}}' ghcr.io/fayrosyrup/amd-ai-league-rag:mc3-v1
```

Make the GitHub Container Registry package public in its package settings and verify that it can be pulled without authentication from another session. Record the immutable digest.

Then open the [AMD AI League event page](https://lablab.build/ai-hackathons/amd-lablab-ai-academy-challenge), open **Match 3 — Retrieval-Augmented Generation**, and submit the public Docker image reference (preferably the immutable digest if the form accepts it). Keep the submission confirmation and the exact image tag/digest.

Do not claim Match 3 is submitted until LabLab confirms the submission. A passing local test suite or a public GitHub repository is not the same as a valid container submission.

## F. Submission stop/go checklist

- [ ] Exact mandated ROCm base image and its layers preserved.
- [ ] Model weights baked into the image; no network at evaluation.
- [ ] Real HIP GPU detected; CPU fallback is rejected.
- [ ] Real peak VRAM is within the required band.
- [ ] All image OCR and mixed-document formats work.
- [ ] Withdrawn revision excluded; current revision used.
- [ ] Permission-denied, encrypted PDF, unknown binary and empty folder do not abort indexing.
- [ ] Multi-hop answer cites both necessary files; direct lookups do not over-cite.
- [ ] Unanswerable encrypted-file question returns empty answer and empty citations.
- [ ] Public sample benchmark is 10/10 and within the time budget.
- [ ] Docker image uncompressed size <=60 GiB.
- [ ] Full `selfcheck.py` passes on the AMD GPU host.
- [ ] Public registry image is pullable and its digest recorded.
- [ ] LabLab submission confirmation received.
