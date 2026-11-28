# syntax=docker/dockerfile:1.7
# Mandatory AMD AI League Match 3 base image. Do not change this FROM line.
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

ENV PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/models/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt

# Bake all model files into the image while the build has network access.
# The grader's runtime has NO outbound network route.
RUN python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen3-VL-4B-Instruct",
    local_dir="/models/qwen3-vl-4b-instruct",
)
PY

ENV MC3_MODEL_DIR=/models/qwen3-vl-4b-instruct \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY app/ /app/
COPY tools/ /app/tools/
COPY sample-questions.json /app/sample-questions.json
RUN mkdir -p /app/index /app/output /tmp && chmod -R a+rX /app /models

# Harness execs app.py in two forms; container itself only needs to stay alive.
CMD ["sleep", "infinity"]
