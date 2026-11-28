from __future__ import annotations
import os
from pathlib import Path

APP_ROOT = Path(os.environ.get("MC3_APP_ROOT", "/app"))
MODEL_DIR = Path(os.environ.get("MC3_MODEL_DIR", "/models/qwen3-vl-4b-instruct"))
INDEX_DIR = Path(os.environ.get("MC3_INDEX_DIR", str(APP_ROOT / "index")))
OUTPUT_DIR = Path(os.environ.get("MC3_OUTPUT_DIR", str(APP_ROOT / "output")))
SOCKET_PATH = Path(os.environ.get("MC3_SOCKET_PATH", "/tmp/mc3-rag-worker.sock"))
WORKER_LOG = Path(os.environ.get("MC3_WORKER_LOG", str(OUTPUT_DIR / "worker.log")))
WORKER_STARTUP_TIMEOUT_S = int(os.environ.get("MC3_WORKER_STARTUP_TIMEOUT_S", "420"))
MAX_CONTEXT_CHARS = int(os.environ.get("MC3_MAX_CONTEXT_CHARS", "11000"))
MAX_RETRIEVED_CHUNKS = int(os.environ.get("MC3_MAX_RETRIEVED_CHUNKS", "8"))
MODEL_ID = os.environ.get("MC3_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")
