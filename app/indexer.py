from __future__ import annotations
import os
import subprocess
import sys
import time
from pathlib import Path
if __package__:
    from .config import INDEX_DIR, MODEL_DIR, OUTPUT_DIR, SOCKET_PATH, WORKER_LOG, WORKER_STARTUP_TIMEOUT_S
    from .parsers import ParseError, parse_file
    from .retrieval import chunk_document, save_index, Chunk
    from .worker_client import request_worker, wait_for_worker, WorkerError
else:  # imported by app.py executed as a file
    from config import INDEX_DIR, MODEL_DIR, OUTPUT_DIR, SOCKET_PATH, WORKER_LOG, WORKER_STARTUP_TIMEOUT_S
    from parsers import ParseError, parse_file
    from retrieval import chunk_document, save_index, Chunk
    from worker_client import request_worker, wait_for_worker, WorkerError


def ensure_worker() -> None:
    """Start the single resident model worker if it is not already responding."""
    try:
        wait_for_worker(SOCKET_PATH, timeout_s=2)
        return
    except Exception:
        pass
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
    log_handle = WORKER_LOG.open("a", encoding="utf-8")
    worker_script = Path(__file__).with_name("worker.py")
    command = [sys.executable, str(worker_script), "--serve", "--socket", str(SOCKET_PATH), "--model-dir", str(MODEL_DIR)]
    subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log_handle, stderr=subprocess.STDOUT,
                     start_new_session=True, close_fds=True, cwd="/app")
    wait_for_worker(SOCKET_PATH, timeout_s=WORKER_STARTUP_TIMEOUT_S)


def index_corpus(corpus: Path, *, start_model: bool = True, image_extractor=None) -> dict:
    corpus = corpus.resolve()
    if not corpus.is_dir():
        raise NotADirectoryError(f"corpus directory does not exist: {corpus}")
    if start_model:
        ensure_worker()
        image_extractor = image_extractor or (lambda p: request_worker(SOCKET_PATH, {"op": "extract_image", "image_path": str(p)}, timeout=28).get("text", ""))
    chunks: list[Chunk] = []
    errors: list[dict] = []
    parsed = 0
    files_seen = 0
    for current, dirs, files in os.walk(corpus, topdown=True, onerror=lambda e: errors.append({"path": str(getattr(e, "filename", "?")), "error": str(e)})):
        dirs.sort()
        files.sort()
        for name in files:
            path = Path(current) / name
            files_seen += 1
            try:
                doc = parse_file(path, corpus, image_extractor=image_extractor)
                doc_chunks = chunk_document(doc)
                chunks.extend(doc_chunks)
                parsed += 1
            except Exception as exc:
                # Catch every file error; the rest of the corpus must still index.
                errors.append({"path": path.relative_to(corpus).as_posix(), "error": f"{type(exc).__name__}: {exc}"})
    report = {"files_seen": files_seen, "files_parsed": parsed, "chunks": len(chunks),
              "errors": errors, "model": "Qwen/Qwen3-VL-4B-Instruct", "index_version": 1}
    save_index(INDEX_DIR, chunks, report)
    return report
