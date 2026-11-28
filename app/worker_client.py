from __future__ import annotations

import json
import socket
import time
from pathlib import Path


class WorkerError(RuntimeError):
    """Raised when the resident inference worker cannot be reached."""


def request_worker(socket_path: Path, payload: dict, timeout: float = 28.0) -> dict:
    """Send one JSON-line request to the Linux ROCm worker.

    The competition container runs Linux and uses a Unix-domain socket. Windows
    is supported for local parsing/retrieval tests, but Python on Windows does
    not expose ``socket.AF_UNIX`` on all supported builds. Fail with a useful
    application error instead of leaking AttributeError from socket.socket().
    """
    if not hasattr(socket, "AF_UNIX"):
        raise WorkerError(
            "Unix-domain sockets are unavailable on this platform; run the "
            "resident model worker and inference client inside the Linux ROCm "
            "competition container. Windows supports local non-GPU tests only."
        )

    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(socket_path))
            sock.sendall(data)
            with sock.makefile("rb") as stream:
                line = stream.readline()
    except OSError as exc:
        raise WorkerError(f"resident model worker unavailable: {exc}") from exc

    if not line:
        raise WorkerError("worker closed the connection without a response")
    try:
        result = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkerError("worker returned malformed JSON") from exc
    if not isinstance(result, dict):
        raise WorkerError("worker response must be a JSON object")
    if result.get("error"):
        raise WorkerError(str(result["error"]))
    return result


def wait_for_worker(socket_path: Path, timeout_s: int = 420) -> None:
    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        try:
            response = request_worker(socket_path, {"op": "health"}, timeout=3)
            if response.get("ready") and response.get("device") == "cuda:0":
                return
            last_error = f"worker not ready: {response}"
        except WorkerError as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"model worker did not become ready within {timeout_s}s: {last_error}")
