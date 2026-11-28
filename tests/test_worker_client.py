import json
import socket
import threading

import pytest

from app.worker_client import request_worker, WorkerError


@pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX"),
    reason="Unix-domain socket integration is exercised inside the Linux ROCm container",
)
def test_request_worker_sends_json_line_and_reads_response(tmp_path):
    sock_path = tmp_path / "worker.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)

    def run():
        conn, _ = server.accept()
        with conn:
            data = b""
            while not data.endswith(b"\n"):
                part = conn.recv(4096)
                if not part:
                    break
                data += part
            req = json.loads(data)
            conn.sendall(
                json.dumps(
                    {"ready": True, "echo": req["op"], "device": "cuda:0"}
                ).encode() + b"\n"
            )
        server.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    result = request_worker(sock_path, {"op": "health"})
    thread.join(timeout=2)
    assert result["ready"] is True and result["echo"] == "health"


def test_request_worker_reports_missing_socket_or_unsupported_platform(tmp_path):
    if not hasattr(socket, "AF_UNIX"):
        with pytest.raises(WorkerError, match="Unix-domain sockets are unavailable"):
            request_worker(tmp_path / "missing.sock", {"op": "health"}, timeout=0.1)
    else:
        with pytest.raises(WorkerError, match="unavailable"):
            request_worker(tmp_path / "missing.sock", {"op": "health"}, timeout=0.1)
