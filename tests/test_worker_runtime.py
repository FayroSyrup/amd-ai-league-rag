from contextlib import nullcontext

from app.worker import QwenRuntime


class FakeTensor:
    def __init__(self, values=None, shape=(1, 2)):
        self.values = values or [1, 2]
        self.shape = shape
        self.device = None

    def to(self, device):
        self.device = device
        return self


class FakeBatch:
    def __init__(self, sequence):
        self.sequence = sequence

    def __getitem__(self, index):
        assert index == 0
        return self.sequence


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return FakeBatch([1, 2, 3, 4])


class FakeProcessor:
    def __init__(self):
        self.kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return {
            "input_ids": FakeTensor(shape=(1, 2)),
            "token_type_ids": FakeTensor(shape=(1, 2)),
            "pixel_values": FakeTensor(shape=(1, 3)),
        }

    def decode(self, token_ids, **kwargs):
        assert token_ids == [3, 4]
        return "ready"


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


def test_generate_drops_token_type_ids_and_moves_model_inputs():
    runtime = QwenRuntime.__new__(QwenRuntime)
    runtime.processor = FakeProcessor()
    runtime.model = FakeModel()
    runtime.torch = FakeTorch()
    runtime.device = "cuda:0"

    result = runtime._generate([{"role": "user", "content": "test"}], max_new_tokens=4)

    assert result == "ready"
    assert "token_type_ids" not in runtime.model.kwargs
    assert runtime.model.kwargs["input_ids"].device == "cuda:0"
    assert runtime.model.kwargs["pixel_values"].device == "cuda:0"
    assert runtime.model.kwargs["max_new_tokens"] == 4


def test_serve_fails_early_with_clear_message_when_unix_server_unavailable(tmp_path, monkeypatch):
    import pytest
    import app.worker as worker_module

    monkeypatch.setattr(worker_module, "UNIX_SERVER_SUPPORTED", False)
    with pytest.raises(RuntimeError, match="Linux ROCm Docker container"):
        worker_module.serve(tmp_path / "worker.sock", tmp_path / "model")
