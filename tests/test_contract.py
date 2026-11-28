import json
import pytest
from app.app import write_output
from app.worker import parse_answer_json


def test_write_output_exact_name_and_required_fields(tmp_path, monkeypatch):
    monkeypatch.setattr("app.app.OUTPUT_DIR", tmp_path)
    path = write_output("query_03", {"answer": "ORR-FAN-2214-B", "citations": ["support/rma_parts.xlsx"], "confidence": 0.8})
    assert path.name == "query_03_output.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["answer"] == "ORR-FAN-2214-B"
    assert payload["citations"] == ["support/rma_parts.xlsx"]
    assert "confidence" in payload


def test_write_output_atomic_replaces_existing(tmp_path, monkeypatch):
    monkeypatch.setattr("app.app.OUTPUT_DIR", tmp_path)
    write_output("query_01", {"answer": "94", "citations": ["specs/tq40_datasheet_r2.pdf"], "confidence": 0.5})
    write_output("query_01", {"answer": "95", "citations": ["specs/tq40_datasheet_r2.pdf"], "confidence": 0.7})
    assert json.loads((tmp_path / "query_01_output.json").read_text())["answer"] == "95"


def test_query_id_rejects_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr("app.app.OUTPUT_DIR", tmp_path)
    with pytest.raises(ValueError): write_output("../escape", {"answer": "x", "citations": [], "confidence": 0})


def test_parse_model_json_with_fence():
    obj = parse_answer_json('```json\n{"answer":"94","citations":["specs/tq40_datasheet_r2.pdf"],"confidence":0.8}\n```')
    assert obj["answer"] == "94"
    assert obj["citations"] == ["specs/tq40_datasheet_r2.pdf"]


def test_parse_model_json_refusal():
    obj = parse_answer_json('{"answer":"","citations":[],"confidence":0}')
    assert obj == {"answer": "", "citations": [], "confidence": 0.0}


def test_parse_model_json_malformed_fails_closed():
    obj = parse_answer_json("The answer is probably 94.")
    assert obj["answer"] == "" and obj["citations"] == []


def test_parse_model_json_empty_answer_cannot_carry_citations():
    obj = parse_answer_json('{"answer":"", "citations":["vendor/secret.pdf"], "confidence":0.9}')
    assert obj == {"answer": "", "citations": [], "confidence": 0.0}
