"""Smoke tests against the supplied (non-graded) Match 3 sample corpus.

Image text is injected to test retrieval deterministically; these tests do not
claim to measure the vision model's OCR accuracy.
"""
from __future__ import annotations
import json
from pathlib import Path

from app.parsers import parse_file
from app.retrieval import BM25Index, chunk_document


def sample_index(sample_corpus):
    image_text = {
        "specs/backplane_pinout.png": (
            "Backplane pinout for TQ-40. Connector J4 pin B14 signal THERM_ALERT#."
        ),
        "support/asset_label.jpg": "Asset label BOARD REVISION REV-C2. Product TQ-40.",
    }
    chunks = []
    for path in sorted(sample_corpus.rglob("*")):
        if not path.is_file():
            continue
        try:
            doc = parse_file(
                path,
                sample_corpus,
                image_extractor=lambda image: image_text.get(
                    image.relative_to(sample_corpus).as_posix(), ""
                ),
            )
            chunks.extend(chunk_document(doc))
        except Exception:
            # The encrypted PDF and unknown binary are intentionally skipped.
            continue
    return BM25Index(chunks)


def query_by_number(sample_corpus, number):
    questions = json.loads(
        (Path(__file__).resolve().parents[1] / "sample-questions.json").read_text(encoding="utf-8")
    )["queries"]
    question = next(item for item in questions if item["n"] == number)
    index = sample_index(sample_corpus)
    return question, index.retrieve(question["query"])


def sources(results):
    return {item["source"] for item in results}


def test_sample_q1_prefers_current_pdf_revision(sample_corpus):
    _, results = query_by_number(sample_corpus, 1)
    assert results[0]["source"] == "specs/tq40_datasheet_r2.pdf"
    assert sources(results) == {"specs/tq40_datasheet_r2.pdf"}
    assert "94 C" in results[0]["text"]


def test_sample_q2_retrieves_docx(sample_corpus):
    _, results = query_by_number(sample_corpus, 2)
    assert results[0]["source"] == "planning/roadmap_fy27.docx"
    assert "Q3 FY27" in results[0]["text"]


def test_sample_q3_retrieves_correct_fan_row_first(sample_corpus):
    _, results = query_by_number(sample_corpus, 3)
    assert results[0]["source"] == "support/rma_parts.xlsx"
    assert "ORR-FAN-2214-B" in results[0]["text"]
    assert "TQ-40" in results[0]["text"]


def test_sample_q4_is_single_hop_csv_lookup(sample_corpus):
    _, results = query_by_number(sample_corpus, 4)
    assert results[0]["source"] == "support/bug_database.csv"
    assert any("ORR-1847" in item["text"] and "fixed_in=4.3.2" in item["text"] for item in results)


def test_sample_q5_retrieves_log_without_unneeded_ticket_hop(sample_corpus):
    _, results = query_by_number(sample_corpus, 5)
    assert sources(results) == {"logs/prod_inference_2026-09-02.log"}
    assert "E7731" in results[0]["text"]


def test_sample_q6_retrieves_python_source_constant(sample_corpus):
    _, results = query_by_number(sample_corpus, 6)
    assert sources(results) == {"engineering/ingest_service.py"}
    assert "DEFAULT_BATCH_TIMEOUT_S = 180" in results[0]["text"]


def test_sample_q7_uses_image_ocr_result(sample_corpus):
    _, results = query_by_number(sample_corpus, 7)
    assert results[0]["source"] == "specs/backplane_pinout.png"
    assert "B14" in results[0]["text"] and "THERM_ALERT#" in results[0]["text"]


def test_sample_q8_uses_asset_label_image(sample_corpus):
    _, results = query_by_number(sample_corpus, 8)
    assert results[0]["source"] == "support/asset_label.jpg"
    assert "REV-C2" in results[0]["text"]


def test_sample_q9_expands_log_ticket_to_exact_bug_row(sample_corpus):
    _, results = query_by_number(sample_corpus, 9)
    assert sources(results) == {
        "logs/prod_inference_2026-09-02.log",
        "support/bug_database.csv",
    }
    assert any(item.get("expanded_by") == "ORR-1847" for item in results)
    assert any("fixed_in=4.3.2" in item["text"] for item in results)


def test_sample_q10_refuses_when_only_answer_is_in_encrypted_pdf(sample_corpus):
    _, results = query_by_number(sample_corpus, 10)
    assert results == []
