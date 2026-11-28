from app.parsers import parse_file
from app.retrieval import BM25Index, chunk_document, tokenize


def all_chunks(corpus, image_text=None):
    docs = []
    for p in sorted(corpus.rglob("*")):
        if not p.is_file(): continue
        try:
            docs.append(parse_file(p, corpus, image_extractor=(lambda _p: image_text or "") if p.suffix.lower() in {".png", ".jpg", ".jpeg"} else None))
        except Exception:
            pass
    return [c for doc in docs for c in chunk_document(doc)]


def test_tokenizer_keeps_ticket_and_compact_variant():
    tokens = tokenize("ORR-1847 TQ-40")
    assert "orr-1847" in tokens and "orr1847" in tokens
    assert "tq-40" in tokens and "tq40" in tokens


def test_retrieves_active_datasheet_not_withdrawn(sample_corpus):
    index = BM25Index(all_chunks(sample_corpus))
    results = index.retrieve("maximum junction temperature of the TQ-40")
    assert results
    assert all("WITHDRAWN" not in r["source"] for r in results)
    assert any(r["source"] == "specs/tq40_datasheet_r2.pdf" for r in results)


def test_retrieves_docx_for_roadmap_question(sample_corpus):
    index = BM25Index(all_chunks(sample_corpus))
    results = index.retrieve("In which quarter does TQ-60 enter customer sampling?")
    assert any(r["source"] == "planning/roadmap_fy27.docx" for r in results)


def test_multihop_identifier_expands_from_log_to_bug_database(sample_corpus):
    index = BM25Index(all_chunks(sample_corpus))
    results = index.retrieve("The production log shows a thermal throttle incident. Which firmware release fixed the underlying defect?")
    sources = {r["source"] for r in results}
    assert "logs/prod_inference_2026-09-02.log" in sources
    assert "support/bug_database.csv" in sources


def test_refusal_question_has_no_supplier_price_evidence(sample_corpus):
    index = BM25Index(all_chunks(sample_corpus))
    results = index.retrieve("What is the unit price of the TQ-40 at 10,000 unit volume?")
    sources = {r["source"] for r in results}
    assert "vendor/supplier_agreement_ENCRYPTED.pdf" not in sources
