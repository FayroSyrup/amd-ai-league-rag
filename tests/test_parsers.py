from app.parsers import parse_file, ParseError


def test_docx_extracts_future_sampling_quarter(sample_corpus):
    doc = parse_file(sample_corpus / "planning" / "roadmap_fy27.docx", sample_corpus)
    assert "Q3 FY27" in doc.text
    assert doc.kind == "docx"


def test_xlsx_extracts_part_number_and_compatibility(sample_corpus):
    doc = parse_file(sample_corpus / "support" / "rma_parts.xlsx", sample_corpus)
    assert "ORR-FAN-2214-B" in doc.text
    assert "TQ-40" in doc.text
    assert "ORR-FAN-1990-A" in doc.text


def test_current_pdf_has_94_and_withdrawn_pdf_is_flagged(sample_corpus):
    current = parse_file(sample_corpus / "specs" / "tq40_datasheet_r2.pdf", sample_corpus)
    withdrawn = parse_file(sample_corpus / "specs" / "tq40_datasheet_r1_WITHDRAWN.pdf", sample_corpus)
    assert "94 C" in current.text
    assert not current.superseded
    assert "105 C" in withdrawn.text
    assert withdrawn.superseded


def test_encrypted_pdf_is_skipped(sample_corpus):
    path = sample_corpus / "vendor" / "supplier_agreement_ENCRYPTED.pdf"
    try:
        parse_file(path, sample_corpus)
    except ParseError as exc:
        assert "encrypted" in str(exc).lower()
    else:
        raise AssertionError("encrypted PDF must not be read or guessed")


def test_csv_ingestion_ticket(sample_corpus):
    doc = parse_file(sample_corpus / "support" / "bug_database.csv", sample_corpus)
    assert "ORR-1847" in doc.text and "4.3.2" in doc.text


def test_python_source_preserves_current_constant(sample_corpus):
    doc = parse_file(sample_corpus / "engineering" / "ingest_service.py", sample_corpus)
    assert "DEFAULT_BATCH_TIMEOUT_S = 180" in doc.text
    assert "Raised from 60" in doc.text


def test_plain_log_has_error_code(sample_corpus):
    doc = parse_file(sample_corpus / "logs" / "prod_inference_2026-09-02.log", sample_corpus)
    assert "E7731" in doc.text


def test_image_parser_uses_injected_extractor(sample_corpus):
    path = sample_corpus / "specs" / "backplane_pinout.png"
    doc = parse_file(path, sample_corpus, image_extractor=lambda _p: "B14 carries THERM_ALERT#")
    assert "B14" in doc.text and "THERM_ALERT#" in doc.text


def test_unsupported_binary_is_skipped(sample_corpus):
    path = sample_corpus / "vendor" / "telemetry_capture.dat"
    try: parse_file(path, sample_corpus)
    except ParseError as exc: assert "unsupported" in str(exc).lower()
    else: raise AssertionError("unknown binary type must be skipped")
