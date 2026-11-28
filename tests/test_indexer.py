from app.indexer import index_corpus


def test_indexer_continues_after_unsupported_encrypted_and_binary_files(tmp_path, sample_corpus, monkeypatch):
    monkeypatch.setattr("app.indexer.INDEX_DIR", tmp_path / "index")
    report = index_corpus(sample_corpus, start_model=False,
        image_extractor=lambda path: "THERM_ALERT# B14" if path.suffix == ".png" else "BOARD REV-C2")
    assert report["files_seen"] >= 10
    assert report["files_parsed"] >= 7
    error_paths = {e["path"] for e in report["errors"]}
    assert "vendor/supplier_agreement_ENCRYPTED.pdf" in error_paths
    assert "vendor/telemetry_capture.dat" in error_paths
    assert (tmp_path / "index" / "index.json").is_file()
