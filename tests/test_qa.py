from app import qa


class FakeIndex:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, top_k=8):
        return self.chunks


def run_answer(monkeypatch, *, model_result, chunks):
    monkeypatch.setattr(qa, "load_index", lambda _path: (FakeIndex(chunks), {}))
    monkeypatch.setattr(qa, "request_worker", lambda *_args, **_kwargs: model_result)
    return qa.answer_question("/unused/corpus", "question")


def test_accepts_value_present_in_exact_cited_evidence(monkeypatch):
    chunks = [{"source": "specs/current.pdf", "text": "Maximum junction temperature: 94 C"}]
    result = run_answer(
        monkeypatch,
        model_result={"answer": "94", "citations": ["specs/current.pdf"], "confidence": 0.9},
        chunks=chunks,
    )
    assert result["answer"] == "94"
    assert result["citations"] == ["specs/current.pdf"]


def test_refuses_value_not_present_in_any_cited_evidence(monkeypatch):
    chunks = [{"source": "specs/current.pdf", "text": "Maximum junction temperature: 94 C"}]
    result = run_answer(
        monkeypatch,
        model_result={"answer": "105", "citations": ["specs/current.pdf"], "confidence": 0.9},
        chunks=chunks,
    )
    assert result == {"answer": "", "citations": [], "confidence": 0.0}


def test_refuses_answer_with_only_unretrieved_citation(monkeypatch):
    chunks = [{"source": "specs/current.pdf", "text": "Maximum junction temperature: 94 C"}]
    result = run_answer(
        monkeypatch,
        model_result={"answer": "94", "citations": ["vendor/secret.pdf"], "confidence": 0.9},
        chunks=chunks,
    )
    assert result == {"answer": "", "citations": [], "confidence": 0.0}


def test_normalisation_allows_values_with_units_and_punctuation(monkeypatch):
    chunks = [{"source": "planning/roadmap.docx", "text": "TQ-60 enters customer sampling in Q3 FY27."}]
    result = run_answer(
        monkeypatch,
        model_result={"answer": "Q3FY27", "citations": ["planning/roadmap.docx"], "confidence": 0.8},
        chunks=chunks,
    )
    assert result["answer"] == "Q3FY27"
