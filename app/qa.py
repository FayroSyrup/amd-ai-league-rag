from __future__ import annotations
import re
from pathlib import PurePosixPath
if __package__:
    from .config import INDEX_DIR, MAX_CONTEXT_CHARS, MAX_RETRIEVED_CHUNKS, SOCKET_PATH
    from .retrieval import load_index, format_evidence
    from .worker_client import request_worker
else:  # imported by app.py executed as a file
    from config import INDEX_DIR, MAX_CONTEXT_CHARS, MAX_RETRIEVED_CHUNKS, SOCKET_PATH
    from retrieval import load_index, format_evidence
    from worker_client import request_worker


def _normalise_value(text: str) -> str:
    """Normalise a candidate value for a conservative literal-evidence check.

    The challenge itself ignores punctuation/spacing for many value types. This
    check is intentionally simple: it prevents returning a value absent from
    every cited text/OCR chunk, without pretending to semantically grade it.
    """
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def answer_question(corpus, query: str) -> dict:
    try:
        index, report = load_index(INDEX_DIR)
        chunks = index.retrieve(query, top_k=MAX_RETRIEVED_CHUNKS)
        if not chunks:
            return {"answer": "", "citations": [], "confidence": 0.0}
        evidence = format_evidence(chunks, max_chars=MAX_CONTEXT_CHARS)
        model_result = request_worker(SOCKET_PATH, {"op": "answer", "question": query, "evidence": evidence}, timeout=28)
        answer = model_result.get("answer", "")
        citations = model_result.get("citations", [])
        confidence = model_result.get("confidence", 0.0)
        if not isinstance(answer, str) or not isinstance(citations, list):
            return {"answer": "", "citations": [], "confidence": 0.0}
        allowed = {c["source"] for c in chunks}
        clean_citations = []
        for citation in citations:
            if not isinstance(citation, str): continue
            normalized = PurePosixPath(citation.replace("\\", "/")).as_posix()
            if normalized in allowed and not normalized.startswith("/") and ".." not in PurePosixPath(normalized).parts:
                if normalized not in clean_citations: clean_citations.append(normalized)
        answer = answer.strip()
        # Fail closed if the model emits a value that does not occur literally
        # (after punctuation/spacing normalisation) in any cited retrieved chunk.
        # This is especially important because fictional product facts must not
        # be supplied from model pretraining. Multi-hop answers may be present in
        # the second-hop file while still requiring the first-hop file as a citation.
        if answer:
            if not clean_citations:
                return {"answer": "", "citations": [], "confidence": 0.0}
            answer_norm = _normalise_value(answer)
            cited_text = " ".join(
                chunk["text"] for chunk in chunks if chunk["source"] in clean_citations
            )
            if not answer_norm or answer_norm not in _normalise_value(cited_text):
                return {"answer": "", "citations": [], "confidence": 0.0}
        try: confidence = max(0.0, min(1.0, float(confidence)))
        except (ValueError, TypeError): confidence = 0.0
        return {"answer": answer, "citations": clean_citations, "confidence": confidence}
    except Exception:
        # The CLI still writes a well-formed refusal rather than malformed output.
        return {"answer": "", "citations": [], "confidence": 0.0}
