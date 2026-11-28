from __future__ import annotations
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]", re.IGNORECASE)
_TICKET_RE = re.compile(r"\b(?:ORR|INC|BUG)-\d{3,8}\b", re.IGNORECASE)
_STOP = {"the","a","an","is","are","was","were","of","in","on","at","to","for","and","or","what","which","who","when","where","how","does","do","did","with","from","by","it","its","that","this","these","those","show","shows","shown","the","please","tell","me","about","into","as","be","has","have","had"}

@dataclass
class Chunk:
    source: str
    text: str
    kind: str
    superseded: bool = False
    ordinal: int = 0

    def as_dict(self) -> dict:
        return {"source": self.source, "text": self.text, "kind": self.kind,
                "superseded": self.superseded, "ordinal": self.ordinal}


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for token in _WORD_RE.findall(text.lower()):
        if token in _STOP:
            continue
        out.append(token)
        compact = token.replace("-", "").replace("_", "")
        if compact != token and len(compact) >= 3:
            out.append(compact)
        # Index the components as well as the complete identifier/field name.
        # This lets `fixed` match `fixed_in` and `1847` match `ORR-1847`.
        for part in re.split(r"[-_]", token):
            if part and part not in _STOP and part != token and part not in out:
                out.append(part)
    return out


def _concept_tokens(text: str) -> set[str]:
    """Return overlap concepts without splitting hyphenated IDs like TQ-40."""
    concepts: set[str] = set()
    for token in _WORD_RE.findall(text.lower()):
        if token in _STOP:
            continue
        if "_" in token:
            parts = [part for part in token.split("_") if part and part not in _STOP]
            concepts.update(parts)
            concepts.add(token.replace("_", ""))
        elif "-" in token and all(part.isalpha() for part in token.split("-")):
            concepts.update(part for part in token.split("-") if part not in _STOP)
            concepts.add(token.replace("-", ""))
        else:
            concepts.add(token.replace("-", "").replace("_", ""))
    return concepts


def _query_anchor_terms(query: str) -> set[str]:
    """Remove standalone product/ticket IDs so they cannot drive retrieval alone."""
    return {
        token for token in _concept_tokens(query)
        if not re.fullmatch(r"(?:[a-z]{1,8}\d{2,8}|\d{2,})", token)
    }


def chunk_document(document, max_chars: int = 1250, overlap: int = 160) -> list[Chunk]:
    text = document.text.strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    blocks: list[str] = []

    # Structured row-oriented formats need row-level chunks. Otherwise a small
    # workbook/CSV can collapse unrelated records (e.g. other tickets) into one
    # chunk and create false multi-hop matches or misleading citations.
    if document.kind == "csv":
        # Each record contains explicit key=value field names, so the global
        # column header is omitted from retrieval chunks to avoid making every
        # row match generic query terms such as "ticket" or "fixed".
        records = paras[1:] if paras and paras[0].startswith("Columns:") else paras
        for record in records:
            blocks.extend(_split_long_block(record, max_chars, overlap))
    elif document.kind == "xlsx":
        for record in paras:
            blocks.extend(_split_long_block(record, max_chars, overlap))
    else:
        current = ""
        for para in paras or [text]:
            if len(para) > max_chars:
                if current:
                    blocks.append(current)
                    current = ""
                blocks.extend(_split_long_block(para, max_chars, overlap))
                continue
            if current and len(current) + len(para) + 2 > max_chars:
                blocks.append(current)
                current = para
            else:
                current = f"{current}\n{para}".strip()
        if current:
            blocks.append(current)
    return [Chunk(document.source, block, document.kind, document.superseded, i)
            for i, block in enumerate(blocks)]


def _split_long_block(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    blocks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        blocks.append(text[start:end])
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return blocks


class BM25Index:
    def __init__(self, chunks: list[dict] | list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = [c.as_dict() if isinstance(c, Chunk) else c for c in chunks]
        self.k1, self.b = k1, b
        self.tokens = [tokenize(c["text"]) for c in self.chunks]
        self.lengths = [len(t) for t in self.tokens]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.df: Counter = Counter()
        for tokens in self.tokens:
            self.df.update(set(tokens))
        self.N = len(self.tokens)
        self.term_freqs = [Counter(t) for t in self.tokens]

    def score(self, query: str, allow_superseded: bool = False) -> list[tuple[float, dict]]:
        qtokens = tokenize(query)
        if not qtokens or not self.N: return []
        scores: list[tuple[float, dict]] = []
        for i, chunk in enumerate(self.chunks):
            if chunk.get("superseded") and not allow_superseded:
                continue
            tf = self.term_freqs[i]
            dl = self.lengths[i]
            score = 0.0
            for term in set(qtokens):
                freq = tf.get(term, 0)
                if not freq: continue
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                score += idf * (freq * (self.k1 + 1)) / denom
            if score > 0:
                scores.append((score, chunk))
        return sorted(scores, key=lambda item: item[0], reverse=True)

    def retrieve(self, query: str, top_k: int = 8) -> list[dict]:
        allow_superseded = bool(re.search(r"withdrawn|superseded|revision\s*1|\br1\b|historical", query, re.I))
        query_terms = _concept_tokens(query)
        anchor_terms = _query_anchor_terms(query)
        minimum_overlap = min(2, len(anchor_terms))
        scored = self.score(query, allow_superseded=allow_superseded)
        needs_second_hop = bool(
            re.search(r"\b(underlying defect|root cause|caused the incident|incident.*fixed|fixed.*incident)\b", query, re.I)
        )
        # For an explicitly described log-to-root-cause question, start with
        # the log. Similar words in unrelated datasheets/release notes must not
        # become the first-hop source; the ticket ID in the log is the bridge.
        candidate_scores = scored
        if needs_second_hop and re.search(r"\b(log|logged)\b", query, re.I):
            log_scores = [(score, chunk) for score, chunk in scored
                          if chunk.get("kind") == "log" or chunk["source"].lower().startswith("logs/")]
            if log_scores:
                candidate_scores = log_scores
        # Require multiple independent query concepts for longer questions.
        # This blocks a TQ-40 mention alone from pulling unrelated TQ-40 files
        # into questions about a price that exists only in the encrypted PDF.
        first = []
        for score, chunk in candidate_scores:
            doc_terms = _concept_tokens(chunk["text"])
            overlap = len(anchor_terms & doc_terms)
            if overlap >= minimum_overlap:
                first.append((score, chunk))
            if len(first) >= top_k:
                break
        selected: list[dict] = []
        seen_chunks: set[tuple[str, int]] = set()
        # Keep at most two snippets per source in the initial retrieval.
        source_counts: Counter = Counter()
        for score, chunk in first:
            key = (chunk["source"], int(chunk.get("ordinal", 0)))
            if key in seen_chunks or source_counts[chunk["source"]] >= 2: continue
            seen_chunks.add(key); source_counts[chunk["source"]] += 1
            selected.append({**chunk, "score": score})
        # Multi-hop expansion: ticket/incident identifiers in the first hop
        # become exact retrieval keys for a second hop (e.g. log -> bug database).
        # Ticket expansion is reserved for relational / root-cause questions.
        # A direct lookup (e.g. "Which version fixed ticket ORR-1847?") should
        # remain grounded in its matching CSV row; adding the log would create
        # an unnecessary citation. For incident-to-fix questions, use the log
        # ticket as the bridge to the authoritative bug-database row.
        identifiers: set[str] = set()
        if needs_second_hop:
            for item in selected:
                if "/logs/" in f"/{item['source'].lower()}/" or item["kind"] == "log":
                    identifiers.update(_TICKET_RE.findall(item["text"].upper()))
        if identifiers:
            for identifier in sorted(identifiers):
                # Exact identifier matching avoids expanding ORR-1847 into
                # unrelated ORR-1802/ORR-1755 rows merely because they share
                # the generic `ORR` prefix.
                pattern = re.compile(rf"(?<![A-Z0-9]){re.escape(identifier)}(?![A-Z0-9])", re.I)
                for chunk in self.chunks:
                    if not pattern.search(chunk["text"]):
                        continue
                    key = (chunk["source"], int(chunk.get("ordinal", 0)))
                    if key not in seen_chunks:
                        seen_chunks.add(key)
                        selected.append({**chunk, "score": 1.5, "expanded_by": identifier})
        return selected[: max(top_k + 4, top_k)]


def format_evidence(chunks: list[dict], max_chars: int = 11000) -> str:
    parts: list[str] = []
    used = 0
    for i, chunk in enumerate(chunks, start=1):
        block = f"[EVIDENCE {i}] source={chunk['source']}\n{chunk['text']}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 150: parts.append(block[:remaining])
            break
        parts.append(block); used += len(block) + 2
    return "\n\n".join(parts)


def save_index(index_dir: Path, chunks: list[Chunk], report: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "chunks": [c.as_dict() for c in chunks], "report": report}
    temp = index_dir / "index.json.tmp"
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp.replace(index_dir / "index.json")


def load_index(index_dir: Path) -> tuple[BM25Index, dict]:
    path = index_dir / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"index not found at {path}; run --index first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return BM25Index(payload.get("chunks", [])), payload.get("report", {})
