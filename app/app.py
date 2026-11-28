#!/usr/bin/env python3
"""AMD AI League Match 3 contract entry point.

Index once: python3 /app/app.py --index /app/corpus
Query ten times in separate processes: python3 /app/app.py --corpus ... --query-id ... --query ...
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path
if __package__:
    from .config import OUTPUT_DIR
    from .indexer import index_corpus
    from .qa import answer_question
else:  # `python3 /app/app.py ...` in the evaluation harness
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import OUTPUT_DIR
    from indexer import index_corpus
    from qa import answer_question

_QUERY_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def write_output(query_id: str, payload: dict) -> Path:
    if not _QUERY_ID_RE.fullmatch(query_id):
        raise ValueError("query-id must contain only letters, digits, underscore or hyphen")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / f"{query_id}_output.json"
    tmp = target.with_suffix(target.suffix + ".tmp")
    normalized = {
        "answer": payload.get("answer", "") if isinstance(payload.get("answer", ""), str) else "",
        "citations": payload.get("citations", []) if isinstance(payload.get("citations", []), list) else [],
        "confidence": payload.get("confidence", 0.0),
    }
    tmp.write_text(json.dumps(normalized, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, help="index the provided corpus and start the resident GPU worker")
    ap.add_argument("--corpus", type=Path, help="corpus root for a question")
    ap.add_argument("--query-id", help="harness-provided output stem")
    ap.add_argument("--query", help="natural-language question")
    args = ap.parse_args(argv)
    if args.index is not None:
        report = index_corpus(args.index, start_model=True)
        print(json.dumps({k: v for k, v in report.items() if k != "errors"}, ensure_ascii=False))
        if report["errors"]:
            print(f"Indexed with {len(report['errors'])} per-file issue(s); see index/index.json", file=sys.stderr)
        return 0 if report["chunks"] > 0 else 2
    if args.corpus is None or args.query is None or not args.query_id:
        ap.error("a query needs --corpus, --query-id and --query")
    result = answer_question(args.corpus, args.query)
    write_output(args.query_id, result)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
