from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def norm(value: str) -> str:
    return "".join(ch.lower() for ch in value if ch.isalnum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--app", type=Path, default=Path("/app/app.py"))
    ap.add_argument("--per-query-timeout", type=float, default=30.0)
    ap.add_argument("--total-budget", type=float, default=600.0)
    args = ap.parse_args()

    data = json.loads(args.questions.read_text(encoding="utf-8"))
    started = time.monotonic()
    passed = 0
    rows = []
    output_dir = Path("/app/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in data["queries"]:
        qid = f"query_{item['n']:02d}"
        output = output_dir / f"{qid}_output.json"
        output.unlink(missing_ok=True)  # never accept a stale output from an earlier run
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [args.python, str(args.app), "--corpus", str(args.corpus), "--query-id", qid,
                 "--query", item["query"]],
                capture_output=True, text=True, timeout=args.per_query_timeout, check=False,
            )
            return_code = proc.returncode
            stderr = proc.stderr[-500:]
        except subprocess.TimeoutExpired as exc:
            return_code = -1
            stderr = f"query exceeded {args.per_query_timeout}s: {exc}"

        if not output.is_file():
            result = {"answer": None, "citations": None}
        else:
            try:
                result = json.loads(output.read_text(encoding="utf-8"))
            except Exception:
                result = {"answer": None, "citations": None}

        expected = item["expected_answer"]
        aliases = [expected] + item.get("answer_aliases", [])
        answer_ok = any(norm(str(result.get("answer", ""))) == norm(alias) for alias in aliases)
        citations_ok = set(result.get("citations", [])) == set(item["expected_citations"])
        ok = return_code == 0 and answer_ok and citations_ok
        passed += int(ok)
        rows.append({
            "query_id": qid, "answer_ok": answer_ok, "citations_ok": citations_ok,
            "latency_s": round(time.monotonic() - t0, 2), "actual": result,
            "expected_answer": expected, "expected_citations": item["expected_citations"],
            "stderr": stderr,
        })

    elapsed = time.monotonic() - started
    within_budget = elapsed <= args.total_budget
    report = {
        "passed": passed, "total": len(rows), "points": passed * 20,
        "elapsed_s": round(elapsed, 2), "within_total_budget": within_budget,
        "results": rows,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed == len(rows) and within_budget else 1


if __name__ == "__main__":
    raise SystemExit(main())
