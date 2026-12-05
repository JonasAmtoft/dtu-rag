"""Send every question in eval/questions.csv to the running rag_app and save answers, pages and coverage.

Usage (from the repo root, with the docker stack up):  python scripts/run_questions.py [--runs 3] [--ids E7,K6]
    [--questions eval/questions_<course>.csv --course <course>]
Saves after every answer; a stopped run continues with --resume eval/results/run_<stamp>.csv (same --runs).
"""

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path


ASK_URL = "http://localhost:8080/rag2/ask"
ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.csv"
RESULTS_DIR = ROOT / "eval" / "results"

# extra_mode: "auto" adds general knowledge when the notes fall short, "never" is notes only
MODES = ["auto", "never"]


def _ask(question: str, extra_mode: str, course: str = "") -> dict:
    """POST one question to /ask and return the JSON reply."""
    payload = {"question": question, "extra_mode": extra_mode}
    if course:
        payload["course"] = course
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(ASK_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def _pages(text: str) -> list[int]:
    """Return the page numbers in a string like "75, 77, 88"."""
    return [int(p) for p in re.findall(r"\d+", text or "")]


def _save(rows: list[dict], out: Path) -> None:
    """Rewrite the result csv with all rows so far, so a stopped run keeps every finished answer."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    """Ask every selected question in each mode, save the results and print hit rates; 1 on any error."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1, help="how many times to ask each question")
    parser.add_argument("--ids", default="", help="only these ids, e.g. E7,K6 (regression set)")
    parser.add_argument("--resume", default="", help="continue this result csv, skip answers already in it")
    parser.add_argument("--questions", default=str(QUESTIONS), help="question csv, e.g. eval/questions_mat1b.csv")
    parser.add_argument("--course", default="", help="only this course's material, e.g. MAT1b")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f, delimiter=";"))
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]

    out = RESULTS_DIR / f"run_{datetime.now():%Y%m%d_%H%M}.csv"
    rows = []
    if args.resume:
        out = Path(args.resume)
        with open(out, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
    done = {(r["id"], str(r["run"]), r["extra_mode"]) for r in rows}

    for run in range(1, args.runs + 1):
        for q in questions:
            expected = _pages(q["forventede_sider"])
            for mode in MODES:
                if (q["id"], str(run), mode) in done:
                    continue
                print(f"[{run}/{args.runs}] {q['id']} ({mode}) ...", end=" ", flush=True)
                started = time.perf_counter()
                try:
                    r, error = _ask(q["spoergsmaal"], mode, args.course), ""
                except Exception as e:
                    r, error = {}, str(e)
                seconds = round(time.perf_counter() - started, 1)

                retrieved = [s.get("page") for s in r.get("sources", []) if s.get("page")]
                cited = sorted({int(p) for p in re.findall(r"#page=(\d+)", r.get("answer_notes") or "")})
                rows.append({
                    "id": q["id"],
                    "run": run,
                    "type": q["type"],
                    "extra_mode": mode,
                    "chat_model": r.get("chat_model", ""),
                    "forventet_coverage": q["forventet_coverage"],
                    "coverage": r.get("coverage", ""),
                    "forventede_sider": q["forventede_sider"],
                    "hentede_sider": ", ".join(map(str, retrieved)),
                    "side_hentet": "ja" if set(expected) & set(retrieved) else ("-" if not expected else "nej"),
                    "citerede_sider": ", ".join(map(str, cited)),
                    "side_citeret": "ja" if set(expected) & set(cited) else ("-" if not expected else "nej"),
                    "sekunder": seconds,
                    "svar_noter": r.get("answer_notes") or "",
                    "svar_ekstra": r.get("answer_extra") or "",
                    "fejl": error,
                })
                print(error or f"{r.get('coverage')} {seconds}s")
                _save(rows, out)

    with_pages = [r for r in rows if r["side_hentet"] != "-"]
    print(f"\nSaved {out}")
    print(f"Right page retrieved: {sum(r['side_hentet'] == 'ja' for r in with_pages)}/{len(with_pages)}")
    print(f"Right page cited:     {sum(r['side_citeret'] == 'ja' for r in with_pages)}/{len(with_pages)}")
    print(f"Coverage as expected: {sum(r['coverage'] == r['forventet_coverage'] for r in rows)}/{len(rows)}")
    return 1 if any(r["fejl"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
