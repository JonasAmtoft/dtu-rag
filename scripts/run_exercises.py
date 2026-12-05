"""Test run of the exercise flow on eval/exercises.csv.

Fixed problems ("fast"): answer key from /calculate-answer → hints 1–3 → /assess for every student answer.
Topic requests ("emne"): /problem → answer key → hints 1–3 → assess of an LLM-written wrong answer and of
the key's final answer → hints 2–3 again from the wrong answer and its assessment.
Saves a readable Markdown file and a CSV of expected vs. app verdicts in eval/results/.

Usage (from the repo root, with the docker stack up):  python scripts/run_exercises.py [--ids X01,O05,T03]
    [--cases eval/exercises_<course>.csv --course <course>]
Saves after every problem; a stopped run continues with --resume eval/results/exercises_<stamp>.csv.
Reads CHAT_URL, CHAT_MODEL and LLM_API_KEY from ext/rag_app/.env (only for the wrong answer).
"""

import argparse
import csv
import json
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path


BASE_URL = "http://localhost:8080/rag2"
ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / "ext" / "rag_app" / ".env"
CASES = ROOT / "eval" / "exercises.csv"
RESULTS_DIR = ROOT / "eval" / "results"

WRONG_ANSWER_PROMPT = (
    "You write student answers for testing a math tutor.\n"
    "Given a problem and its correct solution, write the answer a first-year DTU student might hand in "
    "with exactly ONE typical mistake for this kind of problem (e.g. sign error, wrong argument, "
    "forgotten solutions, wrong cofactor sign). Show short work and a final answer, in Danish, with LaTeX.\n"
    "End with one line exactly in this format:\n"
    "MISTAKE: (one sentence in Danish describing the mistake)\n"
)


def _post_stream(path: str, payload: dict) -> dict:
    """POST to an SSE endpoint, return the joined tokens plus the last data of every other event."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE_URL + path, data=body, headers={"Content-Type": "application/json"})
    out = {"text": ""}
    event = ""
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "token":
                    out["text"] += data.get("content", "")
                else:
                    out[event] = data
    return out


def _read_env() -> dict:
    """Read KEY=value lines from the rag_app .env file."""
    env = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def _wrong_answer(env: dict, problem: str, solution: str) -> tuple[str, str]:
    """Ask the LLM for a student answer with one typical mistake; return (answer, mistake description)."""
    payload = {
        "model": env["CHAT_MODEL"],
        "messages": [
            {"role": "system", "content": WRONG_ANSWER_PROMPT},
            {"role": "user", "content": f"PROBLEM:\n{problem}\n\nCORRECT SOLUTION:\n{solution}"},
        ],
    }
    if not env["CHAT_MODEL"].lower().startswith(("gpt-5", "gpt-6")):
        payload["temperature"] = 0.7
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(env["CHAT_URL"], data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {env['LLM_API_KEY']}",
    })
    with urllib.request.urlopen(req, timeout=180) as resp:
        text = json.load(resp)["choices"][0]["message"]["content"]

    m = re.search(r"^MISTAKE:\s*(.+)$", text, flags=re.MULTILINE)
    mistake = m.group(1).strip() if m else "(ikke angivet)"
    return re.sub(r"^MISTAKE:.*$", "", text, flags=re.MULTILINE).strip(), mistake


def _final_answer(solution: str) -> str:
    """Return the text after 'FINAL ANSWER:', or the last non-empty line."""
    m = re.search(r"FINAL ANSWER:\s*(.+)", solution, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    lines = [l for l in solution.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _verdict(assessment: str) -> str:
    """Map the assessment's bold result line (English or Danish) to the csv labels, or '?'."""
    m = re.search(r"\*\*(?:Result|Resultat|Vurdering)\s*:?(?:\*\*)?\s*:?\s*(.+)", assessment, flags=re.IGNORECASE)
    if not m:
        return "?"
    word = m.group(1).lower()
    if "partial" in word or "delvis" in word:
        return "Delvist korrekt"
    if "incorrect" in word or "forkert" in word or "ikke korrekt" in word:
        return "Forkert"
    if "correct" in word or "korrekt" in word:
        return "Korrekt"
    return "?"


def _key_and_hints(problem: str, topic_request: str = "", course: str = "") -> tuple[str, list[str]]:
    """Return the app's answer key from /calculate-answer and hints 1–3 for one problem."""
    print("  answer key", flush=True)
    scope = {"course": course} if course else {}
    payload = {"problem": problem, **scope}
    if topic_request:
        payload["topic_question"] = topic_request
    r = _post_stream("/calculate-answer", payload)
    solution = r.get("solution_done", {}).get("answer") or r["text"]

    hints = []
    for level in range(1, 4):
        print(f"  hint {level}", flush=True)
        out = _post_stream("/hint", {"problem": problem, "hint_level": level, **scope})
        hints.append(out.get("done", {}).get("hint") or out["text"])
    return solution, hints


def _assess(problem: str, solution: str, answer: str) -> str:
    """Return the /assess reply for a student answer, judged against the app's key."""
    return _post_stream("/assess", {
        "problem": problem, "generated_answer": solution, "student_answer": answer,
    })["text"]


def _attempt_hints(problem: str, attempt: str, assessment: str, hint1: str, course: str = "") -> list[str]:
    """Return hints 2–3 made from a checked attempt, each given the hints before it, as on the practice page."""
    scope = {"course": course} if course else {}
    hints = [hint1]
    for level in (2, 3):
        print(f"  hint {level} from the attempt", flush=True)
        out = _post_stream("/hint", {
            "problem": problem, "hint_level": level, "student_answer": attempt,
            "assessment": assessment, "previous_hints": hints, **scope,
        })
        hints.append(out.get("done", {}).get("hint") or out["text"])
    return hints[1:]


def _hint_parts(hints: list[str], title: str = "Hint", first: int = 1) -> list[str]:
    """Return Markdown heading and text parts for the hints, numbered from `first`."""
    parts = []
    for level, hint in enumerate(hints, start=first):
        parts += [f"### {title} {level}", hint]
    return parts


def _run_fixed(opgave_id: str, cases: list[dict], rows: list[dict], course: str = "") -> str:
    """Run one fixed problem (app key and hints, then assess every student answer) and return its Markdown."""
    problem, our_key = cases[0]["opgave"], cases[0]["facit"]
    solution, hints = _key_and_hints(problem, course=course)
    parts = [
        f"## {opgave_id} (afsnit {cases[0]['afsnit']})",
        "### Opgave", problem,
        "### Vores facit", our_key,
        "### Appens facit (/calculate-answer)", solution,
        *_hint_parts(hints),
    ]
    for c in cases:
        print(f"  assess {c['id']}", flush=True)
        assessment = _assess(problem, solution, c["studentens_svar"])
        got = _verdict(assessment)
        rows.append({
            "id": c["id"], "opgave_id": opgave_id, "fejltype": c["fejltype"],
            "forventet_vurdering": c["forventet_vurdering"], "app_vurdering": got,
            "match": "ja" if got == c["forventet_vurdering"] else "nej",
        })
        parts += [
            f"### {c['id']}: studentens svar",
            f"*Forventet:* {c['forventet_vurdering']} ({c['fejltype']}) · *Appen:* {got}",
            c["studentens_svar"],
            f"### {c['id']}: vurdering", assessment,
        ]
    return "\n\n".join(parts)


def _run_topic(env: dict, case: dict, rows: list[dict], course: str = "") -> str:
    """Run one topic request (/problem → key and hints → assess a wrong and the key's answer); return its Markdown."""
    request = case["opgave"]
    print("  problem", flush=True)
    payload = {"question": request, "difficulty": "medium", **({"course": course} if course else {})}
    r = _post_stream("/problem", payload)
    problem = r.get("problem_done", {}).get("problem") or r["text"]
    solution, hints = _key_and_hints(problem, request, course)

    print("  wrong answer + assess", flush=True)
    wrong, mistake = _wrong_answer(env, problem, solution)
    assess_wrong = _assess(problem, solution, wrong)
    attempt_hints = _attempt_hints(problem, wrong, assess_wrong, hints[0], course)
    print("  correct answer + assess", flush=True)
    correct = _final_answer(solution)
    assess_correct = _assess(problem, solution, correct)

    expected = {"forkert": "Delvist korrekt", "facit": case["forventet_vurdering"] or "Korrekt"}
    for suffix, text in (("forkert", assess_wrong), ("facit", assess_correct)):
        got = _verdict(text)
        rows.append({
            "id": f"{case['id']}-{suffix}", "opgave_id": case["id"], "fejltype": mistake if suffix == "forkert" else "",
            "forventet_vurdering": expected[suffix], "app_vurdering": got,
            "match": "ja" if got == expected[suffix] else "nej",
        })

    return "\n\n".join([
        f"## {case['id']} (kapitel {case['afsnit']})",
        f"*Forespørgsel:* {request}",
        "### Opgave", problem,
        "### Appens facit (/calculate-answer)", solution,
        *_hint_parts(hints),
        "### Forkert svar (LLM-genereret)", f"*Indbygget fejl:* {mistake}", wrong,
        "### Vurdering af forkert svar", f"*Appen:* {_verdict(assess_wrong)}", assess_wrong,
        *_hint_parts(attempt_hints, "Hint ud fra forsøget,", first=2),
        "### Facits eget svar", correct,
        "### Vurdering af facits svar", f"*Appen:* {_verdict(assess_correct)}", assess_correct,
    ])


def _save(header: str, sections: list[str], rows: list[dict], out_md: Path, out_csv: Path) -> None:
    """Rewrite the md and csv with everything so far, so a stopped run keeps every finished problem."""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n\n---\n\n".join([header] + sections), encoding="utf-8")
    fields = ["id", "opgave_id", "fejltype", "forventet_vurdering", "app_vurdering", "match"]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Run every selected fixed problem and topic request, save the results and print the verdict match."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", default="", help="only these problems/cases, e.g. X01,O05,T03 (regression set)")
    parser.add_argument("--resume", default="", help="continue this exercises_<stamp>.csv (and its .md), skip finished problems")
    parser.add_argument("--cases", default=str(CASES), help="case csv, e.g. eval/exercises_mat1b.csv")
    parser.add_argument("--course", default="", help="only this course's material, e.g. MAT1b")
    args = parser.parse_args()

    with open(args.cases, encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f, delimiter=";"))
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        cases = [c for c in cases if c["id"] in wanted or c["opgave_id"] in wanted]

    fixed: dict[str, list[dict]] = {}
    for c in cases:
        if c["type"] == "fast":
            fixed.setdefault(c["opgave_id"], []).append(c)
    topics = [c for c in cases if c["type"] == "emne"]

    env = _read_env()
    stamp = datetime.now()
    out_csv = RESULTS_DIR / f"exercises_{stamp:%Y%m%d_%H%M}.csv"
    header = f"# Øvelsestest {stamp:%Y-%m-%d %H:%M}\n\nModel: {env.get('CHAT_MODEL', '?')}\n"
    sections, rows = [], []
    if args.resume:
        out_csv = Path(args.resume)
        with open(out_csv, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        old = out_csv.with_suffix(".md").read_text(encoding="utf-8").split("\n\n---\n\n")
        header, sections = old[0], [s for s in old[1:] if "\n\n**Fejl:** " not in s]
    out_md = out_csv.with_suffix(".md")
    done = {r["opgave_id"] for r in rows}

    errors = 0
    jobs = [(oid, lambda oid=oid: _run_fixed(oid, fixed[oid], rows, args.course)) for oid in fixed]
    jobs += [(t["id"], lambda t=t: _run_topic(env, t, rows, args.course)) for t in topics]

    for name, job in jobs:
        if name in done:
            continue
        print(f"{name} ...", flush=True)
        try:
            sections.append(job())
        except Exception as e:
            errors += 1
            print(f"  error: {e}", flush=True)
            sections.append(f"## {name}\n\n**Fejl:** {e}\n")
        _save(header, sections, rows, out_md, out_csv)

    hits = sum(r["match"] == "ja" for r in rows)
    judged = sum(r["match"] != "" for r in rows)
    print(f"\nVerdict match {hits}/{judged}, errors {errors}")
    print(f"Saved {out_md}\nSaved {out_csv}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
