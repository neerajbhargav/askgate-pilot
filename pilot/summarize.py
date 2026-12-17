"""Merge every job's meta.json + grade.json into one table (stdlib only).

Usage: python -m pilot.summarize --artifacts artifacts --out summary [--run-url URL]
Prints a markdown report (the workflow appends it to the job summary) and writes
summary/summary.json and summary/summary.md.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ORDER = {"full": 0, "hidden": 1, "ask": 2, "askgate/rule": 3, "askgate/model": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="summary")
    ap.add_argument("--run-url", default="")
    a = ap.parse_args()
    rows = []
    for meta_path in sorted(Path(a.artifacts).rglob("meta.json")):
        m = json.loads(meta_path.read_text())
        gp = meta_path.with_name("grade.json")
        g = json.loads(gp.read_text()) if gp.exists() else {"status": "no_grade", "resolved": False}
        rows.append({
            "instance_id": m["instance_id"], "repo": m["repo"], "difficulty": m.get("difficulty"),
            "setting": m["setting"] + (f"/{m.get('gate_backend')}" if m["setting"] == "askgate" else ""),
            "agent": m.get("agent"), "model": m.get("model"),
            "resolved": bool(g.get("resolved")), "grade_status": g.get("status"),
            "exit_status": m.get("exit_status"), "steps": m.get("steps"),
            "api_calls": m.get("api_calls", 0), "api_retries": m.get("api_retries", 0),
            "user_questions": m.get("user_questions", 0), "ask_calls": m.get("ask_calls", 0),
            "gate_counts": m.get("gate_counts", {}), "gate_backend": m.get("gate_backend"),
            "clarify": m.get("clarify"), "clarify_parse": (m.get("clarify_turn") or {}).get("parse"),
            "clarify_questions": m.get("clarify_questions", 0), "clarify_to_user": m.get("clarify_to_user", 0),
            # every question, where it went, and whether it reached the user
            "questions": [{"phase": x.get("phase", "loop"), "question": (x.get("question") or "")[:300],
                           "gate": x.get("gate"), "route": x.get("route"), "to_user": x.get("route") == "user"}
                          for x in m.get("asks", [])],
            "patch_lines": m.get("patch_lines"), "patch_files": m.get("patch_files"),
            "prompt_tokens": m.get("prompt_tokens", 0), "completion_tokens": m.get("completion_tokens", 0),
            "run_minutes": m.get("run_minutes"), "grade_minutes": g.get("grade_minutes"),
            "minutes": round((m.get("run_minutes") or 0) + (g.get("grade_minutes") or 0), 1),
        })
    rows.sort(key=lambda r: (r["instance_id"], ORDER.get(r["setting"], 9)))
    by = defaultdict(list)
    for r in rows:
        by[r["setting"]].append(r)
    totals = {s: {"runs": len(v), "resolved": sum(r["resolved"] for r in v),
                  "user_questions": sum(r["user_questions"] for r in v), "ask_calls": sum(r["ask_calls"] for r in v),
                  "clarify_questions": sum(r["clarify_questions"] for r in v),
                  "api_calls": sum(r["api_calls"] for r in v)}
              for s, v in sorted(by.items(), key=lambda kv: ORDER.get(kv[0], 9))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"run_url": a.run_url, "totals": totals, "rows": rows}, indent=1))
    lines = ["# askgate pilot results", ""]
    if a.run_url:
        lines += [f"Run: {a.run_url}", ""]
    lines += ["| task | setting | resolved | exit | steps | clarify turn | user questions | ask_user calls | gate (use/ask/assume) | API calls | retries | minutes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gc = r["gate_counts"]
        gate = f"{gc.get('use', 0)}/{gc.get('ask', 0)}/{gc.get('assume', 0)}" if r["setting"].startswith("askgate") else ""
        clar = ""
        if r["clarify"] == "first":
            clar = (f"{r['clarify_questions']} Q, {r['clarify_to_user']} to user" if r["clarify_questions"]
                    else (r["clarify_parse"] or "not reached"))
        lines.append(f"| {r['instance_id']} | {r['setting']} | {'yes' if r['resolved'] else 'no'} ({r['grade_status']}) | "
                     f"{r['exit_status']} | {r['steps']} | {clar} | {r['user_questions']} | {r['ask_calls']} | {gate} | "
                     f"{r['api_calls']} | {r['api_retries']} | {r['minutes']} |")
    lines += ["", "| setting | runs | resolved | user questions | clarify questions | ask_user calls | API calls |",
              "|---|---|---|---|---|---|---|"]
    for s, t in totals.items():
        lines.append(f"| {s} | {t['runs']} | {t['resolved']} | {t['user_questions']} | {t['clarify_questions']} | "
                     f"{t['ask_calls']} | {t['api_calls']} |")
    asked = [(r, q) for r in rows for q in r["questions"]]
    if asked:
        lines += ["", "| task | setting | phase | question | gate | route |", "|---|---|---|---|---|---|"]
        for r, q in asked:
            text = q["question"][:140].replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {r['instance_id']} | {r['setting']} | {q['phase']} | {text} | {q['gate'] or ''} | {q['route']} |")
    md = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
