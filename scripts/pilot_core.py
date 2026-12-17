"""Build tasks/pilot_core.json from one or more full-setting screen runs.

Downloads each run's artifacts with the GitHub CLI (into local/screen/RUN_ID/),
reads every job's meta.json and grade.json, and keeps the tasks the SWE-bench
harness marked resolved. pilot_core.json uses the same "tasks" format as the
other task lists, so `tasks=pilot_core` works in the workflow. meta.screen holds
every screened task, resolved or not.

Usage: python scripts/pilot_core.py RUN_ID [RUN_ID ...] [--table] [--no-write]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import date
from pathlib import Path

REPO = "neerajbhargav/askgate-pilot"
GH = os.environ.get("GH", "gh")


def fetch(run_id: str, root: Path) -> Path:
    d = root / run_id
    if not (d / ".done").exists():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run([GH, "run", "download", run_id, "--repo", REPO, "--pattern", "run-*", "-D", str(d)], check=True)
        (d / ".done").write_text("")
    return d


def load(run_id: str, root: Path) -> list[dict]:
    rows = []
    for meta_path in sorted(fetch(run_id, root).rglob("meta.json")):
        m = json.loads(meta_path.read_text())
        gp = meta_path.with_name("grade.json")
        g = json.loads(gp.read_text()) if gp.exists() else {"status": "no_grade", "resolved": False}
        counts = m.get("api_error_counts")   # absent before this field existed; api_errors keeps only the last 5
        rows.append({
            "instance_id": m["instance_id"], "setting": m["setting"], "agent": m.get("agent"),
            "resolved": bool(g.get("resolved")), "grade_status": g.get("status"),
            "fail_to_pass": g.get("fail_to_pass"), "exit_status": m.get("exit_status"),
            "steps": m.get("steps"), "api_calls": m.get("api_calls", 0), "api_attempts": m.get("api_attempts", 0),
            "api_retries": m.get("api_retries", 0), "api_429": counts.get("429", 0) if counts is not None else None,
            "minutes": m.get("run_minutes"),
            "run": f"https://github.com/{REPO}/actions/runs/{run_id}",
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="GitHub Actions run ids of full-setting screens")
    ap.add_argument("--root", default="local/screen")
    ap.add_argument("--table", action="store_true", help="print a markdown table of every screened task")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    known = {t["instance_id"]: t for t in json.loads(Path("tasks/gap96.json").read_text())["tasks"]}
    rows = []
    for r in a.runs:
        rows += [x for x in load(r, Path(a.root)) if x["setting"] == "full" and x["agent"] == "model"]
    if a.table:
        print("| task | difficulty | resolved | grade | steps | calls | 429 retries | all retries | minutes |")
        print("|---|---|---|---|---|---|---|---|---|")
        for x in rows:
            f2p = x["fail_to_pass"] or {}
            grade = x["grade_status"] + (f" (F2P {f2p.get('success')}/{f2p.get('success', 0) + f2p.get('failure', 0)})" if f2p else "")
            print(f"| {x['instance_id']} | {known[x['instance_id']]['difficulty']} | {'yes' if x['resolved'] else 'no'} | {grade} | "
                  f"{x['steps']} | {x['api_calls']} | {'?' if x['api_429'] is None else x['api_429']} | {x['api_retries']} | {x['minutes']} |")
    core = []
    for x in rows:
        if x["resolved"]:
            t = dict(known[x["instance_id"]])
            t.update({k: x[k] for k in ("steps", "api_calls", "api_retries", "api_429", "minutes", "run")})
            core.append(t)
    calls = sum(x["api_calls"] for x in rows)
    meta = {"rule": "pilot50 gap tasks whose reference patch passes (tasks/gold_pass.json) and that the coding model "
                    "resolves under the full setting (rpm 8, 60 steps, clarify off)",
            "date": date.today().isoformat(), "runs": sorted({x["run"] for x in rows}),
            "screened": len(rows), "resolved": len(core), "api_calls": calls,
            "api_attempts": sum(x["api_attempts"] for x in rows), "api_retries": sum(x["api_retries"] for x in rows),
            "screen": [{k: x[k] for k in ("instance_id", "resolved", "grade_status", "steps", "api_calls", "api_retries",
                                           "api_429", "minutes", "run")} for x in rows]}
    print(f"screened {len(rows)}, resolved {len(core)}, calls {calls}, attempts {meta['api_attempts']}, retries {meta['api_retries']}")
    print("resolved:", [t["instance_id"] for t in core])
    if not a.no_write:
        Path("tasks/pilot_core.json").write_text(json.dumps({"meta": meta, "tasks": core}, indent=1) + "\n")
        print("wrote tasks/pilot_core.json")


if __name__ == "__main__":
    main()
