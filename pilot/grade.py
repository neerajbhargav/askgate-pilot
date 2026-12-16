"""Grade one run with the official SWE-bench harness (swebench 5) and write grade.json.

The harness applies the patch in a fresh container from the same image, runs the
task's FAIL_TO_PASS and PASS_TO_PASS tests, and reports resolved / unresolved.
Uses the pinned SWE-bench Verified parquet from pilot/data.py.

Usage: python -m pilot.grade --out out/<instance>__<setting>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    out = Path(a.out)
    grade = {"resolved": False, "status": "error"}
    t0 = time.time()
    try:
        pred = json.loads((out / "pred.jsonl").read_text().splitlines()[0])
        iid, model = pred["instance_id"], pred["model_name_or_path"]
        if not pred["model_patch"].strip():
            grade["status"] = "empty_patch"
        else:
            dataset = str(data._fetch(data.VERIFIED))
            run_id = f"pilot-{int(time.time())}"
            cmd = [sys.executable, "-m", "swebench.harness.run_evaluation", "-d", dataset, "-s", "test",
                   "-i", iid, "-p", str(out / "pred.jsonl"), "--max_workers", "1", "-id", run_id,
                   "-t", str(a.timeout), "--report_dir", str(out / "eval")]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout + 900)
            (out / "eval").mkdir(exist_ok=True)
            (out / "eval" / "harness.log").write_text(p.stdout[-20000:] + "\n--- stderr ---\n" + p.stderr[-20000:])
            logdir = Path("logs/run_evaluation") / run_id / model.replace("/", "__") / iid
            if logdir.exists():
                shutil.copytree(logdir, out / "eval" / "instance", dirs_exist_ok=True)
            report = logdir / "report.json"
            if report.exists():
                r = json.loads(report.read_text()).get(iid, {})
                ts = r.get("tests_status", {})
                grade = {"resolved": bool(r.get("resolved")), "status": "resolved" if r.get("resolved") else "unresolved",
                         "patch_applied": r.get("patch_successfully_applied"),
                         "fail_to_pass": {k: len(v) for k, v in ts.get("FAIL_TO_PASS", {}).items()},
                         "pass_to_pass": {k: len(v) for k, v in ts.get("PASS_TO_PASS", {}).items()}}
            else:
                grade["status"] = "patch_failed_or_harness_error"
    except Exception as e:                       # always leave a grade.json behind
        grade["error"] = f"{type(e).__name__}: {e}"[:500]
    grade["grade_minutes"] = round((time.time() - t0) / 60, 2)
    (out / "grade.json").write_text(json.dumps(grade, indent=1))
    print(json.dumps(grade))


if __name__ == "__main__":
    main()
