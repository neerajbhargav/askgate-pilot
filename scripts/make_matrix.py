"""Build the job matrix and each job's share of the request budget (stdlib only).

Prints GitHub Actions outputs: matrix=<json> and per_job_rpm=<float>.
Each job gets rpm / min(max_parallel, jobs), so all jobs together stay at or
under `rpm` (the free tier's cap is 40 per account, shared with anything else
using the same key).
"""

import argparse
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="smoke")
ap.add_argument("--settings", default="full,hidden,ask,askgate")
ap.add_argument("--rpm", type=float, default=30)
ap.add_argument("--max-parallel", type=int, default=4)
a = ap.parse_args()

settings = [s.strip() for s in a.settings.split(",") if s.strip()]
bad = set(settings) - {"full", "hidden", "ask", "askgate"}
if bad:
    raise SystemExit(f"unknown settings: {bad}")
if a.rpm > 36:
    raise SystemExit("rpm above 36 leaves no headroom under the 40/minute free-tier cap")
if not re.fullmatch(r"[A-Za-z0-9_-]+", a.tasks) or not Path(f"tasks/{a.tasks}.json").exists():
    raise SystemExit(f"no task list tasks/{a.tasks}.json")
tasks = json.loads(Path(f"tasks/{a.tasks}.json").read_text())["tasks"]
if not tasks:
    raise SystemExit(f"tasks/{a.tasks}.json has no tasks")
include = [{"instance_id": t["instance_id"], "setting": s, "image": t["image"], "name": f"{t['instance_id']}__{s}"}
           for t in tasks for s in settings]
per_job = a.rpm / max(1, min(a.max_parallel, len(include)))
print(f"matrix={json.dumps(include)}")
print(f"per_job_rpm={per_job:.3f}")
print(f"jobs={len(include)}")
