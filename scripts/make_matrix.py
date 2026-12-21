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
SETTINGS = {"full", "hidden", "ask", "askgate"}
pairs = None
if a.tasks.startswith("pairs:"):  # pairs:ID@setting,... reruns single jobs (e.g. after rate-limit errors); --settings is ignored
    known = {t["instance_id"]: t for t in json.loads(Path("tasks/gap96.json").read_text())["tasks"]}
    pairs = [tuple(x.strip().split("@")) for x in a.tasks[6:].split(",") if x.strip()]
    badp = [x for x in pairs if len(x) != 2 or x[0] not in known or x[1] not in SETTINGS]
    if badp or not pairs:
        raise SystemExit(f"bad pairs (want ID@setting, ID from tasks/gap96.json): {badp or a.tasks}")
    tasks = [known[i] for i, _ in pairs]
elif a.tasks.startswith("ids:"):   # ids:ID1,ID2,... picks from the 96 gap tasks without a committed list
    known = {t["instance_id"]: t for t in json.loads(Path("tasks/gap96.json").read_text())["tasks"]}
    want = [i.strip() for i in a.tasks[4:].split(",") if i.strip()]
    unknown = [i for i in want if i not in known]
    if unknown:
        raise SystemExit(f"not in tasks/gap96.json: {unknown}")
    tasks = [known[i] for i in dict.fromkeys(want)]
elif not re.fullmatch(r"[A-Za-z0-9_-]+", a.tasks) or not Path(f"tasks/{a.tasks}.json").exists():
    raise SystemExit(f"no task list tasks/{a.tasks}.json")
else:
    tasks = json.loads(Path(f"tasks/{a.tasks}.json").read_text())["tasks"]
if not tasks:
    raise SystemExit(f"tasks/{a.tasks}.json has no tasks")
if pairs is not None:
    include = [{"instance_id": i, "setting": st, "image": known[i]["image"], "name": f"{i}__{st}"} for i, st in dict.fromkeys(pairs)]
else:
    include = [{"instance_id": t["instance_id"], "setting": s, "image": t["image"], "name": f"{t['instance_id']}__{s}"}
               for t in tasks for s in settings]
per_job = a.rpm / max(1, min(a.max_parallel, len(include)))
print(f"matrix={json.dumps(include)}")
print(f"per_job_rpm={per_job:.3f}")
print(f"jobs={len(include)}")
