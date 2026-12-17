"""Write tasks/NAME.json for a given list of instance ids, in the order given.

The ids come from a JSON file holding "ids" (like tasks/gap_ids.json) or "tasks"
(like tasks/pilot50.json), or from --id. Each task gets its repo, SWE-bench
Verified difficulty and image, and the image is checked on Docker Hub, the same
way scripts/make_tasks.py does for the pilot list. Extra per-task fields in a
"tasks" input are kept.

Usage:
  python scripts/task_list.py --ids tasks/gap_ids.json --name gap96 --rule "..."
  python scripts/task_list.py --id psf__requests-1921 --id pytest-dev__pytest-5262 --name screen1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import data  # noqa: E402
from make_tasks import hub_size  # noqa: E402


def read_ids(path: str) -> list[dict]:
    d = json.loads(Path(path).read_text())
    if "tasks" in d:
        return [t if isinstance(t, dict) else {"instance_id": t} for t in d["tasks"]]
    return [{"instance_id": i} for i in d["ids"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="JSON file with 'ids' or 'tasks'")
    ap.add_argument("--id", action="append", default=[], help="an instance id (repeatable)")
    ap.add_argument("--name", required=True, help="writes tasks/NAME.json")
    ap.add_argument("--rule", default="", help="how the list was chosen (stored in meta)")
    ap.add_argument("--no-image-check", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.name):
        raise SystemExit("--name must be letters, digits, - or _")
    items = (read_ids(a.ids) if a.ids else []) + [{"instance_id": i} for i in a.id]
    if not items:
        raise SystemExit("no ids given")
    seen, rows = set(), []
    for it in items:
        i = it["instance_id"]
        if i in seen:
            continue
        seen.add(i)
        t = data.task(i)
        size = None if a.no_image_check else hub_size(t["image"])
        row = {"instance_id": i, "repo": t["repo"], "difficulty": t["difficulty"], "image": t["image"],
               "image_bytes": size}
        row.update({k: v for k, v in it.items() if k not in row})
        rows.append(row)
        print(f"{i:32s} {t['difficulty']:16s} {'unchecked' if a.no_image_check else 'MISSING' if size is None else f'{size / 1e9:.2f} GB'}",
              flush=True)
    missing = [] if a.no_image_check else [r["instance_id"] for r in rows if r["image_bytes"] is None]
    meta = {"n": len(rows), "rule": a.rule, "source": a.ids or "command line", "missing_images": missing}
    out = Path("tasks") / f"{a.name}.json"
    out.write_text(json.dumps({"meta": meta, "tasks": rows}, indent=1) + "\n")
    print(f"\nwrote {out}: {len(rows)} tasks; images missing on Docker Hub: {missing or 'none'}")


if __name__ == "__main__":
    main()
