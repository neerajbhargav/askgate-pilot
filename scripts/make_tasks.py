"""Pick the pilot's tasks: 50 from the six projects the gate never saw, fixed seed.

Stratified by project (largest-remainder rounding), then checks every task's
SWE-bench image exists on Docker Hub. The smoke list is two quick tasks from the
50 ("<15 min fix", different projects, small images).

Usage: python scripts/make_tasks.py [--n 50] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import data  # noqa: E402


def hub_size(image: str) -> int | None:
    name, tag = image.split(":") if ":" in image.split("/")[-1] else (image, "latest")
    ns, repo = name.split("/", 1)
    url = f"https://hub.docker.com/v2/namespaces/{ns}/repositories/{repo}/tags/{tag}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            d = json.load(r)
        return d.get("full_size") if d.get("tag_status", "active") == "active" else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="JSON file with {'rule': ..., 'ids': [...]}: pick only from these tasks")
    a = ap.parse_args()
    ids = data.all_ids(data.TEST_PROJECTS)
    only = json.load(open(a.only)) if a.only else None
    if only:
        allowed = set(only["ids"])
        ids = [i for i in ids if i in allowed]
    by = {p: [i for i in ids if data._rows("ambig")[i]["repo"] == p] for p in data.TEST_PROJECTS}
    by = {p: v for p, v in by.items() if v}
    total = len(ids)
    quota = {p: a.n * len(v) / total for p, v in by.items()}
    alloc = {p: int(q) for p, q in quota.items()}
    for p in sorted(quota, key=lambda p: quota[p] - alloc[p], reverse=True)[: a.n - sum(alloc.values())]:
        alloc[p] += 1
    rng = random.Random(a.seed)
    picked = []
    for p in by:
        picked += rng.sample(by[p], alloc[p])
    rows = []
    for i in sorted(picked):
        t = data.task(i)
        size = hub_size(t["image"])
        rows.append({"instance_id": i, "repo": t["repo"], "difficulty": t["difficulty"], "image": t["image"],
                     "image_bytes": size})
        print(f"{i:32s} {t['difficulty']:16s} {'MISSING' if size is None else f'{size / 1e9:.2f} GB'}", flush=True)
    missing = [r["instance_id"] for r in rows if r["image_bytes"] is None]
    meta = {"seed": a.seed, "n": len(rows), "per_project": alloc, "pool": dict(Counter(data._rows('ambig')[i]['repo'] for i in ids)),
            "missing_images": missing, "datasets": {"ambig": data.AMBIG[:2], "verified": data.VERIFIED[:2]},
            "filter": only["rule"] if only else None}
    Path("tasks").mkdir(exist_ok=True)
    Path("tasks/pilot50.json").write_text(json.dumps({"meta": meta, "tasks": rows}, indent=1) + "\n")
    quick = sorted([r for r in rows if r["difficulty"] == "<15 min fix" and r["image_bytes"]], key=lambda r: r["image_bytes"])
    smoke, seen = [], set()
    for r in quick:
        if r["repo"] not in seen:
            smoke.append(r)
            seen.add(r["repo"])
        if len(smoke) == 2:
            break
    Path("tasks/smoke.json").write_text(json.dumps({"meta": {"from": "pilot50.json", "rule": "<15 min fix, different projects, smallest images"},
                                                    "tasks": smoke}, indent=1) + "\n")
    print(f"\n{len(rows)} tasks {alloc}; images missing on Docker Hub: {missing or 'none'}")
    print("smoke:", [r["instance_id"] for r in smoke])


if __name__ == "__main__":
    main()
