"""Fetch task data at runtime from Hugging Face. Nothing from Ambig-SWE is stored in this repo.

- Ambig-SWE (cmu-lti/interactive-swe): SWE-bench Verified tasks with a shortened,
  underspecified issue (`problem_statement`) next to the original (`original_issue`).
  It has no license on Hugging Face, so we only download it at run time.
- SWE-bench Verified (SWE-bench/SWE-bench_Verified): the Docker image, test script
  and log parser that the swebench grader needs.

Both downloads are pinned to a dataset commit so runs are reproducible.
"""

from __future__ import annotations

import os
import urllib.request
from functools import lru_cache
from pathlib import Path

CACHE = Path(os.environ.get("PILOT_CACHE", "data"))
AMBIG = ("cmu-lti/interactive-swe", "a56830ede5eee0925cb7d735d422a207927925bd",
         "updated_test-00000-of-00001.parquet")
VERIFIED = ("SWE-bench/SWE-bench_Verified", "78f471bf655a3137b2e8a75af1501690ec009ec3",
            "data/test-00000-of-00001.parquet")
# The gate was trained on django, matplotlib and scikit-learn and tuned on astropy,
# xarray and pylint. The pilot only uses these, which it never saw.
TEST_PROJECTS = ["sympy/sympy", "sphinx-doc/sphinx", "pytest-dev/pytest", "psf/requests",
                 "mwaskom/seaborn", "pallets/flask"]


def _fetch(spec: tuple[str, str, str]) -> Path:
    repo, rev, fname = spec
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / f"{repo.replace('/', '__')}__{rev[:8]}.parquet"
    if not dst.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{fname}"
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    return dst


@lru_cache(maxsize=None)
def _rows(which: str) -> dict[str, dict]:
    import pyarrow.parquet as pq
    spec = AMBIG if which == "ambig" else VERIFIED
    return {r["instance_id"]: r for r in pq.read_table(_fetch(spec)).to_pylist()}


def task(instance_id: str) -> dict:
    """Everything one run needs about a task."""
    a, v = _rows("ambig")[instance_id], _rows("verified")[instance_id]
    return {
        "instance_id": instance_id,
        "repo": a["repo"],
        "short_issue": a["problem_statement"],      # underspecified (Ambig-SWE)
        "original_issue": a["original_issue"],      # what the user actually knows
        "image": v["image"],
        "difficulty": v.get("difficulty"),
        "gold_patch": v["patch"],
    }


def all_ids(projects=None) -> list[str]:
    rows = _rows("ambig")
    return sorted(k for k, r in rows.items() if projects is None or r["repo"] in projects)
