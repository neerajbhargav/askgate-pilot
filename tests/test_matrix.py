"""make_matrix.py: task lists, ids: and pairs: modes (stdlib only)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    r = subprocess.run([sys.executable, "scripts/make_matrix.py", *args], cwd=ROOT, capture_output=True, text=True)
    out = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return r.returncode, out, r.stderr


class MatrixTest(unittest.TestCase):
    def test_pairs_picks_single_jobs(self):
        known = [t["instance_id"] for t in json.loads((ROOT / "tasks/gap96.json").read_text())["tasks"]][:2]
        rc, out, err = run("--tasks", f"pairs:{known[0]}@full,{known[1]}@ask,{known[0]}@full", "--rpm", "20", "--max-parallel", "16")
        self.assertEqual(rc, 0, err)
        m = json.loads(out["matrix"])
        self.assertEqual([(j["instance_id"], j["setting"]) for j in m], [(known[0], "full"), (known[1], "ask")])
        self.assertEqual(m[0]["name"], f"{known[0]}__full")
        self.assertEqual(float(out["per_job_rpm"]), 10.0)   # 20 rpm over 2 jobs

    def test_pairs_rejects_bad_input(self):
        known = json.loads((ROOT / "tasks/gap96.json").read_text())["tasks"][0]["instance_id"]
        for bad in (f"pairs:{known}@nope", "pairs:not-a-task@full", f"pairs:{known}", "pairs:"):
            rc, _, _ = run("--tasks", bad)
            self.assertNotEqual(rc, 0, bad)

    def test_task_list_times_settings(self):
        rc, out, err = run("--tasks", "pilot_core", "--settings", "full,hidden,ask,askgate", "--rpm", "20", "--max-parallel", "16")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(json.loads(out["matrix"])), 48)
        self.assertAlmostEqual(float(out["per_job_rpm"]), 1.25)


if __name__ == "__main__":
    unittest.main()
