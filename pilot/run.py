"""Run one task in one setting and write everything the grader and summary need.

Settings
  full     the original GitHub issue; no asking
  hidden   the shortened (underspecified) issue; no asking
  ask      shortened issue + ask_user, answered by the simulated user
  askgate  shortened issue + ask_user, routed through the gate first

--clarify first (default) gives ask and askgate one clarify turn before any command
runs: up to 3 "Q: " questions, routed like ask_user, answered in one message.
--clarify off is the original behavior (earlier runs used it).

Usage:
  python -m pilot.run --instance sympy__sympy-20590 --setting askgate --model nvidia/nemotron-3-ultra-550b-a55b \
      --rpm 7.5 --step-limit 50 --gate-backend rule --out out/sympy__sympy-20590__askgate
  --agent gold applies the reference patch instead of calling a model (pipeline check, no API calls).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from . import data
from .agent import Agent, Container, current_patch, split_diff

SETTINGS = ("full", "hidden", "ask", "askgate")
QUOTE, WORD = 8, re.compile(r"[A-Za-z0-9_']+")


def log(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ask_stats(asks: list[dict]) -> dict:
    """Question counts for meta.json. Records without a phase (older runs) are ask_user calls."""
    routes = Counter(x.get("route") for x in asks)
    clar = [x for x in asks if x.get("phase") == "clarify"]
    return {
        "ask_calls": sum(1 for x in asks if x.get("phase", "loop") == "loop"),   # ask_user commands
        "opening_asks": sum(1 for x in asks if x.get("opening")),               # ask_user before any shell command
        "clarify_questions": len(clar),
        "clarify_to_user": sum(1 for x in clar if x.get("route") == "user"),
        "user_questions": routes.get("user", 0),                                # both phases
        "gate_counts": dict(Counter(x["gate"] for x in asks if "gate" in x)),
        "routes": dict(routes),
        "asks": asks,
    }


def ensure_image(image: str) -> float:
    t0 = time.time()
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        subprocess.run(["docker", "pull", "-q", image], check=True, timeout=1800)
    return round(time.time() - t0, 1)


def redact(messages: list[dict], text: str, iid: str, public: str = "") -> list[dict]:
    """Ambig-SWE has no license, so its short issues are not republished in artifacts: not whole, and not as a quote of
    QUOTE or more words in a row that the public issue (public) doesn't have."""
    note = f"[Ambig-SWE short issue for {iid}, sha1 {hashlib.sha1(text.encode()).hexdigest()[:10]}; fetched at run time, not redistributed]"
    own = _word_runs(text) - _word_runs(public)

    def clean(s: str) -> str:
        s = s.replace(text.strip(), note)
        words = list(WORD.finditer(s))
        low = [m.group().lower() for m in words]
        quoted = {j for i in range(len(low) - QUOTE + 1) if tuple(low[i:i + QUOTE]) in own for j in range(i, i + QUOTE)}
        for last in sorted((j for j in quoted if j + 1 not in quoted), reverse=True):      # from the end, so positions stay valid
            first = last
            while first - 1 in quoted:
                first -= 1
            s = s[:words[first].start()] + "[quote from the short issue]" + s[words[last].end():]
        return s

    return [dict(m, content=clean(m["content"])) for m in messages]


def _word_runs(text: str) -> set[tuple[str, ...]]:
    w = [m.group().lower() for m in WORD.finditer(text)]
    return {tuple(w[i:i + QUOTE]) for i in range(len(w) - QUOTE + 1)}


def execute(a, t, task_text: str, meta: dict):
    meta["pull_seconds"] = ensure_image(t["image"])
    log(f"image ready in {meta['pull_seconds']}s: {t['image']}")
    box = Container(t["image"])
    messages, stats, asks = [], {"calls": 0}, []
    try:
        meta["env_python"] = box.check_env()
        log(f"python in container: {meta['env_python']}")
        base = box.run("git -c core.fileMode=false diff HEAD --no-color --binary", timeout=120)
        baseline = split_diff(base["output"]) if base["rc"] == 0 else {}
        meta["baseline_dirty_files"] = sorted(baseline)
        user = gate = search = None
        if a.setting in ("ask", "askgate") or a.agent == "gold":
            from .user import SimulatedUser
            user = SimulatedUser(t["original_issue"])
        if a.setting == "askgate" or a.agent == "gold":
            from .gate import make_gate
            from .repo_index import RepoSearch, tracked_files
            ti = time.time()
            search = RepoSearch(tracked_files(box.name))
            offsets = json.loads(a.gate_offsets) if a.gate_offsets else None
            gate = make_gate(a.gate_backend, a.gate_adapter, offsets) if a.setting == "askgate" else None
            meta["index_seconds"], meta["index_chunks"] = round(time.time() - ti, 1), len(search.chunks)
            log(f"repo index: {len(search.chunks)} chunks in {meta['index_seconds']}s")

        if a.agent == "gold":
            # Pipeline check: exercise user, search and gate once, then submit the reference patch.
            q = "Can you share the full error message or traceback you see?"
            hits = search.search(q, 3)
            meta["gold_check"] = {"user": user.answer(q)["matched"], "hits": [h["path"] for h in hits]}
            if gate:
                meta["gold_check"]["gate"] = gate.decide(t["short_issue"], q, hits)[0]
            p = subprocess.run(["docker", "exec", "-i", "-w", "/testbed", box.name, "git", "apply", "-"],
                               input=t["gold_patch"].encode(), capture_output=True)
            meta.update({"exit_status": "submitted" if p.returncode == 0 else "gold_apply_failed", "steps": 0})
        else:
            from .llm import LLM
            llm = LLM(a.model, rpm=a.rpm, temperature=a.temperature, max_tokens=a.max_tokens,
                      max_calls=a.step_limit)
            agent = Agent(llm, box, task_text, a.setting, a.step_limit, user=user, gate=gate, search=search,
                          gate_task=t["short_issue"], max_questions=a.max_questions, clarify=a.clarify, log=log)
            try:
                meta.update(agent.run())
            except KeyboardInterrupt:          # workflow cancelled (SIGINT/SIGTERM): keep what we have
                meta.update({"exit_status": "cancelled", "steps": llm.stats["calls"]})
                log("cancelled; saving partial trajectory and patch")
            except Exception:                  # keep the partial trajectory and whatever patch exists
                import traceback
                meta.update({"exit_status": "harness_error", "error": traceback.format_exc()[-3000:]})
                log("agent crashed:\n" + meta["error"])
            messages, stats, asks = agent.messages, llm.stats, agent.asks
            meta.update({"format_errors": agent.format_errors, "timeouts": agent.timeouts,
                         "clarify_turn": agent.clarify, "opening_reminders": agent.opening_reminders})
        patch, dropped = current_patch(box, baseline)
    finally:
        box.close()
    return messages, stats, asks, patch, dropped


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--setting", required=True, choices=SETTINGS)
    ap.add_argument("--model", default="nvidia/nemotron-3.5-super-vl-120b-a12b:nothink")  # Ultra: 404 since Dec 21
    ap.add_argument("--rpm", type=float, default=7.5, help="this job's share of the requests/minute budget")
    ap.add_argument("--step-limit", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-questions", type=int, default=5)
    ap.add_argument("--gate-backend", default="rule", choices=("rule", "model"))
    ap.add_argument("--gate-adapter", default=None)
    ap.add_argument("--gate-offsets", default=None, help='JSON, e.g. {"use":0,"ask":-0.3,"assume":-0.6}')
    ap.add_argument("--clarify", default="first", choices=("first", "ask_user", "off"),
                    help="ask/askgate: first = one clarify turn (up to 3 Q: lines) before any command; "
                         "ask_user = open with up to 3 ask_user commands, one per response; off = original behavior")
    ap.add_argument("--agent", default="model", choices=("model", "gold"))
    ap.add_argument("--out", required=True)
    return ap


def main():
    import signal
    signal.signal(signal.SIGTERM, _interrupt)        # Actions sends SIGINT, then SIGTERM, on cancel
    a = build_parser().parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = data.task(a.instance)
    task_text = t["original_issue"] if a.setting == "full" else t["short_issue"]
    meta = {"instance_id": a.instance, "repo": t["repo"], "difficulty": t["difficulty"], "setting": a.setting,
            "agent": a.agent, "model": a.model if a.agent == "model" else "gold", "temperature": a.temperature,
            "step_limit": a.step_limit, "rpm": a.rpm, "gate_backend": a.gate_backend if a.setting == "askgate" else None,
            "clarify": a.clarify if a.setting in ("ask", "askgate") and a.agent == "model" else None,
            "image": t["image"], "datasets": {"ambig": data.AMBIG[:2], "verified": data.VERIFIED[:2]}}
    t0 = time.time()
    messages, stats, asks, patch, dropped, failed = [], {}, [], "", [], None
    try:
        messages, stats, asks, patch, dropped = execute(a, t, task_text, meta)
    except Exception as e:                     # still write meta/pred so the summary shows the failure
        import traceback
        failed = f"{type(e).__name__}: {e}"
        meta.update({"exit_status": "harness_error", "error": traceback.format_exc()[-3000:]})
        log(f"harness error: {failed}")
    meta.update({
        "api_calls": stats.get("calls", 0), "api_attempts": stats.get("attempts", 0), "api_retries": stats.get("retries", 0),
        "prompt_tokens": stats.get("prompt_tokens", 0), "completion_tokens": stats.get("completion_tokens", 0),
        "reasoning_tokens": stats.get("reasoning_tokens", 0), "api_seconds": round(stats.get("seconds", 0.0), 1),
        "api_errors": stats.get("errors", [])[-5:], "api_error_counts": stats.get("error_counts", {}),
        **ask_stats(asks),
        "patch_files": sorted(split_diff(patch)), "patch_lines": patch.count("\n"), "dropped_test_files": dropped,
        "run_minutes": round((time.time() - t0) / 60, 2),
    })
    if a.setting != "full":
        messages = redact(messages, t["short_issue"], a.instance, t["original_issue"])
    (out / "trajectory.json").write_text(json.dumps(messages, indent=1))
    (out / "patch.diff").write_text(patch)
    pred = {"instance_id": a.instance, "model_name_or_path": f"askgate-pilot__{a.setting}", "model_patch": patch}
    (out / "pred.jsonl").write_text(json.dumps(pred) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"done: {meta['exit_status']}, {meta.get('steps')} steps, {meta['api_calls']} API calls, "
        f"{meta['user_questions']} user questions ({meta['clarify_to_user']} from the clarify turn), "
        f"patch {meta['patch_lines']} lines {meta['patch_files']}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
