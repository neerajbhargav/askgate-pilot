"""Pick the coding model: two agent turns on a toy task per candidate, no container.

Checks the response format (THOUGHT + exactly one bash block), whether the
command is sensible, and latency. 2 calls per model.
Usage: NVIDIA_API_KEY=... python scripts/model_probe.py model1 model2 ...
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot.agent import ASK_EXAMPLE, ASK_SECTION, BLOCK, INSTANCE, SYSTEM_ASK, WORKFLOW_ASK  # noqa: E402
from pilot.llm import LLM  # noqa: E402

TASK = "calc.add() gives wrong results: add(2, 3) returns -1. It should return 5."
OBS = "<returncode>0</returncode>\n<output>\n./calc.py:3:def add(a, b):\n./calc.py:4:    return a - b\n</output>"

out = []
for model in sys.argv[1:]:
    llm = LLM(model, rpm=20, temperature=0.0, max_tokens=8192, timeout=240)
    msgs = [{"role": "system", "content": SYSTEM_ASK},
            {"role": "user", "content": INSTANCE.format(task=TASK, ask_section=ASK_SECTION.format(max_questions=5), steps=30,
                                                        workflow=WORKFLOW_ASK, ask_example=ASK_EXAMPLE)}]
    row = {"model": model, "turns": []}
    for turn in range(2):
        t0 = time.time()
        try:
            r = llm.chat(msgs, tries=3)
        except Exception as e:
            row["turns"].append({"error": str(e)[:200], "seconds": round(time.time() - t0, 1)})
            break
        blocks = BLOCK.findall(r["content"])
        row["turns"].append({"seconds": round(time.time() - t0, 1), "n_blocks": len(blocks),
                             "thought": "THOUGHT" in r["content"], "finish": r["finish_reason"],
                             "command": blocks[0][:160] if blocks else r["content"][-160:],
                             "completion_tokens": r["usage"].get("completion_tokens")})
        msgs += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": OBS}]
    row["retries"] = llm.stats["retries"]
    out.append(row)
    print(json.dumps(row), flush=True)
Path("local").mkdir(exist_ok=True)
Path("local/model_probe.json").write_text(json.dumps(out, indent=1))
