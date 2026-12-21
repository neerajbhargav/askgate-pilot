"""A small bash-only coding agent, in the style of mini-swe-agent.

One model call per step. The model answers with a THOUGHT and exactly one bash
block; the block runs in a fresh subshell inside the task's SWE-bench container
and the output comes back as the next message. Prompts are adapted from
mini-swe-agent's SWE-bench config (MIT, github.com/SWE-agent/mini-swe-agent).

In the "ask" and "askgate" settings the agent may also run `ask_user "question"`.
That command never reaches the container: the harness intercepts it.
- ask:     the simulated user answers (pilot/user.py).
- askgate: the gate first searches the repo and decides use / ask / assume.
           use    -> the agent gets the search hit; the user is not bothered
           ask    -> the simulated user answers
           assume -> the agent is told to state an assumption and continue

With clarify="first" (ask and askgate only), the first model call is a clarify
turn: before any command runs, the agent lists up to 3 questions for the issue's
author as "Q: " lines, or NONE. Nothing from that reply is executed. Each question
is routed exactly like an ask_user call (and counts against the same question
limit), all answers come back in one message, and then the normal loop runs with
ask_user still available. clarify="off" is the original behavior.

With clarify="ask_user" (ask and askgate only; added Dec 21 because no model ever
called ask_user on its own, in smoke runs or in a first-turn probe of three models), the
first message tells the agent to open with ask_user commands: one question per
response, up to 3, or `echo NO_QUESTIONS`. Those are ordinary ask_user calls through
the normal loop (same routing, same question limit, recorded with opening=True), so
the live ask_user path is what gets measured.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import time
import uuid

SYSTEM = """You are a helpful assistant that can interact multiple times with a computer shell to solve programming tasks.
Your response must contain exactly ONE bash code block with ONE command (or commands connected with && or ||).

Include a THOUGHT section before your command where you explain your reasoning process.
Format your response as shown in <format_example>.

<format_example>
THOUGHT: Your reasoning and analysis here

```bash
your_command_here
```
</format_example>

Failure to follow these rules will cause your response to be rejected."""

# ask and askgate only. Smoke runs on Dec 16 never saw ask_user: the model followed the
# numbered workflow (which never mentioned asking) and ignored the separate section. So
# asking is now step 1 of the workflow, the command examples show it, and the system
# prompt names it. full and hidden prompts are unchanged.
SYSTEM_ASK = SYSTEM + """

In this task you can also ask the person who reported the problem a question by making your command: ask_user "your question". The harness answers it; it never runs in the shell."""

INSTANCE = """<pr_description>
Consider the following PR description:
{task}
</pr_description>

<instructions>
# Task Instructions

## Overview
You're a software engineer interacting continuously with a computer by submitting commands.
You'll be helping implement necessary changes to meet requirements in the PR description.
Your task is specifically to make changes to non-test files in the current directory in order to fix the issue described in the PR description in a way that is general and consistent with the codebase.

IMPORTANT: This is an interactive process where you will think and issue ONE command, see its result, then think and issue your next command.

For each response:
1. Include a THOUGHT section explaining your reasoning and what you're trying to accomplish
2. Provide exactly ONE bash command to execute

## Important Boundaries
- MODIFY: Regular source code files in /testbed (this is the working directory for all your subsequent commands)
- DO NOT MODIFY: Tests, configuration files (pyproject.toml, setup.cfg, etc.)

## Recommended Workflow
{workflow}{ask_section}
## Command Execution Rules
You are operating in an environment where
1. You write a single command
2. The system executes that command in a subshell
3. You see the result
4. You write your next command

Each response should include:
1. A **THOUGHT** section where you explain your reasoning and plan
2. A single bash code block with your command

**CRITICAL REQUIREMENTS:**
- Your response SHOULD include a THOUGHT section explaining your reasoning
- Your response MUST include EXACTLY ONE bash code block
- This bash block MUST contain EXACTLY ONE command (or a set of commands connected with && or ||)
- If you include zero or multiple bash blocks, or no command at all, YOUR RESPONSE WILL FAIL
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files

## Environment Details
- You have a full Linux shell environment
- Always use non-interactive flags (-y, -f) for commands
- Avoid interactive tools like vi, nano, or any that require user input
- You have at most {steps} responses in total, so work efficiently

## Useful Command Examples

### Create a new file:
```bash
cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF
```

### Edit files with sed:
```bash
# Replace all occurrences
sed -i 's/old_string/new_string/g' filename.py
# Replace only first occurrence
sed -i 's/old_string/new_string/' filename.py
# Replace all occurrences in lines 1-10
sed -i '1,10s/old_string/new_string/g' filename.py
```

### View file content:
```bash
# View specific lines with numbers
nl -ba filename.py | sed -n '10,20p'
```
{ask_example}
## Submission
When you've completed your work (reading, editing, testing) and cannot make further progress, issue exactly the following command:

```bash
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
```

Your changes to existing files in /testbed (`git diff`) are submitted. New files you create are not, so scratch scripts are fine. Changes to test files are dropped. You cannot continue working on this task after submitting.
</instructions>"""

WORKFLOW = """1. Analyze the codebase by finding and reading relevant files
2. Create a script to reproduce the issue
3. Edit the source code to resolve the issue
4. Verify your fix works by running your script again
5. Test edge cases to ensure your fix is robust
"""

WORKFLOW_ASK = """1. Read the PR description and decide what it is missing that only the person who reported the problem knows (see "Asking the user" below). Ask for it with ask_user before you change any code
2. Analyze the codebase by finding and reading relevant files
3. Create a script to reproduce the issue
4. Edit the source code to resolve the issue
5. Verify your fix works by running your script again
6. Test edge cases to ensure your fix is robust
"""

ASK_EXAMPLE = """
### Ask the person who reported the problem (answered by the harness; nothing runs in the shell):
```bash
ask_user "What is the full error message or traceback you get?"
```
"""

ASK_SECTION = """
## Asking the user
This PR description was written in a hurry and may be missing details that only the person who reported the problem knows: the exact error or traceback, code that reproduces the problem, the output they get, what they expected instead, or their versions. Before you change any code, check whether a detail like that is missing. If it is and you cannot find it in the repository, ask the user by making this your only command:

```bash
ask_user "your question"
```

Ask one specific question per command. The user can only answer from what they experienced; they cannot see your environment or the code. You can ask at most {max_questions} questions.
"""

# Appended to the first message when clarify="first". The reply is parsed, never run.
CLARIFY = """

<before_you_start>
Before you run any command, answer one question: what do you need from the person who reported this problem that you cannot find in the repository yourself? The PR description above was shortened, so it may leave out the exact error or traceback, the code or command that reproduces the problem, the output they got, what they expected instead, or their versions.

Reply with up to 3 lines, each starting with "Q: " followed by one specific question for that person, or reply with the single word NONE if nothing is missing. Do not include a bash block in this reply: nothing from it will be run. All answers come back in one message, and then you work on the task as usual, one command per response.
</before_you_start>"""
# Appended to the first message when clarify="ask_user". The questions are real ask_user calls.
CLARIFY_ASK = """

<before_you_start>
Start by asking. Your first response must be an ask_user command with one specific question for the person who reported this problem, about a detail that only they know and that the shortened PR description above leaves out: the exact error or traceback, the code or command that reproduces the problem, the output they got, what they expected instead, or their versions. You can ask up to {n} questions this way, one per response. If nothing is missing, make your first command echo NO_QUESTIONS. After your questions, work on the task as usual.
</before_you_start>"""
OPENING_REMINDER = ("Your command was not run. In this task your first response must be an ask_user command with one "
                    "question for the person who reported the problem, or the command echo NO_QUESTIONS if nothing is "
                    "missing. Reply with exactly one of those now.")
CLARIFY_ANSWERS = "Here is what came back for your questions.\n\n{answers}\n\n{next}"
CLARIFY_NONE = "No questions were sent.\n\n{next}"
CLARIFY_NEXT = "Now work on the task. From here on, every response needs a THOUGHT section and exactly one bash block."
CLARIFY_MAX = 3

OBSERVATION = "<returncode>{rc}</returncode>\n<output>\n{output}</output>"
LONG_OBSERVATION = """<returncode>{rc}</returncode>
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
If you're using grep or find and it produced too much output, you can use a more selective search pattern.
</warning>
<output_head>
{head}
</output_head>
<elided_chars>
{elided} characters elided
</elided_chars>
<output_tail>
{tail}
</output_tail>"""
FORMAT_ERROR = """Please always provide EXACTLY ONE action in triple backticks, found {n} actions.

Please format your action in triple backticks as shown in <response_example>.

<response_example>
THOUGHT: Here are some thoughts about why you want to perform the action.

```bash
<action>
```
</response_example>

If you have completed your assignment, please consult the first message about how to submit your solution (you will not be able to continue working on this task after that)."""
TIMEOUT = "The last command <command>{cmd}</command> timed out after {t} seconds and has been killed. Please try another command and make sure to avoid those requiring interactive input."

BLOCK = re.compile(r"```bash\s*\n(.*?)\n```", re.S)
ASK = re.compile(r"(?:^|&&|;|\|\||\s)ask_user\b\s*(.*)", re.S)
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
TESTFILE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$")
# A "Q: " line anywhere in the clarify reply; tolerates bullets, numbering and bold ("1. **Q:** ...", "Q2: ...").
QLINE = re.compile(r"^[ \t>*_#+\-\d.)]*Q\s*\d*\s*\**\s*[:\uff1a]\**\s*(.*\S)\s*$", re.M)
NONE_WORD = re.compile(r"(?<![A-Za-z])NONE(?![A-Za-z])")


def unquote(raw: str) -> str:
    """The question text of an ask_user argument (only the first one if a block holds several)."""
    raw = re.split(r"\n\s*(?:ask_user\b|&&|;)", raw, maxsplit=1)[0]
    try:
        return " ".join(shlex.split(raw)).strip()
    except ValueError:
        return raw.strip().strip("'\"")


def parse_clarify(content: str, limit: int = CLARIFY_MAX) -> tuple[list[str], str]:
    """Questions from a clarify-turn reply, and how they were found:
    "questions"   Q: lines (anywhere in the reply; the first `limit` are kept)
    "ask_user"    no Q: lines, but ask_user commands inside bash blocks (never executed)
    "none"        the reply says NONE
    "unparseable" none of the above; the caller treats it as NONE and logs it
    """
    qs: list[str] = []
    for m in QLINE.finditer(content):
        q = m.group(1).strip().strip("*").strip().strip('"').strip()
        if q and re.sub(r"[^A-Za-z/]", "", q).upper() not in ("NONE", "NA", "N/A") and q[:1000] not in qs:
            qs.append(q[:1000])
    if qs:
        return qs[:limit], "questions"
    for block in BLOCK.findall(content):
        m = ASK.search(block)
        q = unquote(m.group(1))[:1000] if m else ""
        if q and q not in qs:
            qs.append(q)
    if qs:
        return qs[:limit], "ask_user"
    if NONE_WORD.search(content) or re.sub(r"[^a-z]", "", content.lower()) == "none":
        return [], "none"
    return [], "unparseable"


class Container:
    """A running SWE-bench image. Each command runs in a fresh `bash -c` subshell."""

    ENV = {"BASH_ENV": "/root/.bashrc", "PAGER": "cat", "MANPAGER": "cat", "LESS": "-R",
           "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1", "GIT_PAGER": "cat"}

    ACTIVATE = "source /opt/miniconda3/etc/profile.d/conda.sh >/dev/null 2>&1 && conda activate testbed >/dev/null 2>&1; "

    def __init__(self, image: str, cwd: str = "/testbed", timeout: int = 120):
        self.image, self.cwd, self.timeout = image, cwd, timeout
        self.name = f"pilot-{uuid.uuid4().hex[:8]}"
        self.prefix = ""
        subprocess.run(["docker", "run", "-d", "--name", self.name, "-w", cwd, image, "tail", "-f", "/dev/null"],
                       check=True, capture_output=True, timeout=900)

    def check_env(self) -> str:
        """Commands must run in the image's `testbed` conda env (BASH_ENV sources ~/.bashrc).
        If they don't, activate it explicitly in front of every command."""
        probe = 'python -c "import sys; print(sys.prefix)"'
        got = self.run(probe, timeout=60)["output"].strip()
        if "testbed" not in got:
            self.prefix = self.ACTIVATE
            got = "fallback:" + self.run(probe, timeout=60)["output"].strip()
        return got

    def run(self, command: str, timeout: int | None = None) -> dict:
        t = timeout or self.timeout
        env = sum((["-e", f"{k}={v}"] for k, v in self.ENV.items()), [])
        cmd = ["docker", "exec", "-w", self.cwd, *env, self.name, "timeout", "-k", "5", str(t), "bash", "-c",
               self.prefix + command]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=t + 30)
        except subprocess.TimeoutExpired:
            return {"rc": -1, "output": "", "timeout": True}
        out = (p.stdout + p.stderr).decode("utf-8", "replace")
        return {"rc": p.returncode, "output": out, "timeout": p.returncode == 124}

    def close(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=300)


def split_diff(diff: str) -> dict[str, str]:
    """{path: per-file diff} from a git diff."""
    files, cur, buf = {}, None, []
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if cur is not None:
                files[cur] = "".join(buf)
            m = re.match(r"diff --git a/(.*?) b/(.*)$", line.rstrip("\n"))
            cur, buf = (m.group(2) if m else line), [line]
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        files[cur] = "".join(buf)
    return files


def current_patch(box: Container, baseline: dict[str, str]) -> tuple[str, list[str]]:
    """Agent's changes to tracked non-test files (staged new files count too)."""
    r = box.run("git -c core.fileMode=false diff HEAD --no-color --binary", timeout=120)
    files = split_diff(r["output"] if r["rc"] == 0 else "")
    keep, dropped = [], []
    for path, d in files.items():
        if baseline.get(path) == d:
            continue                          # already different before the agent started
        if TESTFILE.search(path):
            dropped.append(path)
            continue
        keep.append(d)
    return "".join(keep), dropped


class Agent:
    def __init__(self, llm, box: Container, task_text: str, setting: str, step_limit: int,
                 user=None, gate=None, search=None, gate_task: str | None = None, max_questions: int = 5,
                 clarify: str = "off", log=print):
        self.llm, self.box, self.setting, self.step_limit = llm, box, setting, step_limit
        self.user, self.gate, self.search, self.gate_task = user, gate, search, gate_task
        self.max_questions, self.log = max_questions, log
        if clarify not in ("first", "ask_user", "off"):
            raise ValueError(f"clarify must be 'first', 'ask_user' or 'off', not {clarify!r}")
        self.clarify_mode = clarify if setting in ("ask", "askgate") else "off"   # full/hidden never clarify
        asking = setting in ("ask", "askgate")
        ask_section = ASK_SECTION.format(max_questions=max_questions) if asking else ""
        instance = INSTANCE.format(task=task_text.strip(), ask_section=ask_section, steps=step_limit,
                                   workflow=WORKFLOW_ASK if asking else WORKFLOW,
                                   ask_example=ASK_EXAMPLE if asking else "")
        if self.clarify_mode == "first":
            instance += CLARIFY
        elif self.clarify_mode == "ask_user":
            instance += CLARIFY_ASK.format(n=CLARIFY_MAX)
        self.ran_command = False             # opening ask_user calls are the ones before any shell command
        self.opening_reminders = 0           # ask_user mode: first commands sent back once for not opening with a question
        self.messages = [{"role": "system", "content": SYSTEM_ASK if asking else SYSTEM},
                         {"role": "user", "content": instance}]
        self.asks: list[dict] = []           # every question (clarify turn and ask_user) and what happened to it
        self.clarify: dict | None = None     # the clarify turn's parse, once it has run
        self.format_errors = 0
        self.timeouts = 0

    # --- question routing (ask_user and the clarify turn) ---
    def route(self, question: str, phase: str) -> tuple[dict, str]:
        """Send one question where the setting says. Returns (record, reply shown to the agent)."""
        rec = {"phase": phase, "question": question[:1000]}
        self.asks.append(rec)
        if not question:
            rec["route"] = "empty"
            return rec, 'Usage: ask_user "your question"'
        if len(self.asks) > self.max_questions:
            rec["route"] = "over_limit"
            return rec, "You have used all your questions. Continue with your best judgment."
        if self.setting == "askgate":
            snippets = self.search.search(question, k=3) if self.search else []
            label, info = self.gate.decide(self.gate_task, question, snippets)
            rec.update({"gate": label, "gate_info": info, "hits": [s["path"] for s in snippets]})
            if label == "use" and snippets:
                s = snippets[info.get("snippet", 0)]
                rec.update({"route": "repo", "answer_from": s["path"]})
                return rec, ("The user was not asked. A search of the repository found this, which may answer your question:\n\n"
                             f"[{s['path']}]\n{s['text']}")
            if label == "assume":
                rec["route"] = "assume"
                return rec, ("The user was not asked: this detail can be safely assumed. "
                             "Choose a sensible default, state your assumption in your THOUGHT, and continue.")
        a = self.user.answer(question)
        rec.update({"route": "user", "user_matched": a["matched"]})
        return rec, a["reply"]

    def handle_ask(self, raw: str) -> str:
        rec, reply = self.route(unquote(raw), "loop")
        rec["opening"] = not self.ran_command
        return reply

    def clarify_turn(self, content: str, resp: dict) -> str:
        """Route the clarify reply's questions; return the one message that carries every answer."""
        questions, how = parse_clarify(content)
        self.clarify = {"mode": "first", "parse": how, "questions": questions,
                        "bash_ignored": bool(BLOCK.findall(content)), "finish_reason": resp.get("finish_reason"),
                        "routed": []}
        if how == "unparseable":
            self.log(f"clarify: reply has no Q: lines and no NONE; treated as NONE: {content[:300]!r}")
        answers, first_asked = [], {}
        for q in questions:
            rec, reply = self.route(q, "clarify")
            self.clarify["routed"].append({k: rec.get(k) for k in ("question", "route", "gate", "hits", "user_matched")
                                           if k in rec})
            if rec["route"] in ("user", "repo") and reply in first_asked:    # same pieces again: don't repeat them
                reply = f'(The same as the answer to "{first_asked[reply]}" above.)'
            else:
                first_asked.setdefault(reply, q)
            head = "The person who reported the issue answered:\n" if rec["route"] == "user" else ""
            answers.append(f"Q: {q}\n{head}{reply}")
        left = max(0, self.max_questions - len(self.asks))
        more = " more" if self.asks else ""
        nxt = CLARIFY_NEXT + (f" You can still ask up to {left}{more} question{'s' if left != 1 else ''} with ask_user."
                              if left else " You have no questions left.")
        if not answers:
            return CLARIFY_NONE.format(next=nxt)
        return CLARIFY_ANSWERS.format(answers="\n\n".join(answers), next=nxt)

    def observe(self, r: dict, command: str) -> str:
        if r.get("timeout"):
            self.timeouts += 1
            return TIMEOUT.format(cmd=command[:300], t=self.box.timeout)
        out = r["output"]
        if len(out) < 10000:
            return OBSERVATION.format(rc=r["rc"], output=out)
        return LONG_OBSERVATION.format(rc=r["rc"], head=out[:5000], tail=out[-5000:], elided=len(out) - 10000)

    def run(self) -> dict:
        t0 = time.time()
        status, steps = "step_limit", 0
        while steps < self.step_limit:
            try:
                resp = self.llm.chat(self.messages)
            except RuntimeError as e:
                status = "api_error" if "budget" not in str(e) else "call_budget"
                self.log(f"model call stopped: {e}")
                break
            steps += 1
            content = resp["content"]
            self.messages.append({"role": "assistant", "content": content})
            if self.clarify_mode == "first" and self.clarify is None:
                # Clarify turn: parse questions, run nothing. The extra "clarify" key is for the
                # trajectory only (LLM.chat sends role and content).
                answer = self.clarify_turn(content, resp)
                self.messages.append({"role": "user", "content": answer, "clarify": self.clarify})
                routes = ", ".join(f"{r['route']}" + (f"/{r['gate']}" if "gate" in r else "") for r in self.clarify["routed"])
                self.log(f"step {steps}: clarify -> {self.clarify['parse']}, {len(self.clarify['questions'])} question(s)"
                         + (f" [{routes}]" if routes else "") + f" ({resp['finish_reason']}, {resp['seconds']}s)")
                continue
            blocks = BLOCK.findall(content)
            if not blocks:
                self.format_errors += 1
                self.messages.append({"role": "user", "content": FORMAT_ERROR.format(n=0)})
                self.log(f"step {steps}: format error ({resp['finish_reason']}, {resp['seconds']}s)")
                continue
            command = blocks[0].strip()
            note = f"\n(Only the first of your {len(blocks)} code blocks was run. Use exactly one per response.)" if len(blocks) > 1 else ""
            if SUBMIT in command:
                status = "submitted"
                self.log(f"step {steps}: submitted")
                break
            ask = ASK.search(command) if self.setting in ("ask", "askgate") else None
            extra = {}
            if ask:
                obs = self.handle_ask(ask.group(1)) + note
                extra = {"ask": self.asks[-1]}           # trajectory only, like "clarify" above
                self.log(f"step {steps}: ask_user -> {self.asks[-1].get('route')}"
                         + (f" (gate={self.asks[-1].get('gate')})" if self.setting == "askgate" else ""))
            elif (self.clarify_mode == "ask_user" and not self.ran_command and not self.asks
                  and "NO_QUESTIONS" not in command and self.opening_reminders == 0):
                # The opening must be a question or NO_QUESTIONS. Send the command back once, unrun.
                self.opening_reminders += 1
                obs = OPENING_REMINDER
                self.log(f"step {steps}: opening was not ask_user; command not run, reminder sent: {command.splitlines()[0][:100]}")
            else:
                self.ran_command = True
                r = self.box.run(command)
                obs = self.observe(r, command) + note
                self.log(f"step {steps}: rc={r['rc']} {resp['seconds']}s  {command.splitlines()[0][:100]}")
            left = self.step_limit - steps
            if left == 5:
                obs += "\n<warning>Only 5 responses left. Make sure your fix is in place and submit soon.</warning>"
            self.messages.append({"role": "user", "content": obs, **extra})
        return {"exit_status": status, "steps": steps, "agent_seconds": round(time.time() - t0, 1)}
