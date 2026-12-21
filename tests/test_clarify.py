"""Agent routing tests with a mock LLM, container, user, gate and search (stdlib only).

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilot import llm as llm_mod  # noqa: E402
from pilot.agent import ASK_EXAMPLE, ASK_SECTION, CLARIFY, INSTANCE, WORKFLOW_ASK, Agent, parse_clarify  # noqa: E402
from pilot.run import ask_stats, build_parser  # noqa: E402

TASK = "Short issue text."


def bash(cmd: str, thought: str = "THOUGHT: Next step.") -> str:
    return f"{thought}\n\n```bash\n{cmd}\n```"


SUBMIT = bash("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "THOUGHT: Done.")


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []
        self.stats = {"calls": 0}

    def chat(self, messages):
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            raise RuntimeError("API call budget for this job is used up")
        self.stats["calls"] += 1
        return {"content": self.replies.pop(0), "finish_reason": "stop", "seconds": 0.0}


class FakeBox:
    timeout = 120

    def __init__(self):
        self.commands: list[str] = []

    def run(self, command, timeout=None):
        self.commands.append(command)
        return {"rc": 0, "output": f"ran: {command}\n", "timeout": False}


class FakeUser:
    def __init__(self):
        self.questions: list[str] = []

    def answer(self, question):
        self.questions.append(question)
        return {"reply": f"Here is what I have:\n\nanswer to <{question}>", "matched": True}


class FakeGate:
    name = "fake"

    def __init__(self, labels):
        self.labels = list(labels)
        self.seen: list[str] = []

    def decide(self, task, question, snippets):
        self.seen.append(question)
        label = self.labels.pop(0)
        return label, ({"overlap": 0.5, "snippet": 0} if label == "use" else {"overlap": 0.0})


class FakeSearch:
    def search(self, query, k=3):
        return [{"source": "repo", "path": "pkg/parser.py:1", "text": "def parse(x):\n    return 42  # the parser"}]


def make(setting, replies, clarify="first", gate_labels=(), max_questions=5, step_limit=10):
    llm, box, user, logs = FakeLLM(replies), FakeBox(), FakeUser(), []
    gate = FakeGate(gate_labels) if setting == "askgate" else None
    search = FakeSearch() if setting == "askgate" else None
    agent = Agent(llm, box, TASK, setting, step_limit, user=user, gate=gate, search=search, gate_task=TASK,
                  max_questions=max_questions, clarify=clarify, log=logs.append)
    return agent, llm, box, user, gate, logs


class ClarifyTurnTests(unittest.TestCase):
    def test_ask_sends_every_question_to_the_user_in_one_message(self):
        reply = "THOUGHT: The traceback and the command are missing.\n\nQ: What is the full traceback?\nQ: Which command did you run?"
        agent, llm, box, user, _, _ = make("ask", [reply, bash("ls"), SUBMIT])
        out = agent.run()
        self.assertEqual(out["exit_status"], "submitted")
        self.assertEqual(out["steps"], 3)                       # the clarify turn counts as a step
        self.assertEqual(user.questions, ["What is the full traceback?", "Which command did you run?"])
        self.assertEqual(box.commands, ["ls"])                  # nothing ran before the answers came back
        m = agent.messages
        self.assertIn("<before_you_start>", m[1]["content"])
        self.assertEqual(m[2], {"role": "assistant", "content": reply})
        answers = m[3]
        self.assertEqual(answers["role"], "user")
        self.assertTrue(answers["content"].startswith("Here is what came back for your questions."))
        self.assertIn("answer to <What is the full traceback?>", answers["content"])
        self.assertIn("answer to <Which command did you run?>", answers["content"])
        self.assertIn("You can still ask up to 3 more questions with ask_user.", answers["content"])
        self.assertEqual(answers["clarify"]["parse"], "questions")
        self.assertEqual([r["route"] for r in answers["clarify"]["routed"]], ["user", "user"])
        self.assertEqual([(a["phase"], a["route"]) for a in agent.asks], [("clarify", "user"), ("clarify", "user")])
        # the second model call saw the answers; the LLM is handed the annotated messages
        self.assertEqual(llm.calls[1][-1]["content"], answers["content"])
        stats = ask_stats(agent.asks)
        self.assertEqual((stats["ask_calls"], stats["clarify_questions"], stats["clarify_to_user"], stats["user_questions"]),
                         (0, 2, 2, 2))

    def test_askgate_routes_each_question_by_its_gate_label(self):
        reply = "Q: Where is the parser defined?\nQ: What output did you get?\nQ: Which Python version are you on?"
        agent, _, box, user, gate, _ = make("askgate", [reply, bash("ls"), SUBMIT], gate_labels=["use", "ask", "assume"])
        agent.run()
        self.assertEqual(gate.seen, ["Where is the parser defined?", "What output did you get?",
                                     "Which Python version are you on?"])
        self.assertEqual(user.questions, ["What output did you get?"])   # only the "ask" one reaches the user
        self.assertEqual([a["route"] for a in agent.asks], ["repo", "user", "assume"])
        self.assertEqual([a["gate"] for a in agent.asks], ["use", "ask", "assume"])
        text = agent.messages[3]["content"]
        self.assertIn("[pkg/parser.py:1]\ndef parse(x):", text)          # use: the best repo snippet is the answer
        self.assertIn("answer to <What output did you get?>", text)
        self.assertIn("state your assumption in your THOUGHT", text)    # assume: pick a default, say it
        self.assertEqual([r["gate"] for r in agent.clarify["routed"]], ["use", "ask", "assume"])
        self.assertEqual(box.commands, ["ls"])
        stats = ask_stats(agent.asks)
        self.assertEqual(stats["gate_counts"], {"use": 1, "ask": 1, "assume": 1})
        self.assertEqual((stats["clarify_questions"], stats["clarify_to_user"], stats["user_questions"]), (3, 1, 1))

    def test_repeated_answers_are_not_repeated(self):
        agent, _, _, user, _, _ = make("ask", ["Q: Traceback?\nQ: Error message?", SUBMIT])
        user.answer = lambda q: {"reply": "Here is what I have:\n\nTraceback ...", "matched": True}
        agent.run()
        text = agent.messages[3]["content"]
        self.assertEqual(text.count("Traceback ..."), 1)
        self.assertIn('(The same as the answer to "Traceback?" above.)', text)
        self.assertEqual([a["route"] for a in agent.asks], ["user", "user"])    # both still count as reaching the user

    def test_askgate_use_with_no_search_hits_goes_to_the_user(self):
        agent, _, _, user, _, _ = make("askgate", ["Q: Anything?", SUBMIT], gate_labels=["use"])
        agent.search = None
        agent.run()
        self.assertEqual(user.questions, ["Anything?"])
        self.assertEqual(agent.asks[0]["route"], "user")

    def test_none_sends_nothing(self):
        agent, _, box, user, _, _ = make("ask", ["THOUGHT: The description has what I need.\n\nNONE", bash("ls"), SUBMIT])
        agent.run()
        self.assertEqual(user.questions, [])
        self.assertEqual(agent.clarify["parse"], "none")
        self.assertTrue(agent.messages[3]["content"].startswith("No questions were sent."))
        self.assertIn("You can still ask up to 5 questions with ask_user.", agent.messages[3]["content"])
        self.assertEqual(box.commands, ["ls"])

    def test_unparseable_reply_is_treated_as_none_logged_and_never_run(self):
        reply = bash("ls -la /testbed", "THOUGHT: Let me look around first.")
        agent, _, box, user, _, logs = make("ask", [reply, bash("pwd"), SUBMIT])
        agent.run()
        self.assertEqual(agent.clarify["parse"], "unparseable")
        self.assertTrue(agent.clarify["bash_ignored"])
        self.assertEqual(box.commands, ["pwd"])                  # the clarify reply's bash never runs
        self.assertEqual(user.questions, [])
        self.assertTrue(agent.messages[3]["content"].startswith("No questions were sent."))
        self.assertTrue(any("treated as NONE" in line for line in logs))

    def test_bash_in_a_reply_with_questions_is_ignored(self):
        reply = "Q: What is the traceback?\n\n```bash\nrm -rf /testbed\n```"
        agent, _, box, user, _, _ = make("ask", [reply, SUBMIT])
        agent.run()
        self.assertEqual(box.commands, [])
        self.assertTrue(agent.clarify["bash_ignored"])
        self.assertEqual(user.questions, ["What is the traceback?"])

    def test_clarify_off_is_the_original_behavior(self):
        agent, llm, box, _, _, _ = make("ask", [bash("ls"), SUBMIT], clarify="off")
        out = agent.run()
        expected = INSTANCE.format(task=TASK, ask_section=ASK_SECTION.format(max_questions=5), steps=10,
                                   workflow=WORKFLOW_ASK, ask_example=ASK_EXAMPLE)
        self.assertEqual(agent.messages[1]["content"], expected)
        self.assertNotIn("<before_you_start>", llm.calls[0][1]["content"])
        self.assertEqual(box.commands, ["ls"])
        self.assertIsNone(agent.clarify)
        self.assertEqual(out["steps"], 2)
        self.assertEqual([m["role"] for m in agent.messages], ["system", "user", "assistant", "user", "assistant"])

    def test_full_and_hidden_never_clarify(self):
        for setting in ("full", "hidden"):
            agent, _, box, user, _, _ = make(setting, [bash("ls"), SUBMIT], clarify="first")
            agent.run()
            self.assertEqual(agent.clarify_mode, "off")
            self.assertNotIn("<before_you_start>", agent.messages[1]["content"])
            self.assertNotIn("ask_user", agent.messages[1]["content"])
            self.assertEqual(box.commands, ["ls"])
            self.assertEqual(user.questions, [])

    def test_ask_user_stays_available_and_shares_the_question_limit(self):
        replies = ["Q: First?\nQ: Second?", bash('ask_user "Third?"'), bash('ask_user "Fourth?"'), SUBMIT]
        agent, _, box, user, _, _ = make("ask", replies, max_questions=3)
        agent.run()
        self.assertIn("You can still ask up to 1 more question with ask_user.", agent.messages[3]["content"])
        self.assertEqual(user.questions, ["First?", "Second?", "Third?"])
        self.assertEqual([(a["phase"], a["route"]) for a in agent.asks],
                         [("clarify", "user"), ("clarify", "user"), ("loop", "user"), ("loop", "over_limit")])
        self.assertEqual(agent.messages[5]["ask"]["question"], "Third?")    # trajectory note on the observation
        self.assertEqual(box.commands, [])
        stats = ask_stats(agent.asks)
        self.assertEqual((stats["ask_calls"], stats["clarify_questions"], stats["user_questions"]), (2, 2, 3))

    def test_api_error_on_the_clarify_turn_stops_cleanly(self):
        agent, _, box, _, _, _ = make("ask", [])
        out = agent.run()
        self.assertEqual(out["exit_status"], "call_budget")
        self.assertIsNone(agent.clarify)
        self.assertEqual(box.commands, [])

    def test_bad_clarify_value(self):
        with self.assertRaises(ValueError):
            make("ask", [], clarify="sometimes")

    def test_real_user_rule_gate_and_repo_search(self):
        """The real simulated user, rule gate and repo search behind the clarify turn (no Docker, no API)."""
        from pilot.gate import RuleGate
        from pilot.repo_index import RepoSearch
        from pilot.user import SimulatedUser
        issue = ("Unicode method names cause UnicodeDecodeError\n"
                 "This works:\n\n```\nrequests.request(method='POST', url=u'http://httpbin.org/post', files=files)\n```\n\n"
                 "But with method=u'POST' I get:\n\n```\nTraceback (most recent call last):\n  File \"t.py\", line 6\n"
                 "UnicodeDecodeError: 'ascii' codec can't decode byte 0xcf in position 140\n```\n\n"
                 "I'm on Python 2.7.2 with requests 1.2.3.")
        files = {"requests/models.py": "\n".join(["class PreparedRequest(object):",
                                                  "    def prepare_method(self, method):",
                                                  "        '''Prepares the given HTTP method.'''",
                                                  "        self.method = method",
                                                  "        if self.method is not None:",
                                                  "            self.method = self.method.upper()"] * 3)}
        files.update({   # distractors, so BM25 has something to rank against
            "requests/cookies.py": "def cookiejar_from_dict(cookie_dict, cookiejar=None):\n    return cookiejar",
            "requests/auth.py": "class HTTPBasicAuth(AuthBase):\n    '''Attaches HTTP Basic Authentication to a Request.'''",
            "requests/hooks.py": "def dispatch_hook(key, hooks, hook_data):\n    return hook_data"})
        reply = ("Q: Can you share the full traceback you get?\nQ: How does prepare_method handle the HTTP method?\n"
                 "Q: Which Python version and environment are you on?")
        llm, box, logs = FakeLLM([reply, SUBMIT]), FakeBox(), []
        agent = Agent(llm, box, TASK, "askgate", 10, user=SimulatedUser(issue), gate=RuleGate(),
                      search=RepoSearch(files), gate_task="Unicode HTTP method names cause a UnicodeDecodeError.",
                      clarify="first", log=logs.append)
        agent.run()
        routed = {r["question"]: (r["gate"], r["route"]) for r in agent.clarify["routed"]}
        self.assertEqual(routed["Can you share the full traceback you get?"], ("ask", "user"))
        self.assertEqual(routed["How does prepare_method handle the HTTP method?"], ("use", "repo"))
        self.assertEqual(routed["Which Python version and environment are you on?"][0], "assume")
        self.assertIn("UnicodeDecodeError: 'ascii' codec", agent.messages[3]["content"])
        self.assertIn("[requests/models.py:1]", agent.messages[3]["content"])


class ParseTests(unittest.TestCase):
    def test_formats(self):
        text = "THOUGHT: a few gaps.\n1. **Q:** What is X?\n2. Q2: What is Y?\n- Q: What is Z?\nQ: A fourth one?"
        self.assertEqual(parse_clarify(text), (["What is X?", "What is Y?", "What is Z?"], "questions"))
        self.assertEqual(parse_clarify("**Q**: Bold label?"), (["Bold label?"], "questions"))
        self.assertEqual(parse_clarify('Q: "Quoted?"\nQ: "Quoted?"'), (["Quoted?"], "questions"))

    def test_none(self):
        for text in ("NONE", "none", "None.", "THOUGHT: nothing is missing.\n\nNONE", "Q: NONE", "**NONE**"):
            self.assertEqual(parse_clarify(text), ([], "none"), text)

    def test_ask_user_fallback(self):
        self.assertEqual(parse_clarify('THOUGHT: x\n\n```bash\nask_user "What version?"\n```'),
                         (["What version?"], "ask_user"))

    def test_unparseable(self):
        for text in ("Let me check the repository first.", "FAQ: not a question line", "", bash("ls")):
            self.assertEqual(parse_clarify(text), ([], "unparseable"), text)

    def test_prompt_mentions_the_contract(self):
        self.assertIn('"Q: "', CLARIFY)
        self.assertIn("NONE", CLARIFY)
        self.assertIn("up to 3", CLARIFY)


class PlumbingTests(unittest.TestCase):
    def test_cli_default_is_first(self):
        a = build_parser().parse_args(["--instance", "x", "--setting", "ask", "--out", "o"])
        self.assertEqual(a.clarify, "first")
        b = build_parser().parse_args(["--instance", "x", "--setting", "ask", "--out", "o", "--clarify", "off"])
        self.assertEqual(b.clarify, "off")

    def test_ask_stats_treats_old_records_as_ask_user_calls(self):
        stats = ask_stats([{"question": "q", "route": "user"}, {"question": "r", "route": "assume", "gate": "assume"}])
        self.assertEqual((stats["ask_calls"], stats["clarify_questions"], stats["user_questions"]), (2, 0, 1))

    def test_llm_sends_only_role_and_content(self):
        sent = {}

        def fake_urlopen(req, timeout=None):
            sent.update(json.loads(req.data))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                          "usage": {}}).encode())

        client = llm_mod.LLM("m", rpm=60000, api_key="k")
        with mock.patch.object(llm_mod.urllib.request, "urlopen", fake_urlopen):
            out = client.chat([{"role": "user", "content": "hi", "clarify": {"parse": "none"}, "ask": {"q": 1}}])
        self.assertEqual(out["content"], "ok")
        self.assertEqual(sent["messages"], [{"role": "user", "content": "hi"}])

    def test_summary_lists_questions_and_who_got_them(self):
        meta = {"instance_id": "a__b-1", "repo": "a/b", "setting": "askgate", "gate_backend": "rule", "clarify": "first",
                "clarify_turn": {"parse": "questions"}, "exit_status": "submitted", "steps": 3, "api_calls": 3,
                "clarify_questions": 2, "clarify_to_user": 1, "user_questions": 1, "ask_calls": 0,
                "gate_counts": {"use": 1, "ask": 1},
                "asks": [{"phase": "clarify", "question": "Where is it?", "gate": "use", "route": "repo"},
                         {"phase": "clarify", "question": "What | output?", "gate": "ask", "route": "user"}]}
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp, "artifacts", "run-a__b-1__askgate")
            run_dir.mkdir(parents=True)
            (run_dir / "meta.json").write_text(json.dumps(meta))
            (run_dir / "grade.json").write_text(json.dumps({"status": "resolved", "resolved": True}))
            p = subprocess.run([sys.executable, "-m", "pilot.summarize", "--artifacts", str(Path(tmp, "artifacts")),
                                "--out", str(Path(tmp, "summary"))], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            row = json.loads(Path(tmp, "summary", "summary.json").read_text())["rows"][0]
            md = Path(tmp, "summary", "summary.md").read_text()
        self.assertEqual((row["clarify"], row["clarify_parse"], row["clarify_questions"], row["clarify_to_user"]),
                         ("first", "questions", 2, 1))
        self.assertEqual([(q["gate"], q["route"], q["to_user"]) for q in row["questions"]],
                         [("use", "repo", False), ("ask", "user", True)])
        self.assertIn("| 2 Q, 1 to user |", md)
        self.assertIn("What \\| output?", md)


if __name__ == "__main__":
    unittest.main()
