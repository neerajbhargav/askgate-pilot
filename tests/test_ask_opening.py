"""ask_user opening mode (clarify="ask_user"), prompt changes and the streaming client (stdlib only).

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pilot import llm as llm_mod  # noqa: E402
from pilot.agent import OPENING_REMINDER, SYSTEM, SYSTEM_ASK, unquote  # noqa: E402
from pilot.run import ask_stats  # noqa: E402
from test_clarify import SUBMIT, bash, make  # noqa: E402


class OpeningTests(unittest.TestCase):
    def test_opening_question_is_a_real_ask_user_call(self):
        agent, llm, box, user, _, _ = make("ask", [bash('ask_user "What is the traceback?"'), bash("ls"), SUBMIT],
                                           clarify="ask_user")
        agent.run()
        self.assertIn("<before_you_start>", llm.calls[0][1]["content"])
        self.assertIn("Start by asking", llm.calls[0][1]["content"])
        self.assertEqual(user.questions, ["What is the traceback?"])
        self.assertEqual(box.commands, ["ls"])
        self.assertEqual([(a["phase"], a["route"], a["opening"]) for a in agent.asks], [("loop", "user", True)])
        self.assertEqual(agent.opening_reminders, 0)
        st = ask_stats(agent.asks)
        self.assertEqual((st["ask_calls"], st["opening_asks"], st["user_questions"]), (1, 1, 1))

    def test_a_first_shell_command_is_sent_back_once_unrun(self):
        agent, llm, box, user, _, logs = make("ask", [bash("ls"), bash('ask_user "Which input?"'), bash("ls -l"),
                                                      bash('ask_user "Expected output?"'), SUBMIT], clarify="ask_user")
        agent.run()
        self.assertEqual(agent.messages[3]["content"], OPENING_REMINDER)
        self.assertEqual(box.commands, ["ls -l"])                 # the first "ls" never ran
        self.assertEqual(user.questions, ["Which input?", "Expected output?"])
        self.assertEqual([a["opening"] for a in agent.asks], [True, False])
        self.assertEqual(agent.opening_reminders, 1)
        self.assertTrue(any("reminder sent" in m for m in logs))

    def test_reminder_is_sent_only_once(self):
        agent, _, box, user, _, _ = make("ask", [bash("ls"), bash("pwd"), SUBMIT], clarify="ask_user")
        agent.run()
        self.assertEqual(box.commands, ["pwd"])
        self.assertEqual(user.questions, [])
        self.assertEqual(agent.opening_reminders, 1)

    def test_no_questions_runs_without_a_reminder(self):
        agent, _, box, user, _, _ = make("ask", [bash("echo NO_QUESTIONS"), bash("ls"), SUBMIT], clarify="ask_user")
        agent.run()
        self.assertEqual(box.commands, ["echo NO_QUESTIONS", "ls"])
        self.assertEqual(agent.opening_reminders, 0)

    def test_askgate_routes_opening_questions_through_the_gate(self):
        agent, _, box, user, gate, _ = make("askgate", [bash('ask_user "Where is the parser?"'),
                                                        bash('ask_user "What did you expect?"'), SUBMIT],
                                            clarify="ask_user", gate_labels=["use", "ask"])
        agent.run()
        self.assertEqual(gate.seen, ["Where is the parser?", "What did you expect?"])
        self.assertEqual([a["route"] for a in agent.asks], ["repo", "user"])
        self.assertEqual(user.questions, ["What did you expect?"])

    def test_full_and_hidden_prompts_are_unchanged(self):
        for setting in ("full", "hidden"):
            agent, _, _, _, _, _ = make(setting, [SUBMIT], clarify="ask_user")
            self.assertEqual(agent.messages[0]["content"], SYSTEM)
            self.assertNotIn("ask_user", agent.messages[1]["content"])
            self.assertIn("1. Analyze the codebase by finding and reading relevant files", agent.messages[1]["content"])
            self.assertEqual(agent.clarify_mode, "off")

    def test_ask_prompt_makes_asking_step_one(self):
        agent, _, _, _, _, _ = make("ask", [SUBMIT], clarify="off")
        self.assertEqual(agent.messages[0]["content"], SYSTEM_ASK)
        body = agent.messages[1]["content"]
        self.assertIn("1. Read the PR description and decide what it is missing", body)
        self.assertIn('ask_user "What is the full error message or traceback you get?"', body)

    def test_unquote_keeps_only_the_first_question(self):
        self.assertEqual(unquote('"First?"\nask_user "Second?"'), "First?")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class StreamingTests(unittest.TestCase):
    def test_stream_is_read_and_nothink_is_sent(self):
        sse = (b'data: {"choices": [{"delta": {"reasoning_content": "hm"}}]}\n\n'
               b'data: {"choices": [{"delta": {"content": "THOUGHT: x"}}]}\n\n'
               b'data: {"choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}]}\n\n'
               b'data: {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}\n\n'
               b"data: [DONE]\n\n")
        sent = {}

        def fake(req, timeout=None):
            sent.update(json.loads(req.data))
            return _Resp(sse)

        with mock.patch.object(llm_mod.urllib.request, "urlopen", side_effect=fake):
            c = llm_mod.LLM("org/model:nothink", rpm=0, api_key="k")
            out = c.chat([{"role": "user", "content": "x"}])
        self.assertEqual((out["content"], out["reasoning"], out["finish_reason"]), ("THOUGHT: x!", "hm", "stop"))
        self.assertEqual(sent["model"], "org/model")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(sent["stream"])
        self.assertEqual((c.stats["prompt_tokens"], c.stats["completion_tokens"]), (5, 2))

    def test_disconnect_is_retried(self):
        import http.client
        seq = [http.client.RemoteDisconnected("Remote end closed connection without response"),
               _Resp(b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')]

        def fake(req, timeout=None):
            x = seq.pop(0)
            if isinstance(x, Exception):
                raise x
            return x

        with mock.patch.object(llm_mod.urllib.request, "urlopen", side_effect=fake), mock.patch.object(llm_mod.time, "sleep"):
            c = llm_mod.LLM("m", rpm=0, api_key="k")
            self.assertEqual(c.chat([{"role": "user", "content": "x"}])["content"], "ok")
        self.assertEqual(c.stats["error_counts"], {"RemoteDisconnected": 1})


if __name__ == "__main__":
    unittest.main()
