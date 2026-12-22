"""Ambig-SWE's short issues must not end up in uploaded trajectories. Made-up text, no dataset content."""

import unittest

from pilot.run import redact

SHORT = "The export button does nothing when a report has more than one page and the user is not an admin."
PUBLIC = "Export is broken. Steps: open a report with two pages, then press the export button in the toolbar as a normal user."


class Redact(unittest.TestCase):
    def clean(self, content: str) -> str:
        return redact([{"role": "assistant", "content": content}], SHORT, "demo-1", PUBLIC)[0]["content"]

    def test_whole_issue(self):
        out = self.clean(f"Task:\n{SHORT}\nBegin.")
        self.assertNotIn("export button does nothing", out)
        self.assertIn("[Ambig-SWE short issue for demo-1", out)
        self.assertTrue(out.endswith("Begin."))

    def test_quote_across_lines_and_case(self):
        out = self.clean('echo "Issue: the export button does nothing\n  when a report HAS more than one page" > notes.txt')
        self.assertEqual(out, 'echo "Issue: [quote from the short issue]" > notes.txt')

    def test_two_quotes(self):
        out = self.clean("A: export button does nothing when a report has more. B: more than one page and the user is not.")
        self.assertEqual(out, "A: [quote from the short issue]. B: [quote from the short issue].")

    def test_short_overlap_and_public_text_stay(self):
        for text in ("The export button does nothing here.", "open a report with two pages, then press the export button in the toolbar"):
            self.assertEqual(self.clean(text), text)


if __name__ == "__main__":
    unittest.main()
