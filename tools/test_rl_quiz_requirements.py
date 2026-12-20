"""Regression tests: python tools/test_rl_quiz_requirements.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from quizcode import encode
from student_repos import block_files, QUIZ_PLACEHOLDER

TOOLS = Path(__file__).resolve().parent


class QuizRequirementsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.nb = self.root / "source.ipynb"
        self.nb.write_text("{}", encoding="utf-8")

    def issue(self, block, weeks=None, org="rl-course-misis"):
        args = SimpleNamespace(source=self.nb, block=block, org=org, weeks=weeks)
        return set(block_files(args))

    def test_issue_all_blocks(self):
        for block, weeks in [(1, [1, 2]), (2, [3, 4]), (3, [5]), (4, [])]:
            expected = {f"hw{block}/homework.ipynb"}
            expected |= {f"hw{block}/quiz/week{w:02d}.txt" for w in weeks}
            with self.subTest(block=block):
                self.assertEqual(self.issue(block), expected)

    def test_issue_explicit_and_wrong_weeks(self):
        self.assertEqual(self.issue(3, "5"), self.issue(3))
        with self.assertRaises(SystemExit):
            self.issue(4, "7,8")
        with self.assertRaises(SystemExit):
            self.issue(5)

    def test_other_course_issue_unchanged(self):
        self.assertEqual(self.issue(4, org="optimisation-misis-2026"),
                         {"hw4/homework.ipynb", "hw4/quiz/week07.txt", "hw4/quiz/week08.txt"})

    def write_quiz(self, block, week, text):
        path = self.root / f"hw{block}/quiz/week{week:02d}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def check(self, block, repo="rl-course-misis/rl-test"):
        # Bash expands an existing glob and passes it literally when no files exist.
        return subprocess.run(
            f'"{sys.executable}" "{TOOLS / "check_quiz_code.py"}" --required hw{block}/quiz/*.txt',
            shell=True, cwd=self.root, env={**os.environ, "GITHUB_REPOSITORY": repo},
            text=True, capture_output=True,
        )

    def test_hw4_empty_missing_and_invalid_placeholders(self):
        self.assertEqual(self.check(4).returncode, 0)
        self.write_quiz(4, 7, QUIZ_PLACEHOLDER.format(week=7))
        self.write_quiz(4, 8, QUIZ_PLACEHOLDER.format(week=8))
        self.assertEqual(self.check(4).returncode, 0)
        self.write_quiz(4, 8, "invalid")
        self.assertEqual(self.check(4).returncode, 0)

    def test_hw1_and_hw2_require_both_files(self):
        for block in (1, 2):
            first, second = 2 * block - 1, 2 * block
            self.assertEqual(self.check(block).returncode, 1)
            self.write_quiz(block, first, encode(first, "TEST01", [0, 1]))
            self.assertEqual(self.check(block).returncode, 1)
            self.write_quiz(block, second, QUIZ_PLACEHOLDER.format(week=second))
            self.assertEqual(self.check(block).returncode, 1)
            self.write_quiz(block, second, encode(second, "TEST01", [0, 1]))
            self.assertEqual(self.check(block).returncode, 0)

    def test_hw3_only_week5(self):
        self.assertEqual(self.check(3).returncode, 1)
        self.write_quiz(3, 5, encode(5, "TEST01", [0, 1]))
        self.write_quiz(3, 6, QUIZ_PLACEHOLDER.format(week=6))
        self.assertEqual(self.check(3).returncode, 0)

    def test_bad_checksum_and_wrong_week(self):
        self.write_quiz(3, 5, "W5:TEST01:AB:0000")
        self.assertEqual(self.check(3).returncode, 1)
        self.write_quiz(3, 5, encode(6, "TEST01", [0, 1]))
        self.assertEqual(self.check(3).returncode, 1)

    def test_other_course_check_unchanged(self):
        self.write_quiz(4, 7, QUIZ_PLACEHOLDER.format(week=7))
        self.assertEqual(self.check(4, "optimisation-misis-2026/numopt-test").returncode, 1)
        self.write_quiz(4, 7, encode(7, "TEST01", [0, 1]))
        self.assertEqual(self.check(4, "optimisation-misis-2026/numopt-test").returncode, 0)

    def test_notebook_still_checked(self):
        hw = self.root / "hw4"
        hw.mkdir()
        nb = hw / "homework.ipynb"
        # Run both commands exactly as the existing student workflow does.
        def both():
            self.assertEqual(self.check(4).returncode, 0)
            return subprocess.run([sys.executable, str(TOOLS / "check_homework.py"), str(nb)],
                                  capture_output=True).returncode
        cell = {"cell_type": "code", "execution_count": None, "source": "# TODO", "outputs": []}
        nb.write_text(json.dumps({"cells": [cell]}))
        self.assertEqual(both(), 1)
        cell.update(execution_count=1, source="print(1)")
        nb.write_text(json.dumps({"cells": [cell]}))
        self.assertEqual(both(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
