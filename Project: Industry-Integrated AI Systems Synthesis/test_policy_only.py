"""Verify the explicit no-model CLI mode with the bundled public datasets."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import energy_hvac_prototype
import evaluate_scenarios


class PolicyOnlyCliTests(unittest.TestCase):
    def test_demo_and_evaluator_cli_skip_llm_without_credentials(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            demo_path = Path(temporary_directory) / "demo.json"
            evaluation_path = Path(temporary_directory) / "evaluation.json"
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.dict(sys.modules, {"llm_review": None, "smolagents": None}),
                patch.object(
                    sys,
                    "argv",
                    [
                        "energy_hvac_prototype.py",
                        "--policy-only",
                        "--output",
                        str(demo_path),
                    ],
                ),
                redirect_stdout(io.StringIO()),
            ):
                energy_hvac_prototype.main()
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.dict(sys.modules, {"llm_review": None, "smolagents": None}),
                patch.object(
                    sys,
                    "argv",
                    [
                        "evaluate_scenarios.py",
                        "--policy-only",
                        "--output",
                        str(evaluation_path),
                    ],
                ),
                redirect_stdout(io.StringIO()),
            ):
                evaluate_scenarios.main()

            demo = json.loads(demo_path.read_text(encoding="utf-8"))
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))

        self.assertEqual(len(demo["dataset_runs"]), 2)
        self.assertTrue(
            all(
                run["latest_operator_review"]["llm_orchestration"]["status"]
                == "skipped"
                for run in demo["dataset_runs"]
            )
        )
        self.assertEqual(len(evaluation), 7)
        self.assertTrue(
            all(
                result["llm_orchestration"]["status"] == "skipped"
                for result in evaluation
                if result["eligible_for_operator_review"]
            )
        )
        self.assertTrue(
            all(
                result["llm_orchestration"]["status"] == "blocked_before_model"
                for result in evaluation
                if not result["eligible_for_operator_review"]
            )
        )


if __name__ == "__main__":
    unittest.main()
