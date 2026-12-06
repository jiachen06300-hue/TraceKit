import asyncio
import tempfile
import unittest
from pathlib import Path

from eval.apibank_sandbox import APIBankSandbox, load_apibank_api_classes, load_apibank_tasks
from eval.run_eval import format_report_markdown, run_apibank_eval


class TestAPIBankSandboxEval(unittest.TestCase):
    def test_apibank_sandbox_loads_and_grades_isolated_tasks(self):
        classes = load_apibank_api_classes()
        self.assertIn("GetUserToken", classes)
        self.assertIn("AddAgenda", classes)
        self.assertIn("Calculator", classes)

        tasks = load_apibank_tasks(limit=5)
        self.assertGreater(len(tasks), 0)

        for task in tasks:
            sandbox = APIBankSandbox(api_classes=classes)
            tools = sandbox.get_tool_definitions(task["required_apis"])
            self.assertGreaterEqual(len(tools), 1)
            for call in task["expected_calls"]:
                sandbox.call_api(call["api_name"], call["param_dict"])
            grade = sandbox.grade_against_groundtruth(task["expected_calls"])
            self.assertTrue(grade["passed"], f"Task failed in sandbox: {task['task_id']} -> {grade}")

    def test_mock_ablation_runner_produces_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = asyncio.run(
                run_apibank_eval(
                    modes=["baseline", "folded", "self_evolving"],
                    limit=5,
                    mock=True,
                    output_dir=Path(tmp),
                )
            )
            self.assertEqual(report["task_count"], 5)
            self.assertEqual(report["summary"]["baseline"]["pass_at_1"], 1.0)
            self.assertGreater(report["summary"]["self_evolving"]["cache_hit_rate"], 0.0)
            md = format_report_markdown(report)
            self.assertIn("KV Cache Hit Rate", md)


if __name__ == "__main__":
    unittest.main()
