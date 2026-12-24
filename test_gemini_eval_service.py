import ast
import inspect
import os
import unittest
from unittest.mock import MagicMock, patch

from scripts import gemini_eval_service as service


class FakeThread:
    def __init__(self, target=None, **kwargs):
        self.target = target
        self.kwargs = kwargs
        self.started = False

    def start(self):
        self.started = True


class GeminiEvaluationServiceTests(unittest.TestCase):
    def setUp(self):
        with service.state_lock:
            service.run_state.update({
                "started": False,
                "status": "idle",
                "exit_code": None,
                "error_type": None,
            })
        service.finished.set()
        service.app.testing = True
        self.client = service.app.test_client()

    def test_health_check_does_not_start_evaluation(self):
        with patch.object(service, "run_evaluation") as run:
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})
        run.assert_not_called()
        self.assertFalse(service.run_state["started"])

    def test_run_endpoint_is_disabled_without_trigger_secret(self):
        with patch.dict(os.environ, {"EVALUATION_TRIGGER_TOKEN": ""}, clear=False):
            response = self.client.post(
                "/run",
                headers={"X-Evaluation-Trigger-Token": "anything"},
            )
        self.assertEqual(response.status_code, 404)
        self.assertFalse(service.run_state["started"])

    def test_run_endpoint_rejects_wrong_trigger_secret(self):
        with patch.dict(
            os.environ,
            {"EVALUATION_TRIGGER_TOKEN": "correct-private-token"},
            clear=False,
        ):
            response = self.client.post(
                "/run",
                headers={"X-Evaluation-Trigger-Token": "wrong-token"},
            )
        self.assertEqual(response.status_code, 404)
        self.assertFalse(service.run_state["started"])

    def test_authorized_run_is_started_once_and_not_repeated(self):
        threads = []

        def make_thread(**kwargs):
            thread = FakeThread(**kwargs)
            threads.append(thread)
            return thread

        with (
            patch.dict(
                os.environ,
                {
                    "EVALUATION_TRIGGER_TOKEN": "correct-private-token",
                    "RENDER_EXTERNAL_URL": "",
                },
                clear=False,
            ),
            patch.object(service.threading, "Thread", side_effect=make_thread),
            patch.object(service, "run_evaluation", return_value=0) as run,
        ):
            headers = {"X-Evaluation-Trigger-Token": "correct-private-token"}
            first = self.client.post("/run", headers=headers)
            second = self.client.post("/run", headers=headers)

            self.assertEqual(first.status_code, 202)
            self.assertEqual(first.get_json(), {"status": "started"})
            self.assertEqual(second.status_code, 409)
            self.assertEqual(len(threads), 2)
            self.assertTrue(all(thread.started for thread in threads))

            # Run the captured worker synchronously to avoid a background task in CI.
            threads[0].target()
            self.assertEqual(service.run_state["status"], "completed")
            self.assertEqual(service.run_state["exit_code"], 0)
            self.assertTrue(service.finished.is_set())
            run.assert_called_once()

    def test_evaluation_mode_selects_open_answer_runner_without_running_it(self):
        with patch("scripts.gemini_open_answer_eval.main") as runner:
            selected = service.select_evaluation_runner("open_answer")
        self.assertIs(selected, runner)
        runner.assert_not_called()

    def test_evaluation_mode_defaults_to_multiple_choice(self):
        with patch("scripts.gemini_live_eval.main") as runner:
            selected = service.select_evaluation_runner("multiple_choice")
        self.assertIs(selected, runner)
        runner.assert_not_called()

    def test_unknown_evaluation_mode_is_rejected_before_any_run(self):
        with self.assertRaises(ValueError):
            service.select_evaluation_runner("unknown")

    def test_service_main_contains_no_automatic_evaluation_start(self):
        source = inspect.getsource(service.main)
        tree = ast.parse(source)
        calls = [
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        self.assertNotIn("run_once", calls)
        self.assertNotIn("start_evaluation", calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
