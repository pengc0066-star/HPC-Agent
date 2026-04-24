import unittest
from unittest.mock import patch
import contextlib
import io

from app.hpc_client import CommandResult
from app.models import AppConfig, APIConfig, HPCConfig, RunState, SessionSnapshot, Settings
from app.orchestrator import Orchestrator


class FakeStore:
    def __init__(self, snapshot: SessionSnapshot):
        self.snapshot = snapshot

    def load(self) -> SessionSnapshot:
        return self.snapshot

    def save(self, snapshot: SessionSnapshot) -> None:
        self.snapshot = snapshot


class FakeClient:
    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def execute(self, command: str, timeout: int | None = None) -> CommandResult:
        return CommandResult("", "", 0)


class FakeExecutor:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def execute(self, client, snapshot, proposal):
        self.calls += 1
        return self.result


class FakeMonitor:
    def __init__(self):
        self.calls = 0

    def wait_for_completion(self, client, job_id, user_goal):
        self.calls += 1
        raise AssertionError("should not monitor on failed submission")


class FakeBrain:
    def propose_action(self, prompt: str):
        raise AssertionError("planner should not be called in SUBMITTING state")


class SubmittingDeterminismTests(unittest.TestCase):
    def test_submitting_bypasses_planner_and_recovers_to_slurm_on_failure(self) -> None:
        snapshot = SessionSnapshot(
            user_goal="parallel sum",
            current_state=RunState.SUBMITTING,
            remote_cwd="/remote/workspace",
            last_python_path="/remote/workspace/sum_parallel.py",
            last_slurm_path="/remote/workspace/sum_parallel.slurm",
            completed_markers=["env_checked", "env_prepared", "python_written", "slurm_written"],
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=1),
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.JsonSessionStore", return_value=FakeStore(snapshot)
        ), patch("app.agent_runtime.HPCClient", return_value=FakeClient()), patch(
            "app.agent_runtime.LLMBrain", return_value=FakeBrain()
        ), patch("app.agent_runtime.JobMonitor", return_value=FakeMonitor()):
            orchestrator = Orchestrator("config.yaml", "session.json")
            orchestrator.executor = FakeExecutor(
                result=type(
                    "Result",
                    (),
                    {
                        "success": False,
                        "stdout": "",
                        "stderr": "sbatch: error: Unable to open file sum_parallel.slurm",
                        "exit_code": 1,
                        "job_id": None,
                        "requires_confirmation": False,
                    },
                )()
            )
            with contextlib.redirect_stdout(io.StringIO()):
                orchestrator.run_goal("parallel sum")

            self.assertEqual(orchestrator.executor.calls, 1)
            self.assertEqual(orchestrator.snapshot.current_state, RunState.WRITE_SLURM)
            self.assertIsNone(orchestrator.snapshot.job_id)


if __name__ == "__main__":
    unittest.main()


