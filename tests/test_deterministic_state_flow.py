import unittest
from unittest.mock import patch

from app.hpc_client import CommandResult
from app.models import AppConfig, APIConfig, ExecutionResult, HPCConfig, RunState, SessionSnapshot, Settings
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
    def __init__(self):
        self.actions: list[str] = []

    def execute(self, client, snapshot, proposal):
        self.actions.append(proposal.action_type.value)
        if proposal.action_type.value == "PROBE_ENV":
            return ExecutionResult(True, stdout="pwd\n/usr/bin/sbatch")
        if proposal.action_type.value == "COMPLETE_ENV_PREP":
            return ExecutionResult(True, stdout="ENV_PREP_COMPLETE")
        raise AssertionError(f"unexpected action {proposal.action_type.value}")


class FakeBrain:
    def propose_action(self, prompt: str):
        raise AssertionError("planner should not be called during ENV_CHECK/ENV_PREP")


class DeterministicStateFlowTests(unittest.TestCase):
    def test_env_check_and_env_prep_are_deterministic(self) -> None:
        snapshot = SessionSnapshot(
            user_goal="parallel sum",
            current_state=RunState.ENV_CHECK,
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=2),
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.JsonSessionStore", return_value=FakeStore(snapshot)
        ), patch("app.agent_runtime.HPCClient", return_value=FakeClient()), patch(
            "app.agent_runtime.LLMBrain", return_value=FakeBrain()
        ):
            orchestrator = Orchestrator("config.yaml", "session.json")
            executor = FakeExecutor()
            orchestrator.executor = executor
            orchestrator.run_goal("parallel sum")

            self.assertEqual(executor.actions, ["PROBE_ENV", "COMPLETE_ENV_PREP"])
            self.assertEqual(orchestrator.snapshot.current_state, RunState.WRITE_PYTHON)
            self.assertIn("env_checked", orchestrator.snapshot.completed_markers)
            self.assertIn("env_prepared", orchestrator.snapshot.completed_markers)


if __name__ == "__main__":
    unittest.main()
