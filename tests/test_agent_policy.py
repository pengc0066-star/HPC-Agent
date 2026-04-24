import unittest

from app.agent_policy import AgentPolicy
from app.models import ActionProposal, ActionType, RunState, SessionSnapshot
from app.world_state import WorldState


class AgentPolicyTests(unittest.TestCase):
    def test_write_python_legal_actions_are_bounded(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.WRITE_PYTHON, user_goal="sum")
        world = WorldState.from_snapshot(snapshot)
        legal = AgentPolicy().legal_actions(snapshot, world)
        self.assertEqual([item.action_type for item in legal], [ActionType.WRITE_PYTHON])

    def test_rejects_action_outside_legal_actions(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.WRITE_PYTHON, user_goal="sum")
        world = WorldState.from_snapshot(snapshot)
        legal = AgentPolicy().legal_actions(snapshot, world)
        proposal = ActionProposal(action_type=ActionType.SUBMIT_JOB, rationale="too early")
        issues = AgentPolicy().validate_against_legal_actions(proposal, legal)
        self.assertTrue(issues)
        self.assertIn("outside legal_actions", issues[0])

    def test_env_check_is_deterministic(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.ENV_CHECK, user_goal="sum")
        world = WorldState.from_snapshot(snapshot)
        self.assertEqual(
            AgentPolicy().deterministic_action_type(snapshot, world),
            ActionType.PROBE_ENV,
        )


if __name__ == "__main__":
    unittest.main()
