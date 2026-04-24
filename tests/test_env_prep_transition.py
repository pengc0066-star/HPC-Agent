import unittest

from app.action_guard import validate_proposal
from app.command_executor import ActionExecutor
from app.models import ActionProposal, ActionType, RunState, SessionSnapshot


class EnvPrepTransitionTests(unittest.TestCase):
    def test_complete_env_prep_is_allowed(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.ENV_PREP)
        proposal = ActionProposal(
            action_type=ActionType.COMPLETE_ENV_PREP,
            rationale="environment already ready",
        )
        self.assertEqual(validate_proposal(snapshot, proposal), [])

    def test_complete_env_prep_executes_successfully(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.ENV_PREP)
        proposal = ActionProposal(
            action_type=ActionType.COMPLETE_ENV_PREP,
            rationale="environment already ready",
        )
        result = ActionExecutor().execute(client=None, snapshot=snapshot, proposal=proposal)  # type: ignore[arg-type]
        self.assertTrue(result.success)
        self.assertEqual(result.stdout, "ENV_PREP_COMPLETE")


if __name__ == "__main__":
    unittest.main()
