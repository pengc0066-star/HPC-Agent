from __future__ import annotations

from dataclasses import dataclass

from .models import ActionProposal, ActionType, RunState, SessionSnapshot
from .world_state import WorldState


DETERMINISTIC_STATES = {
    RunState.ENV_CHECK,
    RunState.ENV_PREP,
    RunState.SUBMITTING,
    RunState.MONITORING,
    RunState.VERIFYING,
    RunState.FINISHED,
}


@dataclass(frozen=True)
class LegalAction:
    action_type: ActionType
    reason: str


class AgentPolicy:
    def legal_actions(self, snapshot: SessionSnapshot, world: WorldState) -> list[LegalAction]:
        state = snapshot.current_state
        if state == RunState.ENV_CHECK:
            return [LegalAction(ActionType.PROBE_ENV, "Observe scheduler and Python environment.")]
        if state == RunState.ENV_PREP:
            return [
                LegalAction(ActionType.INSTALL_DEP, "Install missing Python dependencies if last_error names them."),
                LegalAction(ActionType.COMPLETE_ENV_PREP, "No dependency repair is currently required."),
            ]
        if state == RunState.WRITE_PYTHON:
            return [LegalAction(ActionType.WRITE_PYTHON, "Create or repair the Python program.")]
        if state == RunState.WRITE_SLURM:
            return [LegalAction(ActionType.WRITE_SLURM, "Create or repair the Slurm script.")]
        if state == RunState.SUBMITTING:
            return [LegalAction(ActionType.SUBMIT_JOB, "Submit the current Slurm script.")]
        if state == RunState.VERIFYING:
            return [
                LegalAction(ActionType.VERIFY_RESULT, "Verify result artifacts if needed."),
                LegalAction(ActionType.FINISH, "Finish when the goal is satisfied."),
            ]
        if state == RunState.AWAITING_CONFIRMATION:
            return [LegalAction(ActionType.REQUEST_CONFIRMATION, "Wait for explicit user approval.")]
        if state == RunState.FINISHED:
            return [LegalAction(ActionType.FINISH, "Task already finished.")]
        return []

    def deterministic_action_type(self, snapshot: SessionSnapshot, world: WorldState) -> ActionType | None:
        state = snapshot.current_state
        if state == RunState.ENV_CHECK:
            return ActionType.PROBE_ENV
        if state == RunState.ENV_PREP and not snapshot.last_error:
            return ActionType.COMPLETE_ENV_PREP
        if state == RunState.SUBMITTING:
            return ActionType.SUBMIT_JOB
        return None

    def validate_against_legal_actions(
        self,
        proposal: ActionProposal,
        legal_actions: list[LegalAction],
    ) -> list[str]:
        legal_types = {item.action_type for item in legal_actions}
        if proposal.action_type not in legal_types:
            allowed = ", ".join(sorted(item.value for item in legal_types)) or "none"
            return [f"Action {proposal.action_type.value} is outside legal_actions: {allowed}."]
        return []
