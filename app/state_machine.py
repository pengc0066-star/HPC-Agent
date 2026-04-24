from __future__ import annotations

from dataclasses import dataclass

from .models import RecoveryDecision, RunState, SessionSnapshot


STATE_ORDER = [
    RunState.ENV_CHECK,
    RunState.ENV_PREP,
    RunState.WRITE_PYTHON,
    RunState.WRITE_SLURM,
    RunState.SUBMITTING,
    RunState.MONITORING,
    RunState.VERIFYING,
    RunState.AWAITING_CONFIRMATION,
    RunState.FINISHED,
]

STATE_MARKERS = {
    RunState.ENV_CHECK: "env_checked",
    RunState.ENV_PREP: "env_prepared",
    RunState.WRITE_PYTHON: "python_written",
    RunState.WRITE_SLURM: "slurm_written",
    RunState.SUBMITTING: "job_submitted",
    RunState.MONITORING: "job_completed",
    RunState.VERIFYING: "result_verified",
}

FORWARD_TRANSITIONS = {
    RunState.ENV_CHECK: {RunState.ENV_PREP, RunState.AWAITING_CONFIRMATION},
    RunState.ENV_PREP: {RunState.WRITE_PYTHON, RunState.AWAITING_CONFIRMATION},
    RunState.WRITE_PYTHON: {RunState.WRITE_SLURM, RunState.AWAITING_CONFIRMATION},
    RunState.WRITE_SLURM: {RunState.SUBMITTING, RunState.AWAITING_CONFIRMATION},
    RunState.SUBMITTING: {RunState.MONITORING, RunState.AWAITING_CONFIRMATION},
    RunState.MONITORING: {
        RunState.VERIFYING,
        RunState.WRITE_PYTHON,
        RunState.WRITE_SLURM,
        RunState.ENV_PREP,
        RunState.AWAITING_CONFIRMATION,
    },
    RunState.VERIFYING: {RunState.FINISHED, RunState.AWAITING_CONFIRMATION},
    RunState.AWAITING_CONFIRMATION: {
        RunState.ENV_CHECK,
        RunState.ENV_PREP,
        RunState.WRITE_PYTHON,
        RunState.WRITE_SLURM,
        RunState.SUBMITTING,
        RunState.MONITORING,
        RunState.VERIFYING,
        RunState.FINISHED,
    },
    RunState.FINISHED: set(),
}


class InvalidStateTransition(RuntimeError):
    pass


def state_rank(state: RunState) -> int:
    return STATE_ORDER.index(state)


@dataclass
class StateMachine:
    snapshot: SessionSnapshot

    def advance(self, new_state: RunState) -> None:
        if new_state == self.snapshot.current_state:
            return
        allowed = FORWARD_TRANSITIONS[self.snapshot.current_state]
        if new_state not in allowed:
            raise InvalidStateTransition(
                f"Cannot advance from {self.snapshot.current_state.value} to {new_state.value}"
            )
        marker = STATE_MARKERS.get(self.snapshot.current_state)
        if marker:
            self._mark(marker)
        self.snapshot.current_state = new_state

    def recover(self, decision: RecoveryDecision) -> None:
        self.snapshot.current_state = decision.next_state
        self.snapshot.job_id = None
        self.snapshot.monitor_pid = None
        self.snapshot.monitor_command = None
        self.snapshot.invalid_action_count = 0
        self.snapshot.notes.append(decision.summary)
        self._drop_markers_after(decision.next_state)

    def require_confirmation(self, message: str, command: str, resume_state: RunState) -> None:
        self.snapshot.current_state = RunState.AWAITING_CONFIRMATION
        self.snapshot.pending_confirmation_message = message
        self.snapshot.pending_confirmation_command = command
        self.snapshot.pending_resume_state = resume_state

    def clear_confirmation(self) -> None:
        resume_state = self.snapshot.pending_resume_state or RunState.ENV_CHECK
        self.snapshot.pending_confirmation_message = None
        self.snapshot.pending_confirmation_command = None
        self.snapshot.pending_resume_state = None
        self.snapshot.current_state = resume_state

    def mark_env_checked(self) -> None:
        self._mark("env_checked")
        self.snapshot.invalid_action_count = 0
        self.snapshot.current_state = RunState.ENV_PREP

    def mark_env_prepared(self) -> None:
        self._mark("env_prepared")
        self.snapshot.invalid_action_count = 0
        self.snapshot.current_state = RunState.WRITE_PYTHON

    def mark_python_written(self, path: str) -> None:
        self._mark("python_written")
        self.snapshot.last_python_path = path
        self.snapshot.invalid_action_count = 0
        self.snapshot.current_state = RunState.WRITE_SLURM

    def mark_slurm_written(self, path: str) -> None:
        self._mark("slurm_written")
        self.snapshot.last_slurm_path = path
        self.snapshot.invalid_action_count = 0
        self.snapshot.current_state = RunState.SUBMITTING

    def mark_job_submitted(self, job_id: str) -> None:
        self._mark("job_submitted")
        self.snapshot.job_id = job_id
        self.snapshot.last_job_summary = None
        self.snapshot.last_archive_dir = None
        self.snapshot.last_error = None
        self.snapshot.invalid_action_count = 0
        self.snapshot.current_state = RunState.MONITORING

    def mark_job_completed(self) -> None:
        self._mark("job_completed")
        self.snapshot.monitor_pid = None
        self.snapshot.monitor_command = None
        self.snapshot.current_state = RunState.VERIFYING

    def mark_verified(self, summary: str) -> None:
        self._mark("result_verified")
        self.snapshot.last_job_summary = summary
        self.snapshot.current_state = RunState.FINISHED

    def reset_for_goal(self, goal: str) -> None:
        self.snapshot.user_goal = goal
        self.snapshot.current_state = RunState.ENV_CHECK
        self.snapshot.job_id = None
        self.snapshot.last_python_path = None
        self.snapshot.last_slurm_path = None
        self.snapshot.completed_markers = []
        self.snapshot.notes = []
        self.snapshot.last_job_summary = None
        self.snapshot.pending_confirmation_message = None
        self.snapshot.pending_confirmation_command = None
        self.snapshot.pending_resume_state = None
        self.snapshot.invalid_action_count = 0
        self.snapshot.observations = {}
        self.snapshot.last_error = None
        self.snapshot.recovery_reason = None
        self.snapshot.last_archive_dir = None
        self.snapshot.monitor_pid = None
        self.snapshot.monitor_command = None

    def _mark(self, marker: str) -> None:
        if marker not in self.snapshot.completed_markers:
            self.snapshot.completed_markers.append(marker)

    def _drop_markers_after(self, state: RunState) -> None:
        allowed = {
            marker
            for candidate, marker in STATE_MARKERS.items()
            if state_rank(candidate) < state_rank(state)
        }
        self.snapshot.completed_markers = [
            marker for marker in self.snapshot.completed_markers if marker in allowed
        ]
