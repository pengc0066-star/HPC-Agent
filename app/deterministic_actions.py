from __future__ import annotations

from .models import ActionProposal, ActionType, SessionSnapshot


def build_env_check_action() -> ActionProposal:
    return ActionProposal(
        action_type=ActionType.PROBE_ENV,
        rationale="Probe remote working directory and core scheduler tools.",
        command="pwd; which python 2>/dev/null || true; which sbatch 2>/dev/null || true; which squeue 2>/dev/null || true; sinfo -h -o '%P %a %l %D %t %G' 2>/dev/null | head -n 20 || true",
    )


def build_complete_env_prep_action() -> ActionProposal:
    return ActionProposal(
        action_type=ActionType.COMPLETE_ENV_PREP,
        rationale="No explicit missing dependencies are known; proceed to code generation.",
    )


def build_submit_action() -> ActionProposal:
    return ActionProposal(
        action_type=ActionType.SUBMIT_JOB,
        rationale="State machine reached SUBMITTING; submit the current Slurm script deterministically.",
    )


def should_skip_planner(snapshot: SessionSnapshot) -> bool:
    return snapshot.current_state.value in {"ENV_CHECK", "ENV_PREP", "SUBMITTING"}
