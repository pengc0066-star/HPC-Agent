from __future__ import annotations

import posixpath

from .models import ActionProposal, ActionType, RunState, SessionSnapshot


ALLOWED_ACTIONS = {
    RunState.ENV_CHECK: {ActionType.PROBE_ENV, ActionType.REQUEST_CONFIRMATION, ActionType.FINISH},
    RunState.ENV_PREP: {
        ActionType.INSTALL_DEP,
        ActionType.RUN_COMMAND,
        ActionType.COMPLETE_ENV_PREP,
        ActionType.REQUEST_CONFIRMATION,
    },
    RunState.WRITE_PYTHON: {ActionType.WRITE_PYTHON, ActionType.REQUEST_CONFIRMATION},
    RunState.WRITE_SLURM: {ActionType.WRITE_SLURM, ActionType.REQUEST_CONFIRMATION},
    RunState.SUBMITTING: {ActionType.SUBMIT_JOB, ActionType.WRITE_SLURM, ActionType.REQUEST_CONFIRMATION},
    RunState.MONITORING: set(),
    RunState.VERIFYING: {ActionType.VERIFY_RESULT, ActionType.FINISH, ActionType.REQUEST_CONFIRMATION},
    RunState.AWAITING_CONFIRMATION: set(),
    RunState.FINISHED: {ActionType.FINISH},
}


def validate_proposal(snapshot: SessionSnapshot, proposal: ActionProposal) -> list[str]:
    issues: list[str] = []
    allowed = ALLOWED_ACTIONS.get(snapshot.current_state, set())
    if proposal.action_type not in allowed:
        issues.append(
            f"Action {proposal.action_type.value} is not allowed in state {snapshot.current_state.value}."
        )

    if proposal.action_type in {ActionType.PROBE_ENV, ActionType.INSTALL_DEP, ActionType.RUN_COMMAND}:
        if not (proposal.command or "").strip():
            issues.append(f"Action {proposal.action_type.value} requires a non-empty command.")

    if proposal.action_type == ActionType.SUBMIT_JOB and not snapshot.last_slurm_path:
        issues.append("SUBMIT_JOB requires an existing Slurm script path.")

    if proposal.action_type == ActionType.WRITE_PYTHON:
        issues.extend(_validate_write_target(snapshot.current_state, snapshot.last_python_path, proposal.file_path))

    if proposal.action_type == ActionType.WRITE_SLURM:
        issues.extend(_validate_write_target(snapshot.current_state, snapshot.last_slurm_path, proposal.file_path))
        issues.extend(_validate_required_slurm_directives(snapshot, proposal))
        issues.extend(_validate_required_partition_directive(snapshot, proposal))

    return issues


def _validate_write_target(
    current_state: RunState,
    previous_path: str | None,
    proposed_path: str | None,
) -> list[str]:
    if current_state not in {RunState.WRITE_PYTHON, RunState.WRITE_SLURM}:
        return []
    if not previous_path or not proposed_path:
        return []

    normalized_previous = _normalize_path(previous_path)
    normalized_proposed = _normalize_path(proposed_path)
    previous_name = posixpath.basename(normalized_previous)
    proposed_name = posixpath.basename(normalized_proposed)

    if normalized_previous == normalized_proposed or previous_name == proposed_name:
        return []

    file_kind = "Python" if current_state == RunState.WRITE_PYTHON else "Slurm"
    return [
        f"{file_kind} rewrite must stay on the existing file. "
        f"Expected {previous_name}, got {proposed_name}."
    ]


def _normalize_path(path: str) -> str:
    return posixpath.normpath(path.strip().strip("'\"").replace("\\", "/"))


def _validate_required_slurm_directives(
    snapshot: SessionSnapshot,
    proposal: ActionProposal,
) -> list[str]:
    required_gres = (snapshot.observations.get("required_slurm_gres") or "").strip()
    if not required_gres:
        return []
    content = proposal.content or ""
    compact = content.replace(" ", "")
    expected = f"#SBATCH--gres={required_gres}".replace(" ", "")
    alternate = f"#SBATCH--gres:{required_gres}".replace(" ", "")
    if expected in compact or alternate in compact:
        return []
    return [
        "Slurm rewrite must preserve required GRES directive "
        f"'#SBATCH --gres={required_gres}' after scheduler/QOS diagnostics."
    ]


def _validate_required_partition_directive(
    snapshot: SessionSnapshot,
    proposal: ActionProposal,
) -> list[str]:
    required_partition = (snapshot.observations.get("required_slurm_partition") or "").strip()
    if not required_partition:
        return []
    content = proposal.content or ""
    compact = content.replace(" ", "")
    expected = f"#SBATCH--partition={required_partition}".replace(" ", "")
    alternate = f"#SBATCH-p{required_partition}".replace(" ", "")
    if expected in compact or alternate in compact:
        return []
    return [
        "Slurm rewrite must include required partition directive "
        f"'#SBATCH --partition={required_partition}' after scheduler diagnostics."
    ]
