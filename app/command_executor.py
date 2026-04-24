from __future__ import annotations

import posixpath
import re

from .hpc_client import HPCClient
from .models import ActionProposal, ActionType, ExecutionResult, SessionSnapshot


def _is_destructive(command: str) -> bool:
    lowered = re.sub(r"\s+", " ", command.lower())
    indicators = [
        "rm -",
        " rm ",
        "remove-item",
        "rmdir ",
        "-delete",
        "del ",
    ]
    return any(indicator in lowered for indicator in indicators)


def _resolve_remote_path(base_dir: str, path_hint: str | None) -> str | None:
    if not path_hint:
        return None
    cleaned = path_hint.strip().strip("'\"").replace("\\", "/")
    if not cleaned:
        return None
    if cleaned.startswith("/"):
        return posixpath.normpath(cleaned)
    return posixpath.normpath(posixpath.join(base_dir, cleaned))


class ActionExecutor:
    def execute(
        self,
        client: HPCClient,
        snapshot: SessionSnapshot,
        proposal: ActionProposal,
    ) -> ExecutionResult:
        if proposal.action_type in {ActionType.WRITE_PYTHON, ActionType.WRITE_SLURM}:
            remote_path = _resolve_remote_path(snapshot.remote_cwd, proposal.file_path)
            if not remote_path or proposal.content is None:
                return ExecutionResult(False, stderr="Missing file_path or content for write action.", exit_code=1)
            client.write_text(remote_path, proposal.content)
            return ExecutionResult(True, written_path=remote_path)

        if proposal.action_type in {ActionType.PROBE_ENV, ActionType.INSTALL_DEP, ActionType.RUN_COMMAND, ActionType.VERIFY_RESULT}:
            command = proposal.command or ""
            if not command.strip():
                return ExecutionResult(False, stderr="Missing command for command-style action.", exit_code=1)
            if _is_destructive(command):
                return ExecutionResult(
                    success=False,
                    requires_confirmation=True,
                    confirmation_message="Destructive cleanup requested. Explicit user confirmation is required.",
                )
            result = client.execute(f"cd {snapshot.remote_cwd} && {command}")
            return ExecutionResult(result.exit_code == 0, result.stdout, result.stderr, result.exit_code)

        if proposal.action_type == ActionType.SUBMIT_JOB:
            command = proposal.command or (
                f"cd {snapshot.remote_cwd} && sbatch {posixpath.basename(snapshot.last_slurm_path or '')}"
            )
            result = client.execute(command)
            job_match = re.search(r"Submitted batch job (\d+)", result.stdout)
            return ExecutionResult(
                success=result.exit_code == 0 and job_match is not None,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                job_id=job_match.group(1) if job_match else None,
            )

        if proposal.action_type == ActionType.REQUEST_CONFIRMATION:
            return ExecutionResult(
                success=False,
                requires_confirmation=True,
                confirmation_message=proposal.rationale,
            )

        if proposal.action_type == ActionType.COMPLETE_ENV_PREP:
            return ExecutionResult(True, stdout="ENV_PREP_COMPLETE")

        if proposal.action_type == ActionType.FINISH:
            return ExecutionResult(True, stdout="FINISH")

        return ExecutionResult(False, stderr=f"Unsupported action type: {proposal.action_type.value}", exit_code=1)
