from __future__ import annotations

import json
from pathlib import Path

from .models import RunState, SessionSnapshot, WorkspacePolicy


class JsonSessionStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> SessionSnapshot:
        if not self.path.exists():
            return SessionSnapshot()
        with self.path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return SessionSnapshot(
            user_goal=payload.get("user_goal", ""),
            current_state=RunState(payload.get("current_state", RunState.ENV_CHECK.value)),
            remote_cwd=payload.get("remote_cwd", "/remote/workspace"),
            workspace_policy=WorkspacePolicy(
                payload.get("workspace_policy", WorkspacePolicy.REUSE.value)
            ),
            job_id=payload.get("job_id"),
            last_python_path=payload.get("last_python_path"),
            last_slurm_path=payload.get("last_slurm_path"),
            completed_markers=list(payload.get("completed_markers", [])),
            notes=list(payload.get("notes", [])),
            last_job_summary=payload.get("last_job_summary"),
            pending_confirmation_message=payload.get("pending_confirmation_message"),
            pending_confirmation_command=payload.get("pending_confirmation_command"),
            pending_resume_state=(
                RunState(payload["pending_resume_state"])
                if payload.get("pending_resume_state")
                else None
            ),
            invalid_action_count=int(payload.get("invalid_action_count", 0)),
            observations=dict(payload.get("observations", {})),
            last_error=payload.get("last_error"),
            recovery_reason=payload.get("recovery_reason"),
            last_archive_dir=payload.get("last_archive_dir"),
            monitor_pid=payload.get("monitor_pid"),
            monitor_command=payload.get("monitor_command"),
        )

    def save(self, snapshot: SessionSnapshot) -> None:
        payload = {
            "user_goal": snapshot.user_goal,
            "current_state": snapshot.current_state.value,
            "remote_cwd": snapshot.remote_cwd,
            "workspace_policy": snapshot.workspace_policy.value,
            "job_id": snapshot.job_id,
            "last_python_path": snapshot.last_python_path,
            "last_slurm_path": snapshot.last_slurm_path,
            "completed_markers": snapshot.completed_markers,
            "notes": snapshot.notes,
            "last_job_summary": snapshot.last_job_summary,
            "pending_confirmation_message": snapshot.pending_confirmation_message,
            "pending_confirmation_command": snapshot.pending_confirmation_command,
            "pending_resume_state": (
                snapshot.pending_resume_state.value
                if snapshot.pending_resume_state
                else None
            ),
            "invalid_action_count": snapshot.invalid_action_count,
            "observations": snapshot.observations,
            "last_error": snapshot.last_error,
            "recovery_reason": snapshot.recovery_reason,
            "last_archive_dir": snapshot.last_archive_dir,
            "monitor_pid": snapshot.monitor_pid,
            "monitor_command": snapshot.monitor_command,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def reset(self) -> None:
        self.save(SessionSnapshot())

