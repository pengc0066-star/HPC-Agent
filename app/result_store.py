from __future__ import annotations

import json
import posixpath
import re
from datetime import datetime
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .hpc_client import HPCClient
from .models import JobResult, RunState, SessionSnapshot


def _slugify(text: str, fallback: str = "job") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_")
    return cleaned[:80] or fallback


class ResultStore:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)

    def archive_job_result(
        self,
        snapshot: SessionSnapshot,
        job_result: JobResult,
        client: HPCClient,
    ) -> str:
        status_dir = "success" if job_result.success else "failure"
        goal_slug = _slugify(snapshot.user_goal, "goal")
        archive_dir = self.base_dir / status_dir / f"{goal_slug}__job_{job_result.job_id}"
        archive_dir.mkdir(parents=True, exist_ok=True)

        self._write_text(archive_dir / "summary.txt", job_result.summary)
        self._write_text(archive_dir / "stdout.txt", job_result.stdout)
        self._write_text(archive_dir / "stderr.txt", job_result.stderr)
        self._write_text(archive_dir / "diagnostics.txt", job_result.diagnostics)

        metadata = self._build_metadata(snapshot, job_result)
        self._write_json(archive_dir / "metadata.json", metadata)

        if snapshot.last_python_path:
            self._download_remote_file(
                client,
                snapshot.last_python_path,
                archive_dir / self._artifact_name("python", snapshot.last_python_path, "script.py"),
            )
        if snapshot.last_slurm_path:
            self._download_remote_file(
                client,
                snapshot.last_slurm_path,
                archive_dir / self._artifact_name("slurm", snapshot.last_slurm_path, "job.slurm"),
            )
        if job_result.paths.stdout:
            self._download_remote_file(
                client,
                job_result.paths.stdout,
                archive_dir / self._artifact_name("stdout", job_result.paths.stdout, "stdout.log"),
            )
        if job_result.paths.stderr:
            self._download_remote_file(
                client,
                job_result.paths.stderr,
                archive_dir / self._artifact_name("stderr", job_result.paths.stderr, "stderr.log"),
            )

        return str(archive_dir)

    def archive_runtime_failure(
        self,
        snapshot: SessionSnapshot,
        title: str,
        content: str,
    ) -> str:
        goal_slug = _slugify(snapshot.user_goal, "goal")
        suffix = datetime.now().strftime("%Y%m%dT%H%M%S")
        archive_dir = self.base_dir / "failure" / f"{goal_slug}__runtime__{suffix}"
        archive_dir.mkdir(parents=True, exist_ok=True)
        self._write_text(archive_dir / f"{_slugify(title, 'failure')}.txt", content)
        self._write_json(
            archive_dir / "metadata.json",
            {
                "goal": snapshot.user_goal,
                "current_state": snapshot.current_state.value,
                "last_error": snapshot.last_error,
                "recovery_reason": snapshot.recovery_reason,
                "last_python_path": snapshot.last_python_path,
                "last_slurm_path": snapshot.last_slurm_path,
                "job_id": snapshot.job_id,
            },
        )
        return str(archive_dir)

    def archive_checkpoint_backfill(
        self,
        snapshot: SessionSnapshot,
        reason: str | None = None,
    ) -> str | None:
        if snapshot.current_state == RunState.FINISHED and snapshot.job_id:
            goal_slug = _slugify(snapshot.user_goal, "goal")
            archive_dir = self.base_dir / "success" / f"{goal_slug}__job_{snapshot.job_id}"
            archive_dir.mkdir(parents=True, exist_ok=True)

            summary = snapshot.last_job_summary or (snapshot.notes[-1] if snapshot.notes else "")
            stdout_tail = self._extract_summary_tail(summary, "stdout tail:")
            stderr_tail = self._extract_summary_tail(summary, "stderr tail:")
            diagnostics_parts = []
            if reason:
                diagnostics_parts.append(f"[backfill]\n{reason}")
            if snapshot.notes:
                diagnostics_parts.append("[notes]\n" + "\n\n".join(snapshot.notes))

            self._write_text(archive_dir / "summary.txt", summary)
            self._write_text(archive_dir / "stdout.txt", stdout_tail)
            self._write_text(archive_dir / "stderr.txt", stderr_tail)
            self._write_text(archive_dir / "diagnostics.txt", "\n\n".join(diagnostics_parts).strip())
            self._write_json(
                archive_dir / "metadata.json",
                {
                    "goal": snapshot.user_goal,
                    "current_state": snapshot.current_state.value,
                    "archive_mode": "checkpoint_backfill",
                    "job_id": snapshot.job_id,
                    "last_python_path": snapshot.last_python_path,
                    "last_slurm_path": snapshot.last_slurm_path,
                    "last_job_summary": snapshot.last_job_summary,
                    "reason": reason,
                    "observations": snapshot.observations,
                },
            )
            return str(archive_dir)

        if snapshot.last_error:
            return self.archive_runtime_failure(snapshot, "checkpoint_backfill_failure", snapshot.last_error)

        return None

    def _artifact_name(self, prefix: str, remote_path: str, fallback: str) -> str:
        basename = posixpath.basename(remote_path.strip()) if remote_path else ""
        safe_name = basename or fallback
        return f"{prefix}__{safe_name}"

    def _extract_summary_tail(self, summary: str, marker: str) -> str:
        token = f"{marker}\n"
        if token not in (summary or ""):
            return ""
        return summary.split(token, 1)[1].strip()

    def _build_metadata(self, snapshot: SessionSnapshot, job_result: JobResult) -> dict[str, Any]:
        expected_agent_state = RunState.VERIFYING.value if job_result.success else job_result.recovery.next_state.value
        return {
            "goal": snapshot.user_goal,
            "current_state": snapshot.current_state.value,
            "state_at_archive_time": snapshot.current_state.value,
            "job_terminal_state": job_result.job_state,
            "expected_agent_state_after_job": expected_agent_state,
            "job": asdict(job_result),
            "session": {
                "job_id": snapshot.job_id,
                "last_python_path": snapshot.last_python_path,
                "last_slurm_path": snapshot.last_slurm_path,
                "recovery_reason": snapshot.recovery_reason,
                "observations": snapshot.observations,
            },
        }

    def _download_remote_file(self, client: HPCClient, remote_path: str, local_path: Path) -> None:
        result = client.download_file(remote_path, str(local_path))
        if not result.success:
            self._write_text(local_path.with_suffix(local_path.suffix + ".error.txt"), result.error)

    def _write_text(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content or "", encoding="utf-8")

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
