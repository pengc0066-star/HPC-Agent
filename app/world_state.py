from __future__ import annotations

from dataclasses import dataclass, field

from .models import JobResult, RunState, SessionSnapshot


@dataclass
class WorldState:
    goal: str
    phase: RunState
    remote_cwd: str
    files_listing: str = ""
    partitions: str = ""
    mpi_modules: str = ""
    last_error: str = ""
    diagnostics: str = ""
    facts: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_snapshot(
        cls,
        snapshot: SessionSnapshot,
        files_listing: str = "",
        partitions: str = "",
        mpi_modules: str = "",
    ) -> "WorldState":
        return cls(
            goal=snapshot.user_goal,
            phase=snapshot.current_state,
            remote_cwd=snapshot.remote_cwd,
            files_listing=files_listing,
            partitions=partitions,
            mpi_modules=mpi_modules,
            last_error=snapshot.last_error or "",
            diagnostics=snapshot.last_job_summary or "",
            facts={
                "last_python_path": snapshot.last_python_path or "",
                "last_slurm_path": snapshot.last_slurm_path or "",
                "job_id": snapshot.job_id or "",
                "completed_markers": ", ".join(snapshot.completed_markers),
                "recovery_reason": snapshot.recovery_reason or "",
                **snapshot.observations,
            },
        )

    def absorb_job_result(self, job_result: JobResult) -> None:
        self.diagnostics = job_result.summary
        self.last_error = "" if job_result.success else job_result.summary
        self.facts["job_id"] = job_result.job_id
        self.facts["job_state"] = job_result.job_state
        self.facts["exit_code"] = job_result.exit_code
