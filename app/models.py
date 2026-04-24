from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class RunState(str, Enum):
    ENV_CHECK = "ENV_CHECK"
    ENV_PREP = "ENV_PREP"
    WRITE_PYTHON = "WRITE_PYTHON"
    WRITE_SLURM = "WRITE_SLURM"
    SUBMITTING = "SUBMITTING"
    MONITORING = "MONITORING"
    VERIFYING = "VERIFYING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    FINISHED = "FINISHED"


class ActionType(str, Enum):
    PROBE_ENV = "PROBE_ENV"
    INSTALL_DEP = "INSTALL_DEP"
    COMPLETE_ENV_PREP = "COMPLETE_ENV_PREP"
    WRITE_PYTHON = "WRITE_PYTHON"
    WRITE_SLURM = "WRITE_SLURM"
    RUN_COMMAND = "RUN_COMMAND"
    SUBMIT_JOB = "SUBMIT_JOB"
    VERIFY_RESULT = "VERIFY_RESULT"
    REQUEST_CONFIRMATION = "REQUEST_CONFIRMATION"
    FINISH = "FINISH"


class WorkspacePolicy(str, Enum):
    REUSE = "REUSE"
    CREATE = "CREATE"
    REQUIRE_CONFIRMATION = "REQUIRE_CONFIRMATION"


@dataclass
class APIConfig:
    provider: str
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.1
    max_tokens: int = 1500
    max_retries: int = 3


@dataclass
class HPCConfig:
    host: str
    username: str
    port: int = 22
    key_path: Optional[str] = None
    connect_timeout: int = 15
    command_timeout: int = 60


@dataclass
class Settings:
    log_level: str = "INFO"
    confirm_before_exec: bool = True
    max_iterations: int = 30
    log_tail_lines: int = 100
    polling_interval: int = 20
    async_submit: bool = False


@dataclass
class AppConfig:
    api: APIConfig
    hpc: HPCConfig
    settings: Settings = field(default_factory=Settings)


@dataclass
class ActionProposal:
    action_type: ActionType
    rationale: str
    file_path: Optional[str] = None
    content: Optional[str] = None
    command: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ActionProposal":
        raw_action = payload.get("action_type", ActionType.PROBE_ENV.value)
        try:
            action_type = ActionType(raw_action)
        except ValueError:
            action_type = ActionType.PROBE_ENV
        return cls(
            action_type=action_type,
            rationale=str(payload.get("rationale", "")).strip() or "No rationale provided.",
            file_path=payload.get("file_path"),
            content=payload.get("content"),
            command=payload.get("command"),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class ExecutionResult:
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    written_path: Optional[str] = None
    job_id: Optional[str] = None
    requires_confirmation: bool = False
    confirmation_message: Optional[str] = None


@dataclass
class RecoveryDecision:
    next_state: RunState
    reason: str
    summary: str
    missing_modules: list[str] = field(default_factory=list)


@dataclass
class JobPaths:
    stdout: Optional[str] = None
    stderr: Optional[str] = None
    workdir: Optional[str] = None


@dataclass
class JobResult:
    success: bool
    job_id: str
    job_state: str
    exit_code: str
    reason: str
    stdout: str
    stderr: str
    diagnostics: str
    paths: JobPaths = field(default_factory=JobPaths)
    summary: str = ""
    recovery: Optional[RecoveryDecision] = None
    archived_dir: Optional[str] = None


@dataclass
class SessionSnapshot:
    user_goal: str = ""
    current_state: RunState = RunState.ENV_CHECK
    remote_cwd: str = "/remote/workspace"
    workspace_policy: WorkspacePolicy = WorkspacePolicy.REUSE
    job_id: Optional[str] = None
    last_python_path: Optional[str] = None
    last_slurm_path: Optional[str] = None
    completed_markers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    last_job_summary: Optional[str] = None
    pending_confirmation_message: Optional[str] = None
    pending_confirmation_command: Optional[str] = None
    pending_resume_state: Optional[RunState] = None
    invalid_action_count: int = 0
    observations: dict[str, str] = field(default_factory=dict)
    last_error: Optional[str] = None
    recovery_reason: Optional[str] = None
    last_archive_dir: Optional[str] = None
    monitor_pid: Optional[int] = None
    monitor_command: Optional[str] = None

