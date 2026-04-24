from __future__ import annotations

import re

from .models import RecoveryDecision, RunState

MISSING_MODULE_RE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")

PARTITION_PATTERNS = [
    "invalid partition",
    "requested partition",
    "partition",
    "qos",
]

MISSING_PARTITION_PATTERNS = [
    "no partition specified",
    "system default partition",
]

DCU_GRES_PATTERNS = [
    "qosmingres",
    "gres/dcu",
    "min tres(gres/dcu)",
]

MPI_RUNTIME_PATTERNS = [
    "conflicts with the currently loaded module",
    "tcl command execution failed: conflict",
    "cannot load mpi library",
    "libmpi.so",
    "mpirun",
    "mpiexec",
    "mpi_init",
]

MPI_MODULEFILE_HINTS = [
    "mpi",
    "openmpi",
    "mpich",
    "hpcx",
    "libmpi",
]

PYTHON_RUNTIME_PATTERNS = [
    "traceback",
    "syntaxerror",
    "nameerror",
    "typeerror",
    "attributeerror",
    "assertionerror",
    "valueerror",
]

OOM_PATTERNS = [
    "out of memory",
    "memoryerror",
    "oom-kill",
    "oom kill",
    "state=out_of_memory",
]

TIMEOUT_PATTERNS = [
    "time limit",
    "timelimit",
    "state=timeout",
    "due to time limit",
]

TRANSIENT_SCHEDULER_PATTERNS = [
    "preempted",
    "node_fail",
    "node fail",
    "requeued",
]

USER_CANCEL_PATTERNS = [
    "cancelled by user",
    "canceled by user",
    "signal 15",
]


def extract_missing_modules(text: str) -> list[str]:
    return sorted(set(MISSING_MODULE_RE.findall(text or "")))


def _has_mpi_runtime_signal(lowered: str) -> bool:
    if any(pattern in lowered for pattern in MPI_RUNTIME_PATTERNS):
        return True
    if "unable to locate a modulefile" not in lowered:
        return False
    return any(hint in lowered for hint in MPI_MODULEFILE_HINTS)


def _has_oom_signal(lowered: str) -> bool:
    if any(pattern in lowered for pattern in OOM_PATTERNS):
        return True
    return re.search(r"\boom\b", lowered) is not None


def _has_python_runtime_signal(lowered: str) -> bool:
    return any(pattern in lowered for pattern in PYTHON_RUNTIME_PATTERNS)


def classify_failure(stdout: str, stderr: str, diagnostics: str) -> RecoveryDecision:
    combined = "\n".join(part for part in (stdout, stderr, diagnostics) if part)
    lowered = combined.lower()

    if any(pattern in lowered for pattern in DCU_GRES_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="dcu_gres_required",
            summary=(
                "Submission failed because the QOS requires an explicit DCU GRES request. "
                "Rewrite the Slurm script with #SBATCH --gres=dcu:1 and keep the verified DCU partition."
            ),
        )

    if any(pattern in lowered for pattern in MISSING_PARTITION_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="missing_partition",
            summary=(
                "Submission failed because no partition was specified and the cluster has no default. "
                "Rewrite the Slurm script with an explicit #SBATCH --partition directive from verified scheduler data."
            ),
        )

    if any(pattern in lowered for pattern in PARTITION_PATTERNS) and "sbatch" in lowered:
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="partition_or_qos",
            summary="Submission failed due to partition/QOS issues. Rewrite the Slurm script before retrying.",
        )

    missing_modules = extract_missing_modules(combined)
    if missing_modules:
        return RecoveryDecision(
            next_state=RunState.ENV_PREP,
            reason="python_dependency",
            summary=(
                "Runtime failed due to missing Python dependencies. "
                f"Install or repair: {', '.join(missing_modules)}."
            ),
            missing_modules=missing_modules,
        )

    if _has_python_runtime_signal(lowered) and not any(
        pattern in lowered
        for pattern in (
            "cannot load mpi library",
            "libmpi.so",
            "mpirun",
            "mpiexec",
            "mpi_init",
        )
    ):
        if not _has_oom_signal(lowered):
            return RecoveryDecision(
                next_state=RunState.WRITE_PYTHON,
                reason="python_runtime",
                summary="Runtime failed inside the Python program. Rewrite or repair the Python script.",
            )

    if _has_mpi_runtime_signal(lowered):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="mpi_runtime",
            summary=(
                "Runtime failed due to MPI module or libmpi setup. "
                "Do not rewrite Python first; fix the Slurm/module environment."
            ),
        )

    if _has_oom_signal(lowered):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="out_of_memory",
            summary=(
                "Runtime failed due to memory pressure or OOM. "
                "Increase Slurm memory or reduce per-node parallelism before retrying."
            ),
        )

    if any(pattern in lowered for pattern in TIMEOUT_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="timeout",
            summary=(
                "Runtime failed due to a scheduler time limit. "
                "Increase wall-clock time or split the workload before retrying."
            ),
        )

    if any(pattern in lowered for pattern in TRANSIENT_SCHEDULER_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.SUBMITTING,
            reason="transient_scheduler_failure",
            summary=(
                "Job was interrupted by a transient scheduler or node issue. "
                "Resubmit the current Slurm script before rewriting code."
            ),
        )

    if any(pattern in lowered for pattern in USER_CANCEL_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.FINISHED,
            reason="cancelled_by_user",
            summary="Job was cancelled by the user or operator. Automatic recovery was skipped.",
        )

    if _has_python_runtime_signal(lowered):
        return RecoveryDecision(
            next_state=RunState.WRITE_PYTHON,
            reason="python_runtime",
            summary="Runtime failed inside the Python program. Rewrite or repair the Python script.",
        )

    return RecoveryDecision(
        next_state=RunState.WRITE_PYTHON,
        reason="unknown_runtime_failure",
        summary="Runtime failed for an unknown reason. Defaulting recovery to Python script repair.",
    )


def classify_submission_failure(stdout: str, stderr: str, diagnostics: str = "") -> RecoveryDecision:
    combined = "\n".join(part for part in (stdout, stderr, diagnostics) if part)
    lowered = combined.lower()

    if any(pattern in lowered for pattern in DCU_GRES_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="dcu_gres_required",
            summary=(
                "Submission failed because the QOS requires an explicit DCU GRES request. "
                "Rewrite the Slurm script with #SBATCH --gres=dcu:1 and keep the verified DCU partition."
            ),
        )

    if any(pattern in lowered for pattern in MISSING_PARTITION_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="missing_partition",
            summary=(
                "Submission failed because no partition was specified and the cluster has no default. "
                "Rewrite the Slurm script with an explicit #SBATCH --partition directive from verified scheduler data."
            ),
        )

    if any(pattern in lowered for pattern in PARTITION_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="partition_or_qos",
            summary="Submission failed due to partition/QOS issues. Rewrite the Slurm script before retrying.",
        )

    if _has_mpi_runtime_signal(lowered):
        return RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="mpi_runtime",
            summary="Submission failed due to MPI/module setup. Repair the Slurm environment before retrying.",
        )

    if any(pattern in lowered for pattern in TRANSIENT_SCHEDULER_PATTERNS):
        return RecoveryDecision(
            next_state=RunState.SUBMITTING,
            reason="transient_scheduler_failure",
            summary="Submission was interrupted by a transient scheduler issue. Retry the current Slurm script.",
        )

    return RecoveryDecision(
        next_state=RunState.WRITE_SLURM,
        reason="submission_failure",
        summary="Submission failed before the job started. Repair the Slurm script or submit command before retrying.",
    )
