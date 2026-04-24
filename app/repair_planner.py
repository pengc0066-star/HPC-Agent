from __future__ import annotations

import re

from .models import RecoveryDecision, SessionSnapshot


def _extract_single_partition(env_probe: str) -> str | None:
    partitions: list[str] = []
    for line in (env_probe or "").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        name = parts[0].rstrip("*")
        if not re.match(r"^[A-Za-z0-9_.-]+$", name):
            continue
        if parts[1].lower() != "up":
            continue
        if name not in partitions:
            partitions.append(name)
    return partitions[0] if len(partitions) == 1 else None


class RepairPlanner:
    def apply_recovery(self, snapshot: SessionSnapshot, decision: RecoveryDecision) -> None:
        snapshot.last_error = decision.summary
        snapshot.recovery_reason = decision.reason
        if decision.missing_modules:
            snapshot.observations["missing_modules"] = ", ".join(decision.missing_modules)
        if decision.reason == "missing_partition":
            partition = _extract_single_partition(snapshot.observations.get("env_probe", ""))
            if partition:
                snapshot.observations["required_slurm_partition"] = partition
                snapshot.observations["required_slurm_partition_reason"] = (
                    "The scheduler rejected submissions without an explicit partition."
                )
        if decision.reason == "dcu_gres_required":
            snapshot.observations["required_slurm_gres"] = "dcu:1"
            snapshot.observations["required_slurm_reason"] = (
                "The current partition/QOS rejected jobs without an explicit DCU GRES request."
            )

    def clear_recovery(self, snapshot: SessionSnapshot) -> None:
        snapshot.last_error = None
        snapshot.recovery_reason = None
        snapshot.observations.pop("missing_modules", None)
        snapshot.observations.pop("required_slurm_partition", None)
        snapshot.observations.pop("required_slurm_partition_reason", None)
        snapshot.observations.pop("required_slurm_gres", None)
        snapshot.observations.pop("required_slurm_reason", None)
