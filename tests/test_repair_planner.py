import unittest

from app.models import RecoveryDecision, RunState, SessionSnapshot
from app.repair_planner import RepairPlanner


class RepairPlannerTests(unittest.TestCase):
    def test_dcu_gres_recovery_sets_required_slurm_gres_hint(self) -> None:
        snapshot = SessionSnapshot()
        decision = RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="dcu_gres_required",
            summary="must request dcu gres",
        )
        RepairPlanner().apply_recovery(snapshot, decision)
        self.assertEqual(snapshot.observations["required_slurm_gres"], "dcu:1")
        self.assertIn("DCU", snapshot.observations["required_slurm_reason"])

    def test_missing_partition_recovery_sets_partition_hint_from_env_probe(self) -> None:
        snapshot = SessionSnapshot(
            observations={
                "env_probe": (
                    "/remote/workspace\n"
                    "cluster_partition up 3-00:00:00 3 idle dcu:Hygon:4(S:0-3)\n"
                    "cluster_partition up 3-00:00:00 16 alloc dcu:Hygon:4(S:0-3)\n"
                )
            }
        )
        decision = RecoveryDecision(
            next_state=RunState.WRITE_SLURM,
            reason="missing_partition",
            summary="must specify partition",
        )
        RepairPlanner().apply_recovery(snapshot, decision)
        self.assertEqual(snapshot.observations["required_slurm_partition"], "cluster_partition")

    def test_clear_recovery_removes_required_slurm_gres_hint(self) -> None:
        snapshot = SessionSnapshot(
            observations={
                "required_slurm_gres": "dcu:1",
                "required_slurm_reason": "qos",
                "required_slurm_partition": "cluster_partition",
                "required_slurm_partition_reason": "missing default",
            }
        )
        RepairPlanner().clear_recovery(snapshot)
        self.assertNotIn("required_slurm_gres", snapshot.observations)
        self.assertNotIn("required_slurm_reason", snapshot.observations)
        self.assertNotIn("required_slurm_partition", snapshot.observations)
        self.assertNotIn("required_slurm_partition_reason", snapshot.observations)


if __name__ == "__main__":
    unittest.main()


