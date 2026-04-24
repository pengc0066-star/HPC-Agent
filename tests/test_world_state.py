import unittest

from app.models import RunState, SessionSnapshot
from app.world_state import WorldState


class WorldStateTests(unittest.TestCase):
    def test_world_state_collects_snapshot_facts(self) -> None:
        snapshot = SessionSnapshot(
            user_goal="sum",
            current_state=RunState.WRITE_SLURM,
            remote_cwd="/remote/workspace/job",
            last_python_path="/remote/workspace/job/sum.py",
            last_slurm_path="/remote/workspace/job/sum.slurm",
            job_id="123",
            observations={"partition": "cluster_partition"},
        )
        world = WorldState.from_snapshot(
            snapshot,
            files_listing="sum.py\nsum.slurm",
            partitions="cluster_partition up 1:00 2 idle dcu:1",
            mpi_modules="mpi/hpcx/2.11.0/gcc-7.3.1",
        )

        self.assertEqual(world.goal, "sum")
        self.assertEqual(world.phase, RunState.WRITE_SLURM)
        self.assertEqual(world.facts["last_python_path"], "/remote/workspace/job/sum.py")
        self.assertEqual(world.facts["partition"], "cluster_partition")
        self.assertIn("sum.py", world.files_listing)


if __name__ == "__main__":
    unittest.main()


