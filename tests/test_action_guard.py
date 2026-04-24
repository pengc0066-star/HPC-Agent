import unittest

from app.action_guard import validate_proposal
from app.models import ActionProposal, ActionType, RunState, SessionSnapshot


class ActionGuardTests(unittest.TestCase):
    def test_blocks_submit_while_writing_python(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.WRITE_PYTHON)
        proposal = ActionProposal(
            action_type=ActionType.SUBMIT_JOB,
            rationale="submit too early",
            command="sbatch job.slurm",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertTrue(any("not allowed" in issue for issue in issues))

    def test_python_rewrite_must_keep_same_file(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.WRITE_PYTHON,
            last_python_path="/remote/workspace/test_final_logic/factorial_sum_mpi.py",
        )
        proposal = ActionProposal(
            action_type=ActionType.WRITE_PYTHON,
            rationale="rewrite python",
            file_path="/remote/workspace/test_final_logic/factorial_sum_mpi_final.py",
            content="print('x')",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertTrue(any("must stay on the existing file" in issue for issue in issues))

    def test_slurm_rewrite_allows_same_file(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.WRITE_SLURM,
            last_slurm_path="/remote/workspace/test_final_logic/factorial_sum.slurm",
        )
        proposal = ActionProposal(
            action_type=ActionType.WRITE_SLURM,
            rationale="rewrite slurm",
            file_path="factorial_sum.slurm",
            content="#!/bin/bash",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertEqual(issues, [])

    def test_slurm_rewrite_requires_dcu_gres_after_qosmin_gres(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.WRITE_SLURM,
            last_slurm_path="/remote/workspace/factorial_sum_pi.slurm",
            observations={"required_slurm_gres": "dcu:1"},
        )
        proposal = ActionProposal(
            action_type=ActionType.WRITE_SLURM,
            rationale="rewrite slurm without required gres",
            file_path="/remote/workspace/factorial_sum_pi.slurm",
            content="#!/bin/bash\n#SBATCH --partition=cluster_partition\npython script.py\n",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertTrue(any("--gres=dcu:1" in issue for issue in issues))

    def test_slurm_rewrite_accepts_required_dcu_gres(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.WRITE_SLURM,
            last_slurm_path="/remote/workspace/factorial_sum_pi.slurm",
            observations={"required_slurm_gres": "dcu:1"},
        )
        proposal = ActionProposal(
            action_type=ActionType.WRITE_SLURM,
            rationale="rewrite slurm with required gres",
            file_path="/remote/workspace/factorial_sum_pi.slurm",
            content="#!/bin/bash\n#SBATCH --partition=cluster_partition\n#SBATCH --gres=dcu:1\npython script.py\n",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertEqual(issues, [])

    def test_slurm_rewrite_requires_partition_after_missing_partition(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.WRITE_SLURM,
            last_slurm_path="/remote/workspace/sum_cpu_job.slurm",
            observations={"required_slurm_partition": "cluster_partition"},
        )
        proposal = ActionProposal(
            action_type=ActionType.WRITE_SLURM,
            rationale="rewrite slurm without required partition",
            file_path="/remote/workspace/sum_cpu_job.slurm",
            content="#!/bin/bash\n#SBATCH --time=00:02:00\npython sum_cpu.py\n",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertTrue(any("--partition=cluster_partition" in issue for issue in issues))

    def test_slurm_rewrite_accepts_required_partition(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.WRITE_SLURM,
            last_slurm_path="/remote/workspace/sum_cpu_job.slurm",
            observations={"required_slurm_partition": "cluster_partition"},
        )
        proposal = ActionProposal(
            action_type=ActionType.WRITE_SLURM,
            rationale="rewrite slurm with required partition",
            file_path="/remote/workspace/sum_cpu_job.slurm",
            content="#!/bin/bash\n#SBATCH --partition=cluster_partition\npython sum_cpu.py\n",
        )
        issues = validate_proposal(snapshot, proposal)
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()


