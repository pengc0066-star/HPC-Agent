import unittest

from app.models import RecoveryDecision, RunState, SessionSnapshot
from app.state_machine import StateMachine


class StateMachineTests(unittest.TestCase):
    def test_python_write_advances_to_slurm(self) -> None:
        snapshot = SessionSnapshot()
        machine = StateMachine(snapshot)
        machine.mark_python_written("/remote/workspace/script.py")
        self.assertEqual(snapshot.current_state, RunState.WRITE_SLURM)
        self.assertEqual(snapshot.last_python_path, "/remote/workspace/script.py")

    def test_slurm_recovery_drops_later_markers(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.MONITORING,
            completed_markers=["env_checked", "env_prepared", "python_written", "slurm_written", "job_submitted"],
        )
        machine = StateMachine(snapshot)
        machine.recover(
            RecoveryDecision(
                next_state=RunState.WRITE_SLURM,
                reason="mpi_runtime",
                summary="repair slurm",
            )
        )
        self.assertEqual(snapshot.current_state, RunState.WRITE_SLURM)
        self.assertNotIn("slurm_written", snapshot.completed_markers)
        self.assertIn("python_written", snapshot.completed_markers)

    def test_confirmation_moves_to_awaiting_confirmation(self) -> None:
        snapshot = SessionSnapshot(current_state=RunState.WRITE_SLURM)
        machine = StateMachine(snapshot)
        machine.require_confirmation("confirm cleanup", "rm -rf test", RunState.WRITE_SLURM)
        self.assertEqual(snapshot.current_state, RunState.AWAITING_CONFIRMATION)
        self.assertEqual(snapshot.pending_confirmation_command, "rm -rf test")

    def test_reset_for_goal_clears_archive_and_monitor_state(self) -> None:
        snapshot = SessionSnapshot(
            current_state=RunState.FINISHED,
            last_archive_dir="D:/Agent/hpc-agent/runs/success/x",
            monitor_pid=1234,
            monitor_command="python main.py --monitor-job 123",
            last_error="boom",
            recovery_reason="partition_or_qos",
            observations={"missing_modules": "mpi4py"},
        )
        machine = StateMachine(snapshot)
        machine.reset_for_goal("new goal")
        self.assertIsNone(snapshot.last_archive_dir)
        self.assertIsNone(snapshot.monitor_pid)
        self.assertIsNone(snapshot.monitor_command)
        self.assertIsNone(snapshot.last_error)
        self.assertIsNone(snapshot.recovery_reason)
        self.assertEqual(snapshot.observations, {})


if __name__ == "__main__":
    unittest.main()

