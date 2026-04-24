import unittest

from app.failure_classifier import classify_failure, classify_submission_failure
from app.models import RunState


class FailureClassifierTests(unittest.TestCase):
    def test_partition_failure_rewinds_to_slurm(self) -> None:
        decision = classify_failure(
            "",
            "sbatch: error: Batch job submission failed: Invalid qos specification",
            "sbatch invalid partition",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)

    def test_dcu_gres_required_is_specific_recovery_reason(self) -> None:
        decision = classify_submission_failure(
            "",
            (
                "sbatch: error: min tres(gres/dcu) request 0 exceeds per-job max tres limit 1 "
                "for qos partition_cluster_partition_2296\nsbatch: error: QOSMinGRES"
            ),
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)
        self.assertEqual(decision.reason, "dcu_gres_required")

    def test_missing_partition_is_specific_recovery_reason(self) -> None:
        decision = classify_submission_failure(
            "",
            "sbatch: error: Batch job submission failed: No partition specified or system default partition",
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)
        self.assertEqual(decision.reason, "missing_partition")

    def test_mpi_runtime_failure_rewinds_to_slurm(self) -> None:
        decision = classify_failure(
            "",
            "RuntimeError: cannot load MPI library\nlibmpi.so: cannot open shared object file",
            "module conflict",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)

    def test_missing_module_rewinds_to_env_prep(self) -> None:
        decision = classify_failure(
            "",
            "ModuleNotFoundError: No module named 'numpy'",
            "",
        )
        self.assertEqual(decision.next_state, RunState.ENV_PREP)
        self.assertEqual(decision.missing_modules, ["numpy"])

    def test_missing_module_wins_over_unrelated_modulefile_error(self) -> None:
        decision = classify_failure(
            "",
            (
                "ModuleCmd_Load.c(213):ERROR:105: Unable to locate a modulefile for 'apps/python/3.9.6'\n"
                "ModuleNotFoundError: No module named 'definitely_missing_pkg'"
            ),
            "",
        )
        self.assertEqual(decision.next_state, RunState.ENV_PREP)
        self.assertEqual(decision.reason, "python_dependency")
        self.assertEqual(decision.missing_modules, ["definitely_missing_pkg"])

    def test_python_runtime_rewinds_to_python(self) -> None:
        decision = classify_failure(
            "",
            "Traceback (most recent call last):\nSyntaxError: invalid syntax",
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_PYTHON)

    def test_python_valueerror_boom_is_not_oom(self) -> None:
        decision = classify_failure(
            "",
            'Traceback (most recent call last):\nValueError: boom from real test',
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_PYTHON)
        self.assertEqual(decision.reason, "python_runtime")

    def test_python_runtime_wins_over_unrelated_modulefile_error(self) -> None:
        decision = classify_failure(
            "",
            (
                "ModuleCmd_Load.c(213):ERROR:105: Unable to locate a modulefile for 'hpcx/2.4.1'\n"
                'Traceback (most recent call last):\nValueError: boom from real test'
            ),
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_PYTHON)
        self.assertEqual(decision.reason, "python_runtime")

    def test_oom_failure_rewinds_to_slurm(self) -> None:
        decision = classify_failure(
            "",
            "slurmstepd: error: Detected 1 oom-kill event(s) in step 123.batch cgroup",
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)
        self.assertEqual(decision.reason, "out_of_memory")

    def test_timeout_failure_rewinds_to_slurm(self) -> None:
        decision = classify_failure(
            "",
            "JOB 123 CANCELLED DUE TO TIME LIMIT",
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)
        self.assertEqual(decision.reason, "timeout")

    def test_preempted_failure_retries_submission(self) -> None:
        decision = classify_failure(
            "",
            "JobState=PREEMPTED",
            "",
        )
        self.assertEqual(decision.next_state, RunState.SUBMITTING)
        self.assertEqual(decision.reason, "transient_scheduler_failure")

    def test_cancelled_by_user_stops_recovery(self) -> None:
        decision = classify_failure(
            "",
            "JobState=CANCELLED by user",
            "",
        )
        self.assertEqual(decision.next_state, RunState.FINISHED)
        self.assertEqual(decision.reason, "cancelled_by_user")

    def test_generic_submission_failure_rewinds_to_slurm(self) -> None:
        decision = classify_submission_failure(
            "",
            "sbatch: error: Unable to open file sum_parallel.slurm",
            "",
        )
        self.assertEqual(decision.next_state, RunState.WRITE_SLURM)


if __name__ == "__main__":
    unittest.main()


