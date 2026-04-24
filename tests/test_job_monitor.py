import unittest

from app.hpc_client import CommandResult
from app.job_monitor import JobMonitor


class FakeClient:
    def __init__(self) -> None:
        self.commands: dict[str, CommandResult] = {}
        self.existing_paths: set[str] = set()
        self.matches: dict[tuple[str, str], list[str]] = {}

    def execute(self, command: str, timeout: int | None = None) -> CommandResult:
        return self.commands.get(command, CommandResult("", "", 1))

    def path_exists(self, remote_path: str) -> bool:
        return remote_path in self.existing_paths

    def list_matching(self, directory: str, pattern: str) -> list[str]:
        return self.matches.get((directory, pattern), [])


class JobMonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.monitor = JobMonitor()

    def test_detects_non_zero_exit_code_as_failure(self) -> None:
        success = self.monitor._is_success(
            job_state="COMPLETED",
            exit_code="1:0",
            stdout="",
            stderr="",
            diagnostics="",
        )
        self.assertFalse(success)

    def test_detects_traceback_as_failure(self) -> None:
        success = self.monitor._is_success(
            job_state="COMPLETED",
            exit_code="0:0",
            stdout="Traceback (most recent call last): ...",
            stderr="",
            diagnostics="",
        )
        self.assertFalse(success)

    def test_detects_modulefile_error_as_failure_even_when_slurm_completed(self) -> None:
        success = self.monitor._is_success(
            job_state="COMPLETED",
            exit_code="0:0",
            stdout="scenario placeholder",
            stderr="ModuleCmd_Load.c(213):ERROR:105: Unable to locate a modulefile for 'definitely_missing_mpi_module'",
            diagnostics="",
        )
        self.assertFalse(success)

    def test_extracts_stdout_stderr_paths(self) -> None:
        text = "StdOut=/remote/workspace/test.out StdErr=/remote/workspace/test.err"
        self.assertEqual(
            self.monitor._extract_scontrol_field(text, "StdOut"),
            "/remote/workspace/test.out",
        )
        self.assertEqual(
            self.monitor._extract_scontrol_field(text, "StdErr"),
            "/remote/workspace/test.err",
        )

    def test_expands_scontrol_log_templates(self) -> None:
        client = FakeClient()
        paths = self.monitor._resolve_job_paths(
            client=client,
            job_id="36251232",
            job_name="factorial_sum_mpi",
            workdir="/remote/workspace/test_final_logic",
            stdout_path="/remote/workspace/test_final_logic/factorial_sum_mpi_%j.out",
            stderr_path="/remote/workspace/test_final_logic/factorial_sum_mpi_%j.err",
        )
        self.assertEqual(
            paths.stdout,
            "/remote/workspace/test_final_logic/factorial_sum_mpi_36251232.out",
        )
        self.assertEqual(
            paths.stderr,
            "/remote/workspace/test_final_logic/factorial_sum_mpi_36251232.err",
        )

    def test_falls_back_to_default_slurm_paths_from_workdir(self) -> None:
        client = FakeClient()
        client.existing_paths.add("/remote/workspace/test/slurm-123.out")
        client.existing_paths.add("/remote/workspace/test/slurm-123.err")
        paths = self.monitor._resolve_job_paths(
            client=client,
            job_id="123",
            job_name=None,
            workdir="/remote/workspace/test",
            stdout_path=None,
            stderr_path=None,
        )
        self.assertEqual(paths.stdout, "/remote/workspace/test/slurm-123.out")
        self.assertEqual(paths.stderr, "/remote/workspace/test/slurm-123.err")

    def test_falls_back_to_directory_search_for_custom_logs(self) -> None:
        client = FakeClient()
        client.matches[("/remote/workspace/test", "*123*.out")] = ["factorial_sum_mpi_123.out"]
        client.matches[("/remote/workspace/test", "*123*.err")] = ["factorial_sum_mpi_123.err"]
        paths = self.monitor._resolve_job_paths(
            client=client,
            job_id="123",
            job_name=None,
            workdir="/remote/workspace/test",
            stdout_path=None,
            stderr_path=None,
        )
        self.assertEqual(paths.stdout, "/remote/workspace/test/factorial_sum_mpi_123.out")
        self.assertEqual(paths.stderr, "/remote/workspace/test/factorial_sum_mpi_123.err")

    def test_collect_scheduler_data_uses_sacct_workdir_fallback(self) -> None:
        client = FakeClient()
        client.commands[
            "sacct -j 123 --format=JobIDRaw,JobName,State,ExitCode,Reason,Partition,WorkDir -P -n"
        ] = CommandResult(
            "123|factorial_sum_mpi|FAILED|1:0|NonZeroExitCode|cluster_partition|/remote/workspace/test",
            "",
            0,
        )
        client.commands["scontrol show job 123"] = CommandResult(
            "JobName=factorial_sum_mpi JobState=FAILED ExitCode=1:0 StdOut= StdErr= WorkDir=/remote/workspace/test",
            "",
            0,
        )
        client.existing_paths.add("/remote/workspace/test/slurm-123.out")
        client.existing_paths.add("/remote/workspace/test/slurm-123.err")

        diagnostics, job_state, exit_code, reason, paths = self.monitor._collect_scheduler_data(client, "123")

        self.assertEqual(job_state, "FAILED")
        self.assertEqual(exit_code, "1:0")
        self.assertEqual(reason, "NonZeroExitCode")
        self.assertEqual(paths.workdir, "/remote/workspace/test")
        self.assertEqual(paths.stdout, "/remote/workspace/test/slurm-123.out")
        self.assertIn("[sacct]", diagnostics)
        self.assertIn("[scontrol]", diagnostics)


if __name__ == "__main__":
    unittest.main()


