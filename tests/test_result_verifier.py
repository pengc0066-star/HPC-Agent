import unittest

from app.models import JobPaths, JobResult, RunState, SessionSnapshot
from app.result_verifier import ResultVerifier


class FakeClient:
    def __init__(self, exit_code: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.commands: list[str] = []

    def execute(self, command: str, timeout: int | None = None):
        self.commands.append(command)
        return type(
            "CommandResult",
            (),
            {"stdout": self.stdout, "stderr": self.stderr, "exit_code": self.exit_code},
        )()


class ResultVerifierTests(unittest.TestCase):
    def test_stdout_contains_rule_passes_without_remote_command(self) -> None:
        snapshot = SessionSnapshot(
            observations={
                "verification_mode": "stdout_contains",
                "verification_expected_substring": "sum=500500",
            }
        )
        job_result = JobResult(
            success=True,
            job_id="123",
            job_state="COMPLETED",
            exit_code="0:0",
            reason="None",
            stdout="sum=500500",
            stderr="",
            diagnostics="",
        )
        verifier = ResultVerifier()
        client = FakeClient()
        outcome = verifier.verify(client, snapshot, job_result)
        self.assertTrue(outcome.success)
        self.assertEqual(client.commands, [])

    def test_file_exists_rule_executes_remote_check(self) -> None:
        snapshot = SessionSnapshot(
            observations={
                "verification_mode": "file_exists",
                "verification_target": "/remote/workspace/result.txt",
            }
        )
        job_result = JobResult(
            success=True,
            job_id="123",
            job_state="COMPLETED",
            exit_code="0:0",
            reason="None",
            stdout="",
            stderr="",
            diagnostics="",
            paths=JobPaths(stdout="/remote/workspace/result.txt"),
        )
        verifier = ResultVerifier()
        client = FakeClient(exit_code=0)
        outcome = verifier.verify(client, snapshot, job_result)
        self.assertTrue(outcome.success)
        self.assertEqual(len(client.commands), 1)
        self.assertIn("test -f", client.commands[0])

    def test_failed_remote_verification_returns_failure(self) -> None:
        snapshot = SessionSnapshot(
            observations={
                "verification_mode": "file_exists",
                "verification_target": "/remote/workspace/missing.txt",
            }
        )
        job_result = JobResult(
            success=True,
            job_id="123",
            job_state="COMPLETED",
            exit_code="0:0",
            reason="None",
            stdout="",
            stderr="",
            diagnostics="",
        )
        verifier = ResultVerifier()
        client = FakeClient(exit_code=1, stderr="not found")
        outcome = verifier.verify(client, snapshot, job_result)
        self.assertFalse(outcome.success)
        self.assertIn("failed", outcome.summary.lower())


if __name__ == "__main__":
    unittest.main()


