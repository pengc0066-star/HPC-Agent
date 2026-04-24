import io
import unittest
from pathlib import Path
from unittest.mock import patch
import contextlib
import shutil

from app.agent_runtime import AgentRuntime
from app.models import (
    AppConfig,
    APIConfig,
    ExecutionResult,
    HPCConfig,
    JobPaths,
    JobResult,
    RunState,
    SessionSnapshot,
    Settings,
)
from app.persistence import JsonSessionStore


class FakeClient:
    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def execute(self, command: str, timeout: int | None = None):
        return type("CommandResult", (), {"stdout": "", "stderr": "", "exit_code": 0})()

    def download_file(self, remote_path: str, local_path: str):
        Path(local_path).write_text("downloaded", encoding="utf-8")
        return type("TransferResult", (), {"success": True, "error": ""})()


class FakeBrain:
    def propose_action(self, prompt: str):
        raise AssertionError("planner should not be called while resuming monitoring")


class FakeMonitor:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def wait_for_completion(self, client, job_id, user_goal):
        return JobResult(
            success=True,
            job_id=job_id,
            job_state="COMPLETED",
            exit_code="0:0",
            reason="None",
            stdout="sum=500500",
            stderr="",
            diagnostics="[sacct]",
            paths=JobPaths(
                stdout="/remote/workspace/sum_parallel.out",
                stderr="/remote/workspace/sum_parallel.err",
                workdir="/remote/workspace",
            ),
            summary="job success",
        )


class FakeFailingMonitor:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def wait_for_completion(self, client, job_id, user_goal):
        from app.models import RecoveryDecision

        return JobResult(
            success=False,
            job_id=job_id,
            job_state="FAILED",
            exit_code="1:0",
            reason="None",
            stdout="",
            stderr="Traceback\nValueError: boom",
            diagnostics="[sacct]",
            summary="job failed",
            recovery=RecoveryDecision(
                next_state=RunState.WRITE_PYTHON,
                reason="python_runtime",
                summary="Runtime failed inside the Python program.",
            ),
        )


class FakeLaunchHandle:
    def __init__(self) -> None:
        self.job_id = "123"
        self.pid = 9876
        self.command = ["python", "main.py", "--monitor-job", "123"]


class AgentRuntimeMonitoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("D:/Agent/hpc-agent/.tmp-tests/agent-runtime-monitoring")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.tmp.exists():
            shutil.rmtree(self.tmp)

    def test_resume_monitoring_without_planner(self) -> None:
        checkpoint = self.tmp / "session.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="parallel sum",
                current_state=RunState.MONITORING,
                job_id="123",
                last_python_path="/remote/workspace/sum_parallel.py",
                last_slurm_path="/remote/workspace/sum_parallel.slurm",
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=2),
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()), patch(
            "app.agent_runtime.JobMonitor", FakeMonitor
        ):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.run_goal("parallel sum")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.FINISHED)
        self.assertTrue(saved.last_archive_dir)
        self.assertIsNone(saved.monitor_pid)

    def test_async_submit_starts_background_monitor_and_stops(self) -> None:
        checkpoint = self.tmp / "session-async.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="parallel sum",
                current_state=RunState.SUBMITTING,
                remote_cwd="/remote/workspace",
                last_python_path="/remote/workspace/sum_parallel.py",
                last_slurm_path="/remote/workspace/sum_parallel.slurm",
                completed_markers=["env_checked", "env_prepared", "python_written", "slurm_written"],
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=1, async_submit=True),
        )
        submit_result = type(
            "Result",
            (),
            {
                "success": True,
                "stdout": "Submitted batch job 123",
                "stderr": "",
                "exit_code": 0,
                "job_id": "123",
                "requires_confirmation": False,
            },
        )()

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()), patch(
            "app.agent_runtime.start_background_monitor", return_value=FakeLaunchHandle()
        ):
            runtime = AgentRuntime("config.yaml", str(checkpoint), async_submit=True)
            runtime.executor = type(
                "Executor",
                (),
                {"execute": lambda self, client, snapshot, proposal: submit_result},
            )()
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.run_goal("parallel sum")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.MONITORING)
        self.assertEqual(saved.job_id, "123")
        self.assertEqual(saved.monitor_pid, 9876)
        self.assertIn("--monitor-job", saved.monitor_command)

    def test_submission_failure_archives_recovered_state_and_reason(self) -> None:
        checkpoint = self.tmp / "session-submit-failure.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="parallel sum",
                current_state=RunState.SUBMITTING,
                remote_cwd="/remote/workspace",
                last_python_path="/remote/workspace/sum_parallel.py",
                last_slurm_path="/remote/workspace/sum_parallel.slurm",
                completed_markers=["env_checked", "env_prepared", "python_written", "slurm_written"],
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=1),
        )
        submit_result = ExecutionResult(
            success=False,
            stderr=(
                "sbatch: error: min tres(gres/dcu) request 0 exceeds per-job max tres limit 1\n"
                "sbatch: error: QOSMinGRES"
            ),
            exit_code=1,
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            runtime.executor = type(
                "Executor",
                (),
                {"execute": lambda self, client, snapshot, proposal: submit_result},
            )()
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.run_goal("parallel sum")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.WRITE_SLURM)
        self.assertEqual(saved.recovery_reason, "dcu_gres_required")
        self.assertEqual(saved.observations["required_slurm_gres"], "dcu:1")
        metadata_path = Path(saved.last_archive_dir) / "metadata.json"
        metadata = __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["current_state"], RunState.WRITE_SLURM.value)
        self.assertEqual(metadata["recovery_reason"], "dcu_gres_required")

    def test_submission_failure_stop_after_recovery_waits_for_review(self) -> None:
        checkpoint = self.tmp / "session-submit-stop-after-recovery.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="real scenario: invalid_partition",
                current_state=RunState.SUBMITTING,
                remote_cwd="/remote/workspace",
                last_python_path="/remote/workspace/invalid_partition.py",
                last_slurm_path="/remote/workspace/invalid_partition.slurm",
                completed_markers=["env_checked", "env_prepared", "python_written", "slurm_written"],
                observations={"stop_after_recovery": "true"},
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=1),
        )
        submit_result = ExecutionResult(
            success=False,
            stderr=(
                "sbatch: error: invalid partition specified: definitely_missing_partition\n"
                "sbatch: error: Batch job submission failed: Invalid partition name specified"
            ),
            exit_code=1,
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            runtime.executor = type(
                "Executor",
                (),
                {"execute": lambda self, client, snapshot, proposal: submit_result},
            )()
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.run_goal("real scenario: invalid_partition")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.AWAITING_CONFIRMATION)
        self.assertEqual(saved.recovery_reason, "partition_or_qos")
        self.assertEqual(saved.pending_resume_state, RunState.WRITE_SLURM)
        self.assertIn("Real scenario recovery classified", saved.pending_confirmation_message)

    def test_failed_dependency_install_stops_for_operator_review(self) -> None:
        checkpoint = self.tmp / "session-install-failure.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="real scenario: missing_module",
                current_state=RunState.ENV_PREP,
                remote_cwd="/remote/workspace",
                last_error="Runtime failed due to missing Python dependencies.",
                observations={"missing_modules": "definitely_missing_pkg"},
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=2),
        )
        install_result = ExecutionResult(
            success=False,
            stderr="ERROR: No matching distribution found for definitely_missing_pkg",
            exit_code=1,
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            runtime.executor = type(
                "Executor",
                (),
                {"execute": lambda self, client, snapshot, proposal: install_result},
            )()
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.run_goal("real scenario: missing_module")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.AWAITING_CONFIRMATION)
        self.assertEqual(saved.pending_resume_state, RunState.ENV_PREP)
        self.assertIn("Dependency repair failed", saved.pending_confirmation_message)
        self.assertTrue(saved.last_archive_dir)

    def test_real_scenario_stop_after_recovery_waits_for_review(self) -> None:
        checkpoint = self.tmp / "session-stop-after-recovery.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="real scenario: python_runtime",
                current_state=RunState.MONITORING,
                job_id="123",
                last_python_path="/remote/workspace/python_runtime.py",
                last_slurm_path="/remote/workspace/python_runtime.slurm",
                observations={"stop_after_recovery": "true"},
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=2),
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()), patch(
            "app.agent_runtime.JobMonitor", FakeFailingMonitor
        ):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.run_goal("real scenario: python_runtime")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.AWAITING_CONFIRMATION)
        self.assertEqual(saved.recovery_reason, "python_runtime")
        self.assertEqual(saved.pending_resume_state, RunState.WRITE_PYTHON)
        self.assertIn("Real scenario recovery classified", saved.pending_confirmation_message)

    def test_monitoring_with_live_background_pid_does_not_take_over(self) -> None:
        checkpoint = self.tmp / "session-live-monitor.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="parallel sum",
                current_state=RunState.MONITORING,
                job_id="123",
                monitor_pid=9876,
                monitor_command="python main.py --monitor-job 123",
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=1),
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()), patch(
            "app.agent_runtime.JobMonitor", FakeMonitor
        ), patch("app.agent_runtime.is_process_alive", return_value=True):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                runtime.run_goal("parallel sum")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.MONITORING)
        self.assertEqual(saved.monitor_pid, 9876)
        self.assertIn("already being monitored", captured.getvalue())

    def test_monitoring_with_stale_background_pid_is_taken_over(self) -> None:
        checkpoint = self.tmp / "session-stale-monitor.json"
        JsonSessionStore(checkpoint).save(
            SessionSnapshot(
                user_goal="parallel sum",
                current_state=RunState.MONITORING,
                job_id="123",
                monitor_pid=9876,
                monitor_command="python main.py --monitor-job 123",
                last_python_path="/remote/workspace/sum_parallel.py",
                last_slurm_path="/remote/workspace/sum_parallel.slurm",
            )
        )
        fake_config = AppConfig(
            api=APIConfig(provider="test", api_key="x", base_url="https://example.invalid", model="test"),
            hpc=HPCConfig(host="example", username="user"),
            settings=Settings(max_iterations=2),
        )

        with patch("app.agent_runtime.load_config", return_value=fake_config), patch(
            "app.agent_runtime.HPCClient", return_value=FakeClient()
        ), patch("app.agent_runtime.LLMBrain", return_value=FakeBrain()), patch(
            "app.agent_runtime.JobMonitor", FakeMonitor
        ), patch("app.agent_runtime.is_process_alive", return_value=False):
            runtime = AgentRuntime("config.yaml", str(checkpoint))
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                runtime.run_goal("parallel sum")

        saved = JsonSessionStore(checkpoint).load()
        self.assertEqual(saved.current_state, RunState.FINISHED)
        self.assertIsNone(saved.monitor_pid)
        self.assertIsNone(saved.monitor_command)
        self.assertTrue(saved.last_archive_dir)
        self.assertIn("stale", captured.getvalue().lower())


