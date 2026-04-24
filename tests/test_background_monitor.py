import json
import unittest
from pathlib import Path
from unittest.mock import patch
import shutil
import sys

from app.models import (
    AppConfig,
    APIConfig,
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

    def download_file(self, remote_path: str, local_path: str):
        Path(local_path).write_text("downloaded", encoding="utf-8")
        return type("TransferResult", (), {"success": True, "error": ""})()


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
            stdout="500500",
            stderr="",
            diagnostics="[sacct]",
            paths=JobPaths(
                stdout="/remote/workspace/sum_parallel.out",
                stderr="/remote/workspace/sum_parallel.err",
                workdir="/remote/workspace",
            ),
            summary="job success",
        )


class FakePopen:
    def __init__(self, command, **kwargs) -> None:
        self.command = command
        self.kwargs = kwargs
        self.pid = 4567


class BackgroundMonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("D:/Agent/hpc-agent/.tmp-tests/background-monitor")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.tmp.exists():
            shutil.rmtree(self.tmp)

    def test_monitor_entry_updates_checkpoint_and_archive(self) -> None:
        checkpoint = self.tmp / "session.json"
        store = JsonSessionStore(checkpoint)
        store.save(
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
            settings=Settings(),
        )

        with patch("app.background_monitor.load_config", return_value=fake_config), patch(
            "app.background_monitor.HPCClient", return_value=FakeClient()
        ), patch("app.background_monitor.JobMonitor", FakeMonitor):
            from app.background_monitor import _monitor_entry

            _monitor_entry("config.yaml", str(checkpoint), "123")

        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        self.assertEqual(saved["current_state"], "FINISHED")
        self.assertTrue(saved["last_archive_dir"])
        self.assertIn("job success", saved["last_job_summary"])
        self.assertIsNone(saved["monitor_pid"])

    def test_start_background_monitor_spawns_detached_process(self) -> None:
        with patch("app.background_monitor.subprocess.Popen", FakePopen):
            from app.background_monitor import start_background_monitor

            handle = start_background_monitor("config.yaml", str(self.tmp / "session.json"), "123")

        self.assertEqual(handle.job_id, "123")
        self.assertEqual(handle.pid, 4567)
        self.assertEqual(handle.command[-2:], ["--monitor-job", "123"])
        self.assertEqual(handle.command[0], sys.executable)

    def test_is_process_alive_rejects_invalid_pid(self) -> None:
        from app.background_monitor import is_process_alive

        self.assertFalse(is_process_alive(None))
        self.assertFalse(is_process_alive(0))


if __name__ == "__main__":
    unittest.main()


