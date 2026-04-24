import json
import unittest
from pathlib import Path
import shutil

from app.models import JobPaths, JobResult, RunState, SessionSnapshot
from app.result_store import ResultStore


class FakeClient:
    def __init__(self) -> None:
        self.downloads: list[tuple[str, str]] = []

    def download_file(self, remote_path: str, local_path: str):
        self.downloads.append((remote_path, local_path))
        Path(local_path).write_text(f"downloaded:{remote_path}", encoding="utf-8")
        return type("TransferResult", (), {"success": True, "error": ""})()


class ResultStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("D:/Agent/hpc-agent/.tmp-tests/result-store")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.tmp.exists():
            shutil.rmtree(self.tmp)

    def test_archives_success_result_under_success_dir(self) -> None:
        store = ResultStore(self.tmp)
        snapshot = SessionSnapshot(
            user_goal="parallel sum 1 to 1000",
            last_python_path="/remote/workspace/sum_parallel.py",
            last_slurm_path="/remote/workspace/sum_parallel.slurm",
            job_id="36263410",
        )
        job_result = JobResult(
            success=True,
            job_id="36263410",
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
            summary="Job completed",
        )

        archived = store.archive_job_result(snapshot, job_result, FakeClient())
        archived_path = Path(archived)

        self.assertIn("success", archived)
        self.assertTrue((archived_path / "summary.txt").exists())
        self.assertTrue((archived_path / "metadata.json").exists())
        self.assertTrue((archived_path / "python__sum_parallel.py").exists())
        self.assertTrue((archived_path / "slurm__sum_parallel.slurm").exists())
        self.assertTrue((archived_path / "stdout__sum_parallel.out").exists())
        self.assertTrue((archived_path / "stderr__sum_parallel.err").exists())
        metadata = json.loads((archived_path / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["job"]["job_id"], "36263410")

    def test_archives_runtime_failure_under_failure_dir(self) -> None:
        store = ResultStore(self.tmp)
        snapshot = SessionSnapshot(user_goal="parallel sum", last_error="planner invalid")
        archived = store.archive_runtime_failure(snapshot, "runtime failure", "boom")
        archived_path = Path(archived)

        self.assertIn("failure", archived)
        self.assertTrue((archived_path / "runtime_failure.txt").exists())
        self.assertTrue((archived_path / "metadata.json").exists())
        self.assertIn("__runtime__", archived_path.name)

    def test_backfills_finished_checkpoint_into_success_archive(self) -> None:
        store = ResultStore(self.tmp)
        snapshot = SessionSnapshot(
            user_goal="parallel sum 1 to 1000",
            current_state=RunState.FINISHED,
            job_id="36263410",
            last_job_summary="Job 36263410: state=COMPLETED, exit_code=0:0, reason=None\nResult: success\nstdout tail:\nsum=500500",
        )
        archived = store.archive_checkpoint_backfill(snapshot, reason="checkpoint-only")
        archived_path = Path(archived)

        self.assertIn("success", archived)
        self.assertTrue((archived_path / "summary.txt").exists())
        self.assertTrue((archived_path / "stdout.txt").exists())
        self.assertTrue((archived_path / "metadata.json").exists())


if __name__ == "__main__":
    unittest.main()


