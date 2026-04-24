from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import load_config
from .hpc_client import HPCClient
from .job_monitor import JobMonitor
from .persistence import JsonSessionStore
from .repair_planner import RepairPlanner
from .result_store import ResultStore
from .state_machine import StateMachine


@dataclass
class BackgroundMonitorHandle:
    job_id: str
    pid: int
    command: list[str]


def is_process_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    if os.name == "nt":
        return _is_process_alive_windows(pid)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _is_process_alive_windows(pid: int) -> bool:
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return False

    process_query_limited_information = 0x1000
    still_active = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
    if not handle:
        return False
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return int(exit_code.value) == still_active
    finally:
        kernel32.CloseHandle(handle)


def start_background_monitor(config_path: str, checkpoint_path: str, job_id: str) -> BackgroundMonitorHandle:
    project_root = Path(__file__).resolve().parent.parent
    command = [
        sys.executable,
        str(project_root / "main.py"),
        "--config",
        str(Path(config_path).resolve()),
        "--checkpoint",
        str(Path(checkpoint_path).resolve()),
        "--monitor-job",
        str(job_id),
    ]
    popen_kwargs = {
        "cwd": str(project_root),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess,
            "DETACHED_PROCESS",
            0,
        )
        process = subprocess.Popen(command, creationflags=creationflags, **popen_kwargs)
    else:
        process = subprocess.Popen(command, start_new_session=True, **popen_kwargs)
    return BackgroundMonitorHandle(job_id=job_id, pid=process.pid, command=command)


def run_background_monitor(config_path: str, checkpoint_path: str, job_id: str) -> None:
    _monitor_entry(config_path, checkpoint_path, job_id)


def _monitor_entry(config_path: str, checkpoint_path: str, job_id: str) -> None:
    config = load_config(config_path)
    store = JsonSessionStore(checkpoint_path)
    snapshot = store.load()
    client = HPCClient(config.hpc)
    monitor = JobMonitor(
        polling_interval=config.settings.polling_interval,
        log_tail_lines=config.settings.log_tail_lines,
    )
    result_store = ResultStore(store.path.parent / "runs")
    repair_planner = RepairPlanner()
    state_machine = StateMachine(snapshot)
    try:
        snapshot.monitor_pid = os.getpid()
        snapshot.monitor_command = " ".join(
            [
                sys.executable,
                str(Path(__file__).resolve().parent.parent / "main.py"),
                "--config",
                str(Path(config_path).resolve()),
                "--checkpoint",
                str(Path(checkpoint_path).resolve()),
                "--monitor-job",
                str(job_id),
            ]
        )
        store.save(snapshot)
        client.connect()
        job_result = monitor.wait_for_completion(client, job_id, snapshot.user_goal)
        archive_dir = result_store.archive_job_result(snapshot, job_result, client)
        snapshot.last_archive_dir = archive_dir
        snapshot.last_job_summary = job_result.summary
        snapshot.notes.append(job_result.summary)
        snapshot.monitor_pid = None
        snapshot.monitor_command = None
        if job_result.success:
            state_machine.mark_job_completed()
            state_machine.mark_verified(job_result.summary)
        else:
            assert job_result.recovery is not None
            repair_planner.apply_recovery(snapshot, job_result.recovery)
            state_machine.recover(job_result.recovery)
        store.save(snapshot)
    except Exception as exc:
        snapshot.last_error = str(exc)
        snapshot.notes.append(f"Background monitor crashed: {exc}")
        snapshot.monitor_pid = None
        snapshot.monitor_command = None
        snapshot.last_archive_dir = result_store.archive_runtime_failure(
            snapshot,
            title="background_monitor_failure",
            content=str(exc),
        )
        store.save(snapshot)
    finally:
        client.close()
