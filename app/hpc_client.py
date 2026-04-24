from __future__ import annotations

import posixpath
import shlex
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from .models import HPCConfig

if TYPE_CHECKING:
    import paramiko


@dataclass
class CommandResult:
    stdout: str
    stderr: str
    exit_code: int


@dataclass
class TransferResult:
    success: bool
    error: str = ""


class HPCClient:
    def __init__(self, config: HPCConfig):
        self.config = config
        self.client: Optional[Any] = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        import paramiko

        with self._lock:
            if self.client is not None:
                return

            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            connect_kwargs: dict[str, Any] = {
                "hostname": self.config.host,
                "port": self.config.port,
                "username": self.config.username,
                "timeout": self.config.connect_timeout,
            }
            if self.config.key_path:
                connect_kwargs["key_filename"] = str(Path(self.config.key_path).expanduser())
                connect_kwargs["look_for_keys"] = False
                connect_kwargs["allow_agent"] = False

            client.connect(**connect_kwargs)
            self.client = client

    def execute(self, command: str, timeout: int | None = None) -> CommandResult:
        effective_timeout = timeout or self.config.command_timeout
        if self.client is None:
            self.connect()
        assert self.client is not None

        with self._lock:
            try:
                _, stdout, stderr = self.client.exec_command(command, timeout=effective_timeout)
                exit_code = stdout.channel.recv_exit_status()
                return CommandResult(
                    stdout.read().decode("utf-8", errors="replace").strip(),
                    stderr.read().decode("utf-8", errors="replace").strip(),
                    exit_code,
                )
            except Exception as exc:
                return CommandResult("", str(exc), -1)

    def write_text(self, remote_path: str, content: str) -> None:
        if self.client is None:
            self.connect()
        assert self.client is not None
        with self._lock:
            sftp = self.client.open_sftp()
            try:
                self._mkdir_p(sftp, posixpath.dirname(remote_path))
                with sftp.file(remote_path, "w") as handle:
                    handle.write(content)
            finally:
                sftp.close()

    def read_text(self, remote_path: str) -> str:
        if self.client is None:
            self.connect()
        assert self.client is not None
        with self._lock:
            sftp = self.client.open_sftp()
            try:
                with sftp.file(remote_path, "r") as handle:
                    data = handle.read()
                if isinstance(data, bytes):
                    return data.decode("utf-8", errors="replace")
                return str(data)
            finally:
                sftp.close()

    def upload_file(self, local_path: str, remote_path: str) -> TransferResult:
        if self.client is None:
            self.connect()
        assert self.client is not None
        with self._lock:
            sftp = self.client.open_sftp()
            try:
                self._mkdir_p(sftp, posixpath.dirname(remote_path))
                sftp.put(local_path, remote_path)
                return TransferResult(True)
            except Exception as exc:
                return TransferResult(False, str(exc))
            finally:
                sftp.close()

    def download_file(self, remote_path: str, local_path: str) -> TransferResult:
        if self.client is None:
            self.connect()
        assert self.client is not None
        local = Path(local_path)
        local.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            sftp = self.client.open_sftp()
            try:
                sftp.get(remote_path, str(local))
                return TransferResult(True)
            except Exception as exc:
                return TransferResult(False, str(exc))
            finally:
                sftp.close()

    def path_exists(self, remote_path: str) -> bool:
        if self.client is None:
            self.connect()
        assert self.client is not None
        with self._lock:
            sftp = self.client.open_sftp()
            try:
                sftp.stat(remote_path)
                return True
            except OSError:
                return False
            finally:
                sftp.close()

    def list_matching(self, directory: str, pattern: str) -> list[str]:
        quoted_directory = shlex.quote(directory)
        quoted_pattern = shlex.quote(pattern)
        command = (
            f"cd {quoted_directory} >/dev/null 2>&1 && "
            f"find . -maxdepth 1 -type f -name {quoted_pattern} -printf '%f\\n' | sort"
        )
        result = self.execute(command)
        if result.exit_code != 0 or not result.stdout:
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def get_env_tools(self) -> list[str]:
        tools: list[str] = []
        if self.execute("conda --version").exit_code == 0:
            tools.append("conda")
        if self.execute("source /etc/profile >/dev/null 2>&1; module --version").exit_code == 0:
            tools.append("module")
        return tools

    def close(self) -> None:
        with self._lock:
            if self.client is not None:
                self.client.close()
                self.client = None

    def _mkdir_p(self, sftp: paramiko.SFTPClient, remote_dir: str) -> None:
        if not remote_dir or remote_dir == "/":
            return
        parts = []
        current = remote_dir
        while current not in ("", "/"):
            parts.append(current)
            current = posixpath.dirname(current)
        for path in reversed(parts):
            try:
                sftp.stat(path)
            except OSError:
                sftp.mkdir(path)
