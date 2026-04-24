from __future__ import annotations

import re
import shlex
import time

from .failure_classifier import classify_failure, extract_missing_modules
from .hpc_client import HPCClient
from .models import JobPaths, JobResult, RecoveryDecision


class JobMonitor:
    def __init__(self, polling_interval: int = 20, log_tail_lines: int = 100):
        self.polling_interval = polling_interval
        self.log_tail_lines = log_tail_lines

    def wait_for_completion(self, client: HPCClient, job_id: str, user_goal: str) -> JobResult:
        while True:
            result = client.execute(f"squeue -j {job_id} -h -o %t")
            if not result.stdout.strip():
                break
            time.sleep(self.polling_interval)

        diagnostics, job_state, exit_code, reason, paths = self._collect_scheduler_data(client, job_id)
        stdout = self._safe_read(client, paths.stdout)
        stderr = self._safe_read(client, paths.stderr)

        success = self._is_success(job_state, exit_code, stdout, stderr, diagnostics)
        enriched_diagnostics = self._enrich_diagnostics(client, stdout, stderr, diagnostics)
        summary = self._build_summary(
            job_id,
            success,
            job_state,
            exit_code,
            reason,
            paths,
            stdout,
            stderr,
        )
        recovery: RecoveryDecision | None = None
        if not success:
            recovery = classify_failure(stdout, stderr, enriched_diagnostics)
        return JobResult(
            success=success,
            job_id=job_id,
            job_state=job_state,
            exit_code=exit_code,
            reason=reason,
            stdout=stdout,
            stderr=stderr,
            diagnostics=enriched_diagnostics,
            paths=paths,
            summary=summary,
            recovery=recovery,
        )

    def _collect_scheduler_data(
        self,
        client: HPCClient,
        job_id: str,
    ) -> tuple[str, str, str, str, JobPaths]:
        sacct = client.execute(
            f"sacct -j {job_id} --format=JobIDRaw,JobName,State,ExitCode,Reason,Partition,WorkDir -P -n"
        )
        scontrol = client.execute(f"scontrol show job {job_id}")

        diagnostics = []
        if sacct.stdout:
            diagnostics.append("[sacct]\n" + sacct.stdout)
        elif sacct.stderr:
            diagnostics.append("[sacct error]\n" + sacct.stderr)
        if scontrol.stdout:
            diagnostics.append("[scontrol]\n" + self._summarize_scontrol(scontrol.stdout))
        elif scontrol.stderr:
            diagnostics.append("[scontrol error]\n" + scontrol.stderr)

        job_state = "UNKNOWN"
        exit_code = "unknown"
        reason = "unknown"
        job_name: str | None = None
        workdir = self._extract_scontrol_field(scontrol.stdout, "WorkDir")

        for row in self._parse_sacct_rows(sacct.stdout):
            if row.get("JobIDRaw") != job_id:
                continue
            job_name = row.get("JobName") or job_name
            job_state = row.get("State") or job_state
            exit_code = row.get("ExitCode") or exit_code
            reason = row.get("Reason") or reason
            workdir = row.get("WorkDir") or workdir
            break

        if job_name is None:
            job_name = self._extract_scontrol_field(scontrol.stdout, "JobName")

        stdout_path = self._extract_scontrol_field(scontrol.stdout, "StdOut")
        stderr_path = self._extract_scontrol_field(scontrol.stdout, "StdErr")
        paths = self._resolve_job_paths(
            client=client,
            job_id=job_id,
            job_name=job_name,
            workdir=workdir,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
        return "\n\n".join(diagnostics).strip(), job_state, exit_code, reason, paths

    def _parse_sacct_rows(self, text: str) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for raw_line in (text or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("|")
            rows.append(
                {
                    "JobIDRaw": parts[0] if len(parts) > 0 else "",
                    "JobName": parts[1] if len(parts) > 1 else "",
                    "State": parts[2] if len(parts) > 2 else "",
                    "ExitCode": parts[3] if len(parts) > 3 else "",
                    "Reason": parts[4] if len(parts) > 4 else "",
                    "Partition": parts[5] if len(parts) > 5 else "",
                    "WorkDir": parts[6] if len(parts) > 6 else "",
                }
            )
        return rows

    def _summarize_scontrol(self, text: str) -> str:
        keys = [
            "JobName",
            "JobState",
            "Reason",
            "ExitCode",
            "DerivedExitCode",
            "Partition",
            "QOS",
            "StdOut",
            "StdErr",
            "WorkDir",
        ]
        values = []
        for key in keys:
            value = self._extract_scontrol_field(text, key)
            if value:
                values.append(f"{key}={value}")
        return "\n".join(values) if values else (text or "").strip()

    def _extract_scontrol_field(self, text: str, key: str) -> str | None:
        match = re.search(rf"{key}=([^ \n]+)", text or "")
        return match.group(1) if match else None

    def _resolve_job_paths(
        self,
        client: HPCClient,
        job_id: str,
        job_name: str | None,
        workdir: str | None,
        stdout_path: str | None,
        stderr_path: str | None,
    ) -> JobPaths:
        resolved_stdout = self._expand_slurm_path(stdout_path, job_id, job_name)
        resolved_stderr = self._expand_slurm_path(stderr_path, job_id, job_name)

        if not resolved_stdout and workdir:
            resolved_stdout = self._fallback_log_path(client, workdir, job_id, "out", job_name)
        if not resolved_stderr and workdir:
            resolved_stderr = self._fallback_log_path(client, workdir, job_id, "err", job_name)

        if not resolved_stderr and resolved_stdout:
            inferred = self._sibling_error_path(resolved_stdout)
            if inferred and self._path_exists(client, inferred):
                resolved_stderr = inferred

        return JobPaths(stdout=resolved_stdout, stderr=resolved_stderr, workdir=workdir)

    def _expand_slurm_path(
        self,
        remote_path: str | None,
        job_id: str,
        job_name: str | None,
    ) -> str | None:
        if not remote_path:
            return None
        expanded = remote_path
        replacements = {
            "%j": job_id,
            "%J": job_id,
            "%A": job_id,
        }
        if job_name:
            replacements["%x"] = job_name
        for token, value in replacements.items():
            expanded = expanded.replace(token, value)
        return expanded

    def _fallback_log_path(
        self,
        client: HPCClient,
        workdir: str,
        job_id: str,
        extension: str,
        job_name: str | None,
    ) -> str | None:
        candidates: list[str] = []
        if job_name:
            candidates.append(posix_join(workdir, f"{job_name}_{job_id}.{extension}"))
        candidates.append(posix_join(workdir, f"slurm-{job_id}.{extension}"))

        for candidate in candidates:
            if self._path_exists(client, candidate):
                return candidate

        if hasattr(client, "list_matching"):
            matches = client.list_matching(workdir, f"*{job_id}*.{extension}")
            if matches:
                return posix_join(workdir, matches[0])

        return None

    def _sibling_error_path(self, stdout_path: str) -> str | None:
        if stdout_path.endswith(".out"):
            return stdout_path[:-4] + ".err"
        return None

    def _path_exists(self, client: HPCClient, remote_path: str) -> bool:
        if hasattr(client, "path_exists"):
            return client.path_exists(remote_path)
        quoted = shlex.quote(remote_path)
        return client.execute(f"test -f {quoted}").exit_code == 0

    def _safe_read(self, client: HPCClient, remote_path: str | None) -> str:
        if not remote_path:
            return ""
        quoted = shlex.quote(remote_path)
        result = client.execute(f"tail -n {self.log_tail_lines} {quoted}")
        if result.exit_code == 0:
            return result.stdout
        fallback = client.execute(f"cat {quoted}")
        if fallback.exit_code == 0:
            return fallback.stdout
        return fallback.stderr or fallback.stdout or result.stderr or result.stdout

    def _enrich_diagnostics(
        self,
        client: HPCClient,
        stdout: str,
        stderr: str,
        diagnostics: str,
    ) -> str:
        combined = "\n".join(part for part in (stdout, stderr, diagnostics) if part)
        chunks = [diagnostics] if diagnostics else []

        missing_modules = extract_missing_modules(combined)
        if missing_modules:
            chunks.append(
                "[python-deps]\nMissing modules: "
                + ", ".join(missing_modules)
                + "\nSuggested install: "
                + ", ".join(
                    f"conda run -n base python -m pip install {module_name}"
                    for module_name in missing_modules
                )
            )

        if self._looks_like_mpi_environment_error(combined):
            mpi_diagnostics = self._get_mpi_environment_diagnostics(client)
            if mpi_diagnostics:
                chunks.append("[mpi-env]\n" + mpi_diagnostics)

        return "\n\n".join(chunk for chunk in chunks if chunk).strip()

    def _looks_like_mpi_environment_error(self, text: str) -> bool:
        lowered = (text or "").lower()
        indicators = [
            "unable to locate a modulefile",
            "conflicts with the currently loaded module",
            "tcl command execution failed: conflict",
            "cannot load mpi library",
            "libmpi.so",
            "mpi4py",
            "mpirun",
            "mpiexec",
            "mpi_init",
        ]
        return any(indicator in lowered for indicator in indicators)

    def _get_mpi_environment_diagnostics(self, client: HPCClient) -> str:
        commands = [
            "source /etc/profile >/dev/null 2>&1; module -t avail 2>&1 | grep -Ei 'mpi|openmpi|mpich|hpcx' | head -n 120",
            "source /etc/profile >/dev/null 2>&1; module spider mpi 2>&1 | head -n 160",
            "source ~/miniconda3/bin/activate >/dev/null 2>&1; conda activate base >/dev/null 2>&1; python - <<'PY'\nimport os, sys\nprint('python=', sys.executable)\nprint('LD_LIBRARY_PATH=', os.environ.get('LD_LIBRARY_PATH', ''))\nPY",
            "which mpirun 2>/dev/null || true; which mpiexec 2>/dev/null || true; ldconfig -p 2>/dev/null | grep -i libmpi | head -n 20",
        ]
        chunks = []
        for command in commands:
            result = client.execute(command)
            text = (result.stdout or result.stderr or "").strip()
            if text:
                chunks.append(f"$ {command}\n{text}")
        return "\n\n".join(chunks).strip()

    def _is_success(
        self,
        job_state: str,
        exit_code: str,
        stdout: str,
        stderr: str,
        diagnostics: str,
    ) -> bool:
        lowered = "\n".join([job_state, exit_code, stdout, stderr, diagnostics]).lower()
        if self._looks_like_mpi_environment_error(lowered):
            return False
        if any(token in lowered for token in ("failed", "cancelled", "timeout", "oom", "nonzeroexitcode")):
            return False
        if "traceback" in lowered:
            return False
        match = re.match(r"(\d+):(\d+)", exit_code or "")
        if match and (match.group(1) != "0" or match.group(2) != "0"):
            return False
        return True

    def _build_summary(
        self,
        job_id: str,
        success: bool,
        job_state: str,
        exit_code: str,
        reason: str,
        paths: JobPaths,
        stdout: str,
        stderr: str,
    ) -> str:
        lines = [
            f"Job {job_id}: state={job_state}, exit_code={exit_code}, reason={reason}",
        ]
        if paths.workdir:
            lines.append(f"workdir: {paths.workdir}")
        if paths.stdout:
            lines.append(f"stdout: {paths.stdout}")
        if paths.stderr:
            lines.append(f"stderr: {paths.stderr}")
        lines.append("Result: success" if success else "Result: failure")
        if stderr:
            lines.append("stderr tail:")
            lines.append(stderr[:1200])
        elif stdout:
            lines.append("stdout tail:")
            lines.append(stdout[:1200])
        return "\n".join(lines)


def posix_join(base: str, name: str) -> str:
    return (base.rstrip("/") + "/" + name.lstrip("/")) if base else name
