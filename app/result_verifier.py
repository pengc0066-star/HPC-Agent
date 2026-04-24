from __future__ import annotations

import shlex
from dataclasses import dataclass

from .hpc_client import HPCClient
from .models import JobResult, SessionSnapshot


@dataclass
class VerificationOutcome:
    success: bool
    summary: str
    command: str = ""


class ResultVerifier:
    def build_command(self, snapshot: SessionSnapshot, job_result: JobResult) -> str | None:
        verification_mode = (snapshot.observations.get("verification_mode") or "").strip().lower()
        verification_target = (snapshot.observations.get("verification_target") or "").strip()
        expected_substring = snapshot.observations.get("verification_expected_substring") or ""
        expected_json_key = snapshot.observations.get("verification_expected_json_key") or ""

        if verification_mode == "stdout_contains" and expected_substring:
            # No remote command needed; use archived stdout/stderr in-process.
            return None

        target = verification_target or job_result.paths.stdout or job_result.paths.stderr
        if not target:
            return None

        quoted_target = shlex.quote(target)
        if verification_mode == "file_exists":
            return f"test -f {quoted_target}"
        if verification_mode == "json_key" and expected_json_key:
            path_literal = repr(target)
            key_literal = repr(expected_json_key)
            return (
                "python - <<'PY'\n"
                "import json\n"
                f"with open({path_literal}, 'r', encoding='utf-8') as f:\n"
                "    data = json.load(f)\n"
                f"key = {key_literal}\n"
                "if key not in data:\n"
                "    raise SystemExit(1)\n"
                "print(data[key])\n"
                "PY"
            )
        if verification_mode == "regex" and expected_substring:
            path_literal = repr(target)
            pattern_literal = repr(expected_substring)
            return (
                "python - <<'PY'\n"
                "import re, pathlib\n"
                f"text = pathlib.Path({path_literal}).read_text(encoding='utf-8', errors='replace')\n"
                f"pattern = {pattern_literal}\n"
                "raise SystemExit(0 if re.search(pattern, text) else 1)\n"
                "PY"
            )
        return None

    def verify(
        self,
        client: HPCClient,
        snapshot: SessionSnapshot,
        job_result: JobResult,
    ) -> VerificationOutcome:
        verification_mode = (snapshot.observations.get("verification_mode") or "").strip().lower()
        expected_substring = snapshot.observations.get("verification_expected_substring") or ""

        if verification_mode == "stdout_contains" and expected_substring:
            combined = "\n".join(part for part in (job_result.stdout, job_result.stderr) if part)
            ok = expected_substring in combined
            return VerificationOutcome(
                success=ok,
                summary=(
                    f"Verification {'passed' if ok else 'failed'}: expected substring "
                    f"{expected_substring!r} in job output."
                ),
            )

        command = self.build_command(snapshot, job_result)
        if not command:
            return VerificationOutcome(
                success=True,
                summary="Verification skipped: no explicit verification rule was configured.",
            )

        result = client.execute(command)
        return VerificationOutcome(
            success=result.exit_code == 0,
            summary=(
                "Verification passed via remote rule."
                if result.exit_code == 0
                else f"Verification failed via remote rule. {result.stderr or result.stdout}".strip()
            ),
            command=command,
        )

    def describe_available_modes(self) -> dict[str, str]:
        return {
            "file_exists": "Verify that a target output file exists on the remote HPC workspace.",
            "stdout_contains": "Verify that stdout/stderr contains a configured substring.",
            "json_key": "Verify that a JSON output file contains a configured top-level key.",
            "regex": "Verify that a target file matches a configured regex pattern.",
        }
