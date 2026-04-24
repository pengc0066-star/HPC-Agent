from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python enhancements/tools/checkpoint_summary.py <checkpoint.json>")
        return 2

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"checkpoint not found: {path}")
        return 1

    payload = json.loads(path.read_text(encoding="utf-8"))
    observations = payload.get("observations", {}) or {}
    keys = [
        "user_goal",
        "current_state",
        "job_id",
        "recovery_reason",
        "last_error",
        "last_archive_dir",
        "monitor_pid",
        "monitor_command",
        "pending_confirmation_message",
        "pending_resume_state",
    ]
    for key in keys:
        print(f"{key}={payload.get(key)}")
    print(f"last_verification_summary={observations.get('last_verification_summary')}")
    print(f"missing_modules={observations.get('missing_modules')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
