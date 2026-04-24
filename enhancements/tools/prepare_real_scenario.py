from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_config
from app.hpc_client import HPCClient
from app.models import RunState, SessionSnapshot
from app.persistence import JsonSessionStore


PYTHON_SCENARIOS = {
    "missing_module": """import definitely_missing_pkg
print("should not run")
""",
    "python_runtime": """raise ValueError("boom from real test")
""",
    "oom": """# Keep this scenario conservative for shared clusters.
raise MemoryError("simulated OOM from real test")
""",
    "timeout": """import time
time.sleep(120)
print("should timeout before this line")
""",
}

SLURM_TEMPLATES = {
    "missing_module": """#!/bin/bash
#SBATCH --job-name=hpcagent_missing_module
#SBATCH --output=hpcagent_missing_module_%j.out
#SBATCH --error=hpcagent_missing_module_%j.err
{partition_directive}{gres_directive}
#SBATCH --time=00:02:00
#SBATCH --cpus-per-task=1

python {python_name}
""",
    "python_runtime": """#!/bin/bash
#SBATCH --job-name=hpcagent_python_runtime
#SBATCH --output=hpcagent_python_runtime_%j.out
#SBATCH --error=hpcagent_python_runtime_%j.err
{partition_directive}{gres_directive}
#SBATCH --time=00:02:00
#SBATCH --cpus-per-task=1

python {python_name}
""",
    "invalid_partition": """#!/bin/bash
#SBATCH --job-name=hpcagent_invalid_partition
#SBATCH --output=hpcagent_invalid_partition_%j.out
#SBATCH --error=hpcagent_invalid_partition_%j.err
#SBATCH --partition=definitely_missing_partition
{gres_directive}
#SBATCH --time=00:02:00
#SBATCH --cpus-per-task=1

python {python_name}
""",
    "mpi_runtime": """#!/bin/bash
#SBATCH --job-name=hpcagent_mpi_runtime
#SBATCH --output=hpcagent_mpi_runtime_%j.out
#SBATCH --error=hpcagent_mpi_runtime_%j.err
{partition_directive}{gres_directive}
#SBATCH --time=00:02:00
#SBATCH --cpus-per-task=1

set -e
source /etc/profile >/dev/null 2>&1 || true
module load definitely_missing_mpi_module
python {python_name}
""",
    "oom": """#!/bin/bash
#SBATCH --job-name=hpcagent_oom
#SBATCH --output=hpcagent_oom_%j.out
#SBATCH --error=hpcagent_oom_%j.err
{partition_directive}{gres_directive}
#SBATCH --time=00:02:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=64M

python {python_name}
""",
    "timeout": """#!/bin/bash
#SBATCH --job-name=hpcagent_timeout
#SBATCH --output=hpcagent_timeout_%j.out
#SBATCH --error=hpcagent_timeout_%j.err
{partition_directive}{gres_directive}
#SBATCH --time=00:01:00
#SBATCH --cpus-per-task=1

python {python_name}
""",
}


def _directive(name: str, value: str | None) -> str:
    value = (value or "").strip()
    if not value:
        return ""
    return f"#SBATCH --{name}={value}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a real-cluster fault scenario for HPC-Agent.")
    parser.add_argument(
        "scenario",
        choices=sorted(SLURM_TEMPLATES),
        help="Scenario to prepare.",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--remote-dir", default=None)
    parser.add_argument(
        "--partition",
        default="cluster_partition",
        help="Partition directive for prepared scenarios. Pass an empty string to omit it.",
    )
    parser.add_argument(
        "--gres",
        default="gpu:1",
        help="GRES directive for prepared scenarios. Pass an empty string to omit it.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint_path = Path(args.checkpoint)
    remote_dir = args.remote_dir or f"/work/home/{config.hpc.username}/hpc-agent-real-tests/{args.scenario}"
    python_name = f"{args.scenario}.py"
    slurm_name = f"{args.scenario}.slurm"
    remote_python = f"{remote_dir.rstrip('/')}/{python_name}"
    remote_slurm = f"{remote_dir.rstrip('/')}/{slurm_name}"

    python_content = PYTHON_SCENARIOS.get(args.scenario, "print('scenario placeholder')\n")
    slurm_content = SLURM_TEMPLATES[args.scenario].format(
        python_name=python_name,
        partition_directive=_directive("partition", args.partition),
        gres_directive=_directive("gres", args.gres),
    )

    client = HPCClient(config.hpc)
    try:
        client.connect()
        client.write_text(remote_python, python_content)
        client.write_text(remote_slurm, slurm_content)
    finally:
        client.close()

    snapshot = SessionSnapshot(
        user_goal=f"real scenario: {args.scenario}",
        current_state=RunState.SUBMITTING,
        remote_cwd=remote_dir,
        last_python_path=remote_python,
        last_slurm_path=remote_slurm,
        completed_markers=["env_checked", "env_prepared", "python_written", "slurm_written"],
        observations={"stop_after_recovery": "true"},
    )
    JsonSessionStore(checkpoint_path).save(snapshot)

    print(json.dumps(
        {
            "scenario": args.scenario,
            "checkpoint": str(checkpoint_path),
            "remote_dir": remote_dir,
            "remote_python": remote_python,
            "remote_slurm": remote_slurm,
            "next_command": f"python main.py --config {args.config} --checkpoint {args.checkpoint} \"real scenario: {args.scenario}\"",
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

