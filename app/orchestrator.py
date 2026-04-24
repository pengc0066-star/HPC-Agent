from __future__ import annotations

import argparse

from .agent_runtime import AgentRuntime
from .background_monitor import run_background_monitor


class Orchestrator(AgentRuntime):
    """Backward-compatible name for the bounded HPC agent runtime."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded HPC agent entrypoint")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default="session.json")
    parser.add_argument(
        "--confirm",
        choices=("yes", "no"),
        help="Resolve a pending destructive-action confirmation.",
    )
    parser.add_argument(
        "--monitor-job",
        help="Start a background monitor for an existing JobID using the current checkpoint.",
    )
    parser.add_argument(
        "--async",
        dest="async_submit",
        action="store_true",
        help="Submit the job and return immediately after a detached monitor is launched.",
    )
    parser.add_argument(
        "--archive-latest",
        action="store_true",
        help="Archive the latest finished job from the checkpoint if it has not been archived yet.",
    )
    parser.add_argument(
        "--verify-mode",
        choices=("file_exists", "stdout_contains", "json_key", "regex"),
        help="Enable a built-in post-job verification rule for real-cluster testing.",
    )
    parser.add_argument(
        "--verify-target",
        help="Remote file path to verify after the job completes.",
    )
    parser.add_argument(
        "--verify-value",
        help="Expected substring, JSON key, or regex depending on --verify-mode.",
    )
    parser.add_argument("goal", nargs="?")
    args = parser.parse_args()

    runtime = AgentRuntime(args.config, args.checkpoint, async_submit=args.async_submit)
    runtime.set_verification_rule(args.verify_mode, args.verify_target, args.verify_value)
    try:
        if args.monitor_job:
            print(f"Monitoring job {args.monitor_job} in the current process.")
            run_background_monitor(args.config, args.checkpoint, args.monitor_job)
            print(f"Monitoring finished for job {args.monitor_job}.")
            return
        if args.archive_latest:
            archive_dir = runtime.backfill_last_result_archive()
            if archive_dir:
                print(f"Archived latest job result to {archive_dir}.")
            else:
                print("No completed job result was available to archive.")
            return
        if args.confirm:
            should_resume = runtime.resume_confirmation(args.confirm == "yes")
            if should_resume:
                runtime.run_goal(runtime.snapshot.user_goal)
            return
        goal = args.goal or input("Goal> ").strip()
        runtime.run_goal(goal)
    finally:
        runtime.close()
