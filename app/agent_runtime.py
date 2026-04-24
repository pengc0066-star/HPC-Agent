from __future__ import annotations

import posixpath
from pathlib import Path

from .agent_policy import AgentPolicy
from .background_monitor import is_process_alive, start_background_monitor
from .brain import LLMBrain
from .command_executor import ActionExecutor
from .config import load_config
from .deterministic_actions import (
    build_complete_env_prep_action,
    build_env_check_action,
    build_submit_action,
)
from .failure_classifier import classify_submission_failure
from .hpc_client import HPCClient
from .job_monitor import JobMonitor
from .models import ActionProposal, ActionType, RunState
from .persistence import JsonSessionStore
from .prompt_builder import build_agent_prompt
from .repair_planner import RepairPlanner
from .result_store import ResultStore
from .result_verifier import ResultVerifier
from .state_machine import StateMachine
from .world_state import WorldState


class AgentRuntime:
    def __init__(self, config_path: str, checkpoint_path: str, async_submit: bool | None = None):
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.config = load_config(config_path)
        self.store = JsonSessionStore(checkpoint_path)
        self.snapshot = self.store.load()
        self.state_machine = StateMachine(self.snapshot)
        self.client = None
        self.brain = None
        self.executor = ActionExecutor()
        self.monitor = None
        self.policy = AgentPolicy()
        self.repair_planner = RepairPlanner()
        self.result_store = ResultStore(Path(checkpoint_path).parent / "runs")
        self.result_verifier = ResultVerifier()
        self.async_submit = self.config.settings.async_submit if async_submit is None else async_submit
        self._verification_rule: dict[str, str] = {}

    def set_verification_rule(
        self,
        mode: str | None = None,
        target: str | None = None,
        value: str | None = None,
    ) -> None:
        self._verification_rule = {}
        if mode:
            self._verification_rule["verification_mode"] = mode
        if target:
            self._verification_rule["verification_target"] = target
        if value:
            if mode == "json_key":
                self._verification_rule["verification_expected_json_key"] = value
            else:
                self._verification_rule["verification_expected_substring"] = value

    def run_goal(self, user_goal: str) -> None:
        if self.snapshot.current_state == RunState.FINISHED and self.snapshot.job_id and not self.snapshot.last_archive_dir:
            self.backfill_last_result_archive()
        if self.snapshot.user_goal != user_goal or self.snapshot.current_state == RunState.FINISHED:
            self.state_machine.reset_for_goal(user_goal)
        elif self.snapshot.current_state == RunState.ENV_CHECK and self.snapshot.notes:
            self.snapshot.notes = []
            self.snapshot.invalid_action_count = 0
        self.snapshot.user_goal = user_goal
        self._apply_runtime_overrides()
        self.store.save(self.snapshot)
        self._ensure_runtime_services()
        self.client.connect()

        for _ in range(self.config.settings.max_iterations):
            if self.snapshot.current_state == RunState.AWAITING_CONFIRMATION:
                print(self.snapshot.pending_confirmation_message or "Confirmation required.")
                break
            if self.snapshot.current_state == RunState.MONITORING and self.snapshot.job_id:
                should_stop = self._resume_monitoring()
                self.store.save(self.snapshot)
                if should_stop:
                    break
                continue

            world = self.observe()
            legal_actions = self.policy.legal_actions(self.snapshot, world)
            proposal = self.plan(world, legal_actions)
            issues = self.policy.validate_against_legal_actions(proposal, legal_actions)
            if not issues:
                from .action_guard import validate_proposal

                issues = validate_proposal(self.snapshot, proposal)
            if issues:
                self._record_invalid_action(issues)
                self.store.save(self.snapshot)
                print("\n".join(issues))
                if self.snapshot.invalid_action_count >= 3:
                    print("Agent produced invalid actions repeatedly; stopping for operator review.")
                    break
                continue

            should_stop = self.act_and_reflect(proposal)
            self.store.save(self.snapshot)
            if should_stop:
                break

    def observe(self) -> WorldState:
        files_listing = self._collect_files()
        partitions = self._collect_partitions()
        mpi_modules = self._collect_mpi_modules()
        return WorldState.from_snapshot(
            self.snapshot,
            files_listing=files_listing,
            partitions=partitions,
            mpi_modules=mpi_modules,
        )

    def plan(self, world: WorldState, legal_actions) -> ActionProposal:
        deterministic_type = self.policy.deterministic_action_type(self.snapshot, world)
        if deterministic_type == ActionType.PROBE_ENV:
            return build_env_check_action()
        if deterministic_type == ActionType.COMPLETE_ENV_PREP:
            return build_complete_env_prep_action()
        if deterministic_type == ActionType.SUBMIT_JOB:
            return build_submit_action()

        if self.snapshot.current_state == RunState.ENV_PREP and self.snapshot.observations.get("missing_modules"):
            modules = self.snapshot.observations["missing_modules"].replace(",", " ").split()
            return ActionProposal(
                action_type=ActionType.INSTALL_DEP,
                rationale="Install missing Python modules identified by runtime diagnostics.",
                command="conda run -n base python -m pip install " + " ".join(modules),
            )

        prompt = build_agent_prompt(self.snapshot, world, legal_actions)
        self._ensure_runtime_services()
        return self.brain.propose_action(prompt)

    def act_and_reflect(self, proposal: ActionProposal) -> bool:
        result = self.executor.execute(self.client, self.snapshot, proposal)
        if result.requires_confirmation:
            command = proposal.command or proposal.metadata.get("command", "")
            self.state_machine.require_confirmation(
                result.confirmation_message or "Confirmation required.",
                command,
                self.snapshot.current_state,
            )
            print(self.snapshot.pending_confirmation_message)
            return True

        if proposal.action_type == ActionType.SUBMIT_JOB:
            return self._reflect_submission(result)

        if not result.success:
            archive_dir = self._record_execution_failure(result.stderr or result.stdout or "Execution failed.")
            self.snapshot.last_archive_dir = archive_dir
            if proposal.action_type == ActionType.INSTALL_DEP:
                self.snapshot.current_state = RunState.AWAITING_CONFIRMATION
                self.snapshot.pending_resume_state = RunState.ENV_PREP
                self.snapshot.pending_confirmation_message = (
                    "Dependency repair failed. Review the missing package or cluster package index before retrying."
                )
                self.snapshot.pending_confirmation_command = ""
            print(result.stderr or result.stdout)
            return False

        self._reflect_success(proposal, result)
        return self.snapshot.current_state == RunState.FINISHED

    def resume_confirmation(self, approved: bool) -> bool:
        if self.snapshot.current_state != RunState.AWAITING_CONFIRMATION:
            print("No pending confirmation.")
            return False

        message = self.snapshot.pending_confirmation_message or "Confirmation required."
        command = self.snapshot.pending_confirmation_command or ""

        if not approved:
            self.snapshot.notes.append(f"User rejected confirmation request: {message}")
            self.state_machine.clear_confirmation()
            self.store.save(self.snapshot)
            print("Confirmation rejected. Pending destructive action was cancelled.")
            return bool(self.snapshot.user_goal)

        if not command.strip():
            self.snapshot.notes.append("Confirmation approved, but no command was stored.")
            self.state_machine.clear_confirmation()
            self.store.save(self.snapshot)
            print("Confirmation approved, but there was no pending command to execute.")
            return bool(self.snapshot.user_goal)

        result = self.client.execute(f"cd {self.snapshot.remote_cwd} && {command}")
        self.snapshot.notes.append(f"Confirmed command executed: {command} (exit={result.exit_code})")
        self.state_machine.clear_confirmation()
        self.store.save(self.snapshot)
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        if result.exit_code != 0 and not result.stderr and not result.stdout:
            print(f"Confirmed command exited with code {result.exit_code}.")
        return bool(self.snapshot.user_goal)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()

    def backfill_last_result_archive(self) -> str | None:
        if self.snapshot.last_archive_dir and Path(self.snapshot.last_archive_dir).exists():
            return self.snapshot.last_archive_dir
        if self.snapshot.current_state == RunState.FINISHED:
            archive_dir = self.result_store.archive_checkpoint_backfill(
                self.snapshot,
                reason="Backfilled from checkpoint without re-querying the scheduler.",
            )
            if archive_dir:
                self.snapshot.last_archive_dir = archive_dir
                self.store.save(self.snapshot)
                return archive_dir
        if not self.snapshot.job_id:
            return None
        self._ensure_runtime_services()
        self.client.connect()
        job_result = self.monitor.wait_for_completion(self.client, self.snapshot.job_id, self.snapshot.user_goal)
        self._finalize_job_result(job_result)
        self.store.save(self.snapshot)
        return self.snapshot.last_archive_dir

    def _reflect_success(self, proposal: ActionProposal, result) -> None:
        self.snapshot.last_error = None
        if proposal.action_type == ActionType.PROBE_ENV:
            self.snapshot.observations["env_probe"] = self._compact(result.stdout)
            self.state_machine.mark_env_checked()
        elif proposal.action_type in {ActionType.INSTALL_DEP, ActionType.COMPLETE_ENV_PREP}:
            self.repair_planner.clear_recovery(self.snapshot)
            self.state_machine.mark_env_prepared()
        elif proposal.action_type == ActionType.WRITE_PYTHON and result.written_path:
            self.snapshot.remote_cwd = posixpath.dirname(result.written_path)
            self.state_machine.mark_python_written(result.written_path)
        elif proposal.action_type == ActionType.WRITE_SLURM and result.written_path:
            self.snapshot.remote_cwd = posixpath.dirname(result.written_path)
            self.state_machine.mark_slurm_written(result.written_path)
        elif proposal.action_type == ActionType.VERIFY_RESULT:
            self.state_machine.mark_verified(result.stdout or "Result verified.")
        elif proposal.action_type == ActionType.FINISH:
            self.state_machine.mark_verified("Finished by agent.")

    def _reflect_submission(self, result) -> bool:
        if result.success and result.job_id:
            self.state_machine.mark_job_submitted(result.job_id)
            self.snapshot.notes.append(f"Submitted batch job {result.job_id}.")
            if self.async_submit:
                try:
                    handle = start_background_monitor(self.config_path, self.checkpoint_path, result.job_id)
                    self.snapshot.monitor_pid = handle.pid
                    self.snapshot.monitor_command = " ".join(handle.command)
                    self.snapshot.notes.append(
                        f"Background monitor started for job {result.job_id} (pid={handle.pid})."
                    )
                    print(f"Submitted batch job {result.job_id}. Background monitor pid={handle.pid}.")
                    return True
                except Exception as exc:
                    self.snapshot.monitor_pid = None
                    self.snapshot.monitor_command = None
                    self.snapshot.notes.append(
                        f"Background monitor launch failed: {exc}. Falling back to inline monitoring."
                    )
            return self._monitor_current_job(result.job_id)

        failure_text = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
        if not failure_text:
            failure_text = "Submission failed without diagnostic output."
        decision = classify_submission_failure(result.stdout, result.stderr, failure_text)
        self.snapshot.last_error = failure_text
        self.snapshot.notes.append(failure_text)
        self.repair_planner.apply_recovery(self.snapshot, decision)
        self.state_machine.recover(decision)
        if self.snapshot.observations.get("stop_after_recovery") == "true":
            self.snapshot.current_state = RunState.AWAITING_CONFIRMATION
            self.snapshot.pending_resume_state = decision.next_state
            self.snapshot.pending_confirmation_message = (
                "Real scenario recovery classified. Review checkpoint and archive before continuing."
            )
            self.snapshot.pending_confirmation_command = ""
        archive_dir = self.result_store.archive_runtime_failure(
            self.snapshot,
            title="submission_failure",
            content=failure_text,
        )
        self.snapshot.last_archive_dir = archive_dir
        print(failure_text)
        return False

    def _record_execution_failure(self, message: str) -> str:
        self.snapshot.last_error = message
        self.snapshot.notes.append(message)
        return self.result_store.archive_runtime_failure(
            self.snapshot,
            title="runtime_failure",
            content=message,
        )

    def _record_invalid_action(self, issues: list[str]) -> None:
        self.snapshot.invalid_action_count += 1
        summary = "; ".join(issues)
        self.snapshot.last_error = summary
        if not self.snapshot.notes or self.snapshot.notes[-1] != summary:
            self.snapshot.notes.append(summary)

    def _resume_monitoring(self) -> bool:
        assert self.snapshot.job_id is not None
        if self.snapshot.monitor_pid:
            if is_process_alive(self.snapshot.monitor_pid):
                print(
                    f"Job {self.snapshot.job_id} is already being monitored in background "
                    f"(pid={self.snapshot.monitor_pid})."
                )
                return True
            stale_pid = self.snapshot.monitor_pid
            self.snapshot.monitor_pid = None
            self.snapshot.monitor_command = None
            self.snapshot.notes.append(
                f"Background monitor pid={stale_pid} is no longer running. Taking over monitoring in the agent."
            )
            print(
                f"Background monitor pid={stale_pid} is stale. "
                f"Agent is resuming monitoring for job {self.snapshot.job_id}."
            )
        return self._monitor_current_job(self.snapshot.job_id)

    def _monitor_current_job(self, job_id: str) -> bool:
        job_result = self.monitor.wait_for_completion(self.client, job_id, self.snapshot.user_goal)
        self._finalize_job_result(job_result)
        print(job_result.summary)
        return self.snapshot.current_state == RunState.FINISHED

    def _finalize_job_result(self, job_result) -> None:
        self.snapshot.monitor_pid = None
        self.snapshot.monitor_command = None
        self.snapshot.last_job_summary = job_result.summary
        if not self.snapshot.notes or self.snapshot.notes[-1] != job_result.summary:
            self.snapshot.notes.append(job_result.summary)
        archive_dir = self.result_store.archive_job_result(self.snapshot, job_result, self.client)
        job_result.archived_dir = archive_dir
        self.snapshot.last_archive_dir = archive_dir
        if job_result.success:
            verification_outcome = self.result_verifier.verify(self.client, self.snapshot, job_result)
            self.snapshot.observations["last_verification_summary"] = verification_outcome.summary
            if verification_outcome.command:
                self.snapshot.observations["last_verification_command"] = verification_outcome.command
            if not self.snapshot.notes or self.snapshot.notes[-1] != verification_outcome.summary:
                self.snapshot.notes.append(verification_outcome.summary)
            if not verification_outcome.success:
                from .models import RecoveryDecision

                decision = RecoveryDecision(
                    next_state=RunState.WRITE_PYTHON,
                    reason="verification_failed",
                    summary=verification_outcome.summary,
                )
                self.repair_planner.apply_recovery(self.snapshot, decision)
                self.state_machine.recover(decision)
                return
            self.repair_planner.clear_recovery(self.snapshot)
            self.snapshot.last_error = None
            if self.snapshot.current_state != RunState.FINISHED:
                self.state_machine.mark_job_completed()
                self.state_machine.mark_verified(job_result.summary)
            return

        assert job_result.recovery is not None
        self.repair_planner.apply_recovery(self.snapshot, job_result.recovery)
        self.state_machine.recover(job_result.recovery)
        if self.snapshot.observations.get("stop_after_recovery") == "true":
            self.snapshot.current_state = RunState.AWAITING_CONFIRMATION
            self.snapshot.pending_resume_state = job_result.recovery.next_state
            self.snapshot.pending_confirmation_message = (
                "Real scenario recovery classified. Review checkpoint and archive before continuing."
            )
            self.snapshot.pending_confirmation_command = ""

    def _collect_files(self) -> str:
        self._ensure_runtime_services()
        result = self.client.execute(f"cd {self.snapshot.remote_cwd} && ls -F")
        return result.stdout or result.stderr

    def _collect_partitions(self) -> str:
        if self.snapshot.current_state not in {RunState.WRITE_SLURM, RunState.SUBMITTING}:
            return ""
        self._ensure_runtime_services()
        result = self.client.execute("sinfo -h -o '%P %a %l %D %t %G'")
        return result.stdout or result.stderr

    def _collect_mpi_modules(self) -> str:
        if "mpi" not in self.snapshot.user_goal.lower() and self.snapshot.current_state not in {
            RunState.WRITE_SLURM,
            RunState.SUBMITTING,
        }:
            return ""
        self._ensure_runtime_services()
        result = self.client.execute(
            "source /etc/profile >/dev/null 2>&1; module -t avail 2>&1 | grep -Ei 'mpi|openmpi|mpich|hpcx' | head -n 80"
        )
        return result.stdout or result.stderr

    def _compact(self, text: str, limit: int = 800) -> str:
        return (text or "").strip()[:limit]

    def _ensure_runtime_services(self) -> None:
        if self.client is None:
            self.client = HPCClient(self.config.hpc)
        if self.brain is None:
            self.brain = LLMBrain(self.config.api)
        if self.monitor is None:
            self.monitor = JobMonitor(
                polling_interval=self.config.settings.polling_interval,
                log_tail_lines=self.config.settings.log_tail_lines,
            )

    def _apply_runtime_overrides(self) -> None:
        if not self._verification_rule:
            return
        for key in (
            "verification_mode",
            "verification_target",
            "verification_expected_substring",
            "verification_expected_json_key",
        ):
            self.snapshot.observations.pop(key, None)
        self.snapshot.observations.update(self._verification_rule)
