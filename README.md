# HPC-Agent

Bounded AI agent runtime for Slurm-based HPC job execution.

This project explores a stricter way to build LLM-powered agents for high-risk execution environments. Instead of allowing the model to freely generate and run commands, `HPC-Agent` places the agent inside a constrained runtime with explicit states, legal-action checks, checkpoint persistence, structured failure handling, and auditable job artifacts.

It is designed for scenarios where a natural-language task must be translated into a remote HPC workflow, then monitored, verified, and recovered when the environment pushes back.

## Why This Project

Most demo-style agents look good on a happy path but become unreliable once they face scheduler errors, runtime exceptions, missing dependencies, or ambiguous job outcomes. This project focuses on the engineering boundary:

- how to keep the agent controllable
- how to preserve execution evidence
- how to classify failure causes instead of blindly retrying
- how to resume from checkpoints rather than restart from scratch

## Highlights

- Explicit runtime state machine for `ENV_CHECK`, `ENV_PREP`, `WRITE_PYTHON`, `WRITE_SLURM`, `SUBMITTING`, `MONITORING`, and `VERIFYING`
- Action guard that blocks illegal operations in the current stage
- SSH/SFTP-based remote submission and result collection
- Structured failure classification for dependency issues, Python runtime errors, scheduler/resource failures, MPI/module errors, timeout, and OOM
- Checkpointed recovery flow that keeps the agent resumable and inspectable
- Built-in verification modes for post-job result checks
- Detached background monitor support for long-running tasks
- Result archival for both success and failure paths

## Architecture

The runtime is split into deterministic control logic and constrained model-generated steps.

- Deterministic stages handle environment probing, submission, monitoring, verification, checkpointing, and recovery routing.
- The model is mainly used in bounded content-generation stages such as rewriting Python or Slurm scripts.
- Recovery decisions are converted into the next valid stage instead of letting the model improvise global behavior.

This keeps the system closer to an execution engine with LLM-assisted generation, rather than a free-form autonomous agent.

## Repository Structure

- `app/`: core runtime, monitoring, persistence, recovery, and verification logic
- `tests/`: unit tests for state flow, monitoring, recovery routing, archival, and verification behavior
- `enhancements/`: scenario matrix, runbook, and helper tooling for replay-based testing
- `main.py`: command-line entrypoint

## Selected Engineering Concerns

- Preventing state drift between planning, script generation, submission, and repair
- Distinguishing false success from real success when scheduler output and stderr disagree
- Preserving scheduler-required resource directives during repair
- Making recovery behavior inspectable through checkpoints rather than hidden in prompt history
- Capturing enough execution context to support debugging after remote runs complete

## Getting Started

1. Create a virtual environment.
2. Install dependencies.
3. Copy `config.example.yaml` to `config.yaml`.
4. Fill in your own API and cluster connection settings.
5. Run the agent with a task goal.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item config.example.yaml config.yaml
python main.py "Write a Slurm Python job that computes a simple result and prints it"
```

## Example Commands

Run the test suite:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Run with output verification:

```powershell
python main.py --config config.yaml --checkpoint session.json --verify-mode stdout_contains --verify-value "500500" "Write a Python Slurm job to compute sum from 1 to 1000 and print 500500"
```

Prepare a replay scenario:

```powershell
python enhancements\tools\prepare_real_scenario.py missing_module --config config.yaml --checkpoint session-missing-module.json
python main.py --config config.yaml --checkpoint session-missing-module.json "real scenario: missing_module"
```

Run in async mode:

```powershell
python main.py --config config.yaml --checkpoint session-async.json --async "Run a long CPU job and archive the result"
```

## What Is Covered

The current repository includes tests and replay-oriented tooling around:

- state-machine transitions
- legal action enforcement
- scheduler monitoring
- false-success detection
- background monitor takeover
- result verification
- recovery routing and archival behavior

The `enhancements/` directory documents replay-based validation for representative failure scenarios. Public examples have been generalized and sanitized.

## Public Snapshot Notes

- Private credentials, session files, archived runs, and local environment artifacts are excluded.
- Cluster-specific identifiers in docs and examples have been replaced with placeholders.
- This repository is intended as a public project snapshot suitable for portfolio use.
