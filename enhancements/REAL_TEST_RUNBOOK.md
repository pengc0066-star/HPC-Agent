# Real Test Runbook

This file is a public-safe runbook for replay-based validation.

## Goal

Validate that the bounded runtime can:

- submit a remote job
- monitor scheduler state
- collect stdout and stderr
- classify failure causes
- route the agent into the next recovery stage
- preserve enough evidence for later debugging

## Representative Scenarios

- `happy_path`
- `missing_module`
- `python_runtime`
- `invalid_partition`
- `mpi_runtime`
- `timeout`
- `oom`

## Example Flow

Prepare a scenario:

```powershell
python enhancements\tools\prepare_real_scenario.py missing_module --config config.yaml --checkpoint session-missing-module.json
```

Run the agent on the prepared checkpoint:

```powershell
python main.py --config config.yaml --checkpoint session-missing-module.json "real scenario: missing_module"
```

Inspect the checkpoint summary:

```powershell
python enhancements\tools\checkpoint_summary.py session-missing-module.json
```

## Suggested Validation Points

- The checkpoint reflects the expected next recovery stage.
- Diagnostics contain enough information to explain the failure.
- Illegal repair actions are blocked when they violate runtime constraints.
- Success and failure paths can both be archived and reviewed.

## Public Snapshot Note

The original private workspace included environment-specific examples and replay records. Those have been intentionally generalized here to keep the public repository safe to share.
