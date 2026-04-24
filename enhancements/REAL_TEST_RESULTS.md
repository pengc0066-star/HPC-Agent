# Real Test Results

This public snapshot keeps a sanitized summary instead of raw run records.

## Summary

Replay-oriented validation has been exercised around representative scenarios such as:

- happy path execution
- missing Python dependency
- Python runtime failure
- invalid scheduler partition
- MPI or module environment failure
- timeout
- out-of-memory style failure

## Why The Raw Logs Are Omitted

The original working repository included cluster-specific run metadata such as:

- scheduler job IDs
- concrete archive directories
- execution dates
- environment-specific resource directives

Those details are intentionally removed from the public version to avoid exposing personal or cluster-specific information.

## Public-Safe Takeaway

The important engineering point is not a specific job ID or cluster name. It is that the runtime was exercised against multiple failure categories, and the project includes the code paths, scenario preparation tooling, and test coverage needed to reason about recovery behavior.
