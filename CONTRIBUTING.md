# Contributing

This repository is primarily a research workspace. Changes should remain reproducible and scientifically auditable.

## Pull request expectations

- Explain the hypothesis being tested.
- Identify the exact entry point and configuration.
- Report pooled and per-regime metrics.
- State whether future TVT, surfaces or other evaluation-only information enters the inference path.
- Include a smoke test or a focused regression test when changing reusable code.
- Do not commit datasets, checkpoints, credentials or generated output folders.

## Experiment naming

Prefer names that encode the method and purpose, for example:

```text
experiments/audit_event_tvt_candidate_matching.py
experiments/run_contextual_matcher_oof.py
experiments/ablate_kriging_prior_weight.py
```

Keep long run outputs outside the source tree or under an ignored `outputs/` directory, with a small Markdown report committed to `docs/` when the result is decision-relevant.
