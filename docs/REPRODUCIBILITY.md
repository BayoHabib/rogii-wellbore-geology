# Reproducibility Checklist

## Required for a reported result

- command line and configuration;
- random seed;
- data split and well count;
- whether the split is well-grouped and Typewell-grouped;
- pooled metrics;
- per-regime metrics;
- candidate recall and final selection error reported separately;
- generated figure or CSV linked from a short report;
- explicit statement of which variables are unavailable at inference.

## Local smoke command

```powershell
python experiments/audit_event_tvt_candidate_matching.py --max-wells 1 --out-dir outputs/event_matching_smoke
```

## Public-release rule

Do not publish raw competition data, credentials, private RunPod addresses, checkpoints or unreviewed output directories. Keep the experiment command and a small synthetic fixture or download instruction instead.

## Current gaps

- The repository still contains historical prototypes with overlapping interfaces.
- A clean package entry point has not yet replaced the experiment scripts.
- Strict Typewell-grouped OOF evaluation must be the default for learned comparisons.
- The license and author metadata still need to be selected before publication.
