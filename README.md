# ROGII Wellbore Geology

Research code for matching horizontal gamma-ray logs to vertical Typewell references and completing the geological TVT trajectory of a lateral well.

**Competition result:** Bronze Medalist in the ROGII Wellbore Geology Prediction competition.

This repository is a geoscience machine-learning laboratory built around a concrete problem: infer a plausible stratigraphic path from `GR_h`, a Typewell GR signal, the visible TVT anchor, and the well trajectory. The work combines signal processing, sequential inference, spatial statistics, particle filtering, and learned signal comparison.

## Why this project matters

The target is not a point-wise regression of TVT. A useful system must:

- preserve several plausible geological branches;
- compare the observed GR signal with Typewell projections;
- use the visible anchor without leaking future TVT information;
- complete a continuous path rather than switching candidates independently;
- expose uncertainty and failure cases for geological review.

## Current research direction

The most useful abstraction developed in the project is a two-level inference system:

1. **Candidate generation**: a particle filter or geometric baseline proposes complete TVT curves.
2. **Global curve scoring**: each proposed curve is projected through the Typewell and scored against the observed GR signal over the full prediction interval.

The repository also contains supporting lines of investigation:

- spatial and structural kriging as a soft prior;
- event and window-based GR/Typewell matching;
- differentiable stratigraphic projection;
- contextual and hierarchical neural matchers;
- synthetic Typewell-to-lateral transformations for controlled pre-training;
- out-of-fold audits by well regime and difficulty.

## A representative result

The figure below shows the intended diagnostic style: a cross-similarity matrix beside the observed horizontal GR and its Typewell projection. The stable case and the difficult drift case are shown together so that a visual result is not mistaken for a universal guarantee.

![GR/Typewell cross-similarity audit](gproj_vs_grh.png)

The full audit trail and the limitations of this projection are documented in [`docs/differentiable_tvt_reconstruction_feasibility.md`](docs/differentiable_tvt_reconstruction_feasibility.md).

## Repository map

```text
models/          Reusable models, datasets, particle filters and decoders
experiments/     Explicit experiment entry points and audits
docs/            Research notes, design decisions and experiment index
src/             Shared Python utilities
data/            Local/private data; excluded from public Git by default
outputs/         Generated reports, checkpoints and figures; excluded by default
run_logs/        Local execution logs; excluded by default
invertible_projection/
                 Small standalone projection experiments
tests/           Regression and smoke tests
```

## Reproducible smoke test

Create or activate a Python environment, then install the public dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The event-matching audit can be run on one local NPZ well:

```powershell
python experiments/audit_event_tvt_candidate_matching.py `
  --max-wells 1 `
  --out-dir outputs/event_matching_smoke
```

The same audit can use a structural kriging prior:

```powershell
python experiments/audit_event_tvt_candidate_matching.py `
  --max-wells 1 `
  --krig-weight 0.6 `
  --krig-scale-ft 20 `
  --out-dir outputs/event_matching_kriging_smoke
```

Results are written to `event_matches.csv`. The audit reports candidate recall, selected-path RMSE, sequence RMSE, and oracle rank. Metrics using true TVT are strictly evaluation-only and are never model inputs at inference.

## Scientific safeguards

This project treats leakage control as part of the model design:

- the visible TVT prefix is the only TVT information available to inference;
- future TVT is used only for offline evaluation or synthetic supervision;
- out-of-fold evaluation is preferred for model comparisons;
- per-well and per-regime results are kept alongside pooled metrics;
- candidate recall is separated from exact candidate selection;
- kriging is treated as a soft prior, not as a substitute for GR evidence.

## Selected technical entry points

- `models/segment_typewell_particle_filter.py` - segment-wise particle filtering;
- `models/global_pf_curve_ranker.py` - global scoring of complete candidate curves;
- `models/contextual_typewell_matcher.py` - contextual GR/Typewell matching;
- `models/spatial_structural_kriging.py` - structural spatial prior;
- `models/synthetic_typewell_scenarios.py` - controlled synthetic scenarios;
- `experiments/audit_event_tvt_candidate_matching.py` - interpretable event matching audit;
- `PROBLEM_UNDERSTANDING.md` - problem definition and assumptions;
- `docs/EXPERIMENT_INDEX.md` - curated map of the research record.

## Project status

This is an active research repository, not a production package. The main open issues are candidate discrimination at approximately one-foot resolution, robust global decoding for difficult wells, and validation on strict Typewell-grouped splits. The research history is intentionally retained, but only curated experiments and small reproducible examples should be promoted to the public portfolio surface.

## Data and outputs

The competition data, checkpoints, RunPod logs, large CSV files and generated output folders are local artifacts. They are ignored by Git by default. A public release should contain either a small anonymized example, a download script, or clear instructions for obtaining the data under its original license.

