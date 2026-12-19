# Experiment Index

The repository contains many historical experiments. This index identifies the parts that are most useful for a public technical review.

## 1. Problem definition

- [`PROBLEM_UNDERSTANDING.md`](../PROBLEM_UNDERSTANDING.md) - domain framing, TVT, Typewell and inference constraints.
- [`DATA_LIMITS_ANALYSIS.md`](../DATA_LIMITS_ANALYSIS.md) - data limitations and observability assumptions.
- [`docs/differentiable_tvt_reconstruction_feasibility.md`](differentiable_tvt_reconstruction_feasibility.md) - feasibility and leakage checks for differentiable projection.

## 2. Interpretable baselines

- [`models/segment_typewell_particle_filter.py`](../models/segment_typewell_particle_filter.py) - sequential candidate generation.
- [`models/spatial_structural_kriging.py`](../models/spatial_structural_kriging.py) - spatial structural prior.
- [`experiments/audit_event_tvt_candidate_matching.py`](../experiments/audit_event_tvt_candidate_matching.py) - event-level GR/Typewell matching audit.
- [Fixed-shape projection baseline](../run_fixed_shape_projection_oof.py)
- [Invertible projection experiments](../run_invertible_projection_oof.py)

## 3. Learned matchers and denoisers

- [`models/contextual_typewell_matcher.py`](../models/contextual_typewell_matcher.py) - contextual matching model.
- [`models/global_pf_curve_ranker.py`](../models/global_pf_curve_ranker.py) - global ranking of complete PF curves.
- [`models/neural_signal_comparator.py`](../models/neural_signal_comparator.py) - learned signal comparison.
- [`models/canonical_signal_denoiser.py`](../models/canonical_signal_denoiser.py) - canonical signal reconstruction experiments.
- [`models/geology_informed_hiformer.py`](../models/geology_informed_hiformer.py) - HiFormer-derived geological encoder.

## 4. Synthetic data and controlled tests

- [`models/synthetic_typewell_scenarios.py`](../models/synthetic_typewell_scenarios.py) - trajectory and signal transformations.
- [`models/masked_canonical_typewell_denoiser.py`](../models/masked_canonical_typewell_denoiser.py) - masked signal reconstruction.
- [`KAGGLE_EVENT_MATCHING_TRAINING.md`](../KAGGLE_EVENT_MATCHING_TRAINING.md) - event-matching training notes.

## 5. Research conclusions and design notes

- [Structural modelling direction](../RESIDUAL_STRATIGRAPHIC_MODEL_ARCHITECTURE_20260621.md)
- [`GEOLOGIST_SEGMENT_MATCH_DESIGN.md`](../GEOLOGIST_SEGMENT_MATCH_DESIGN.md) - segment-level matching formulation.
- [`docs/global_pf_curve_ranker.md`](global_pf_curve_ranker.md) - global curve-ranking interface.
- [`ROADMAP_DIRECTIONS.md`](../ROADMAP_DIRECTIONS.md) - broader roadmap and open questions.

