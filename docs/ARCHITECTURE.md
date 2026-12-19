# Architecture Overview

The project is organized around an explicit inference pipeline rather than one opaque end-to-end predictor.

```text
horizontal well data + visible anchor
                 |
                 v
       candidate trajectory generator
       (PF / geometric baseline / kriging prior)
                 |
                 v
          TVT candidate curves
                 |
                 v
       Typewell projection on each curve
                 |
                 v
   GR signal matcher or learned comparator
                 |
                 v
        global curve selection / decoder
                 |
                 v
       completed TVT path + diagnostics
```

## Design principles

### Candidate generation is separate from candidate selection

The generator should maintain a diverse bank of physically plausible paths. A high candidate recall does not imply that the scorer can select the correct path, so both quantities are reported separately.

### GR is the observation, not the label at inference

The Typewell is projected through each candidate TVT path to produce a comparable GR signal. The scorer sees the observed GR and projected candidate GR. Future TVT is available only for offline evaluation or synthetic supervision.

### Kriging is a prior

Structural kriging supplies a soft preference toward an inter-well trend. It must not replace local GR evidence or hard-code the answer. The relative weight is therefore exposed and audited by regime.

### The path is selected globally

Independent point-wise decisions can jump between aliases. The preferred readout scores a complete curve, or uses a sequential decoder with explicit continuity and physical transition penalties.

## What to inspect first

1. `models/segment_typewell_particle_filter.py`
2. `models/global_pf_curve_ranker.py`
3. `models/spatial_structural_kriging.py`
4. `experiments/audit_event_tvt_candidate_matching.py`
5. `docs/EXPERIMENT_INDEX.md`

This ordering makes the reasoning inspectable before introducing a larger learned model.
