# Residual Stratigraphic Model Architecture - 2026-06-21

## 1. Core Reframe

The target should not be treated as a direct pointwise regression:

```text
features_i -> TVT_i
```

The data show a strong deterministic geometric component:

```text
TVT = s - Z
s = TVT + Z
```

and empirically:

```text
dTVT/dMD ~= -dZ/dMD
```

So `Z` carries the main trajectory skeleton. The remaining hard part is the
structural/stratigraphic residual:

```text
s(X,Y,structure)
```

Operational prediction should therefore be residual, but the deterministic base
must be chosen empirically:

```text
candidate physical skeleton:
  TVT_anchor - (Z_i - Z_anchor)

observed best deterministic base:
  TVT_anchor_hold
```

Stage A showed that the direct `-Z` skeleton is not a good standalone TVT
predictor on hidden laterals, because geosteering often keeps TVT nearly stable.
So the current residual experiments use:

```text
TVT_hat_i = TVT_anchor + residual_hat_i
```

`s = TVT + Z` remains important as a structural latent variable / constraint,
but not as a direct linear extrapolation target.

## 2. Interpretation

`Z` describes the physical well trajectory:

```text
build section
landing
horizontal lateral
up/down corrections
```

`s = TVT + Z` describes the structural datum compatible with the stratigraphic
position:

```text
TVT_particle + Z_observed ~= s_hat(X,Y)
```

Thus `s` can be interpreted as a geological constraint on `Z`:

```text
Z = s(X,Y,structure) - TVT
```

For a proposed TVT path, the well path must be compatible with a plausible
structural surface.

## 3. Lessons From Diagnostics

### 3.1 Z Is Highly Informative

Derivative audit:

```text
RMSE(dTVT/dMD, -dZ/dMD) ~= 0.0646
median Pearson corr ~= 0.993
```

So the model should preserve this deterministic skeleton.

### 3.2 The Residual `s` Explains Difficulty

By regime:

```text
                  easy      mid      hard
s_visible_std     16.29    16.41    16.34
s_tail_std         2.90     3.15     3.12
s_eval_std        44.18    48.43    51.96
shift_tail_eval   43.47    64.53    81.99
ds/dMD std         0.012    0.015    0.018
d2s/dMD2 std       0.00020  0.00024  0.00028
```

The visible section does not clearly distinguish hard wells. The hard behavior
appears mainly in the hidden/eval interval:

```text
larger hidden drift of s
larger ds/dMD variability
larger curvature of s
```

### 3.3 Direct `s` Extrapolation Is Not A Final Predictor

`s` contains a real structural signal:

```text
corr(tail slope of s, hidden slope of s) ~= 0.92
corr(predicted shift of s, true shift of s) ~= 0.94
```

But direct linear extrapolation of `s` is worse than a simple TVT hold:

```text
tail=320

regime      TVT constant   TVT linear   s linear -> TVT
easy              13.96        76.07          39.82
mid               18.97        73.37          41.61
hard              33.75        82.63          58.54
all               17.78        75.61          41.96
```

Conclusion:

```text
s is a structural diagnostic / prior,
not a direct replacement for the TVT path estimator.
```

## 4. Proposed Architecture

### 4.1 Deterministic Base

Use the last visible TVT anchor:

```text
r = last index where TVT_input is known

TVT_base_i = TVT_input_r - (Z_i - Z_r)
```

Equivalent:

```text
s_base_i = TVT_input_r + Z_r
TVT_base_i = s_base_i - Z_i
```

This captures the first-order vertical trajectory.

### 4.2 Residual Target

Train the model on:

```text
delta_s_i = TVT_i - TVT_base_i
```

which is equivalent to:

```text
delta_s_i = (TVT_i + Z_i) - (TVT_input_r + Z_r)
```

Output:

```text
delta_s_hat_i
sigma_s_i
```

Final prediction:

```text
TVT_hat_i = TVT_base_i + delta_s_hat_i
```

### 4.3 Trajectory Encoder

Inputs:

```text
MD
distance_from_anchor
X, Y
delta_X, delta_Y
Z
dZ/dMD
d2Z/dMD2
inclination proxy
horizontal curvilinear distance
TVT_input mask
s_visible = TVT_input + Z where visible
```

Candidate sequence encoders:

```text
BiGRU
TCN
light Transformer
state-space / 1D convolution
```

The encoder should not predict TVT directly. It predicts the residual dynamics:

```text
delta_s
d(delta_s)/dMD
uncertainty
```

### 4.4 GR / Typewell Matcher

GR should provide stratigraphic evidence, not full TVT alone.

Inputs:

```text
GR_horizontal
GR_typewell(TVT)
typewell Geology
```

Features:

```text
pointwise GR likelihood
windowed correlation
shape likelihood
candidate TVT peaks
candidate entropy / aliasing score
formation probability q_i(g)
boundary probability b_i
GR change-point score
motif repetition score
```

Role:

```text
detect lithology / formation / boundaries
modulate residual corrections
prevent unsupported jumps
```

### 4.5 Formation / Boundary Head

Auxiliary targets from train:

```text
formation interval containing Z
relative position r in interval
boundary crossing indicator
```

Predictions:

```text
q_i(g) = P(formation = g)
b_i = P(boundary crossing near i)
u_i = relative position inside likely interval
```

This gives the model explicit knowledge of:

```text
which layer
near top or bottom
transition likely or not
```

### 4.6 Residual Correction Head

The correction should be controlled:

```text
delta_s_raw_i = f(trajectory_state, GR_state, formation_state)
```

Then apply a confidence/amplitude control:

```text
delta_s_final_i = a_i * delta_s_raw_i
```

where:

```text
a_i in [0, 1]
```

is not a crude easy/hard gate. It is a local correction confidence based on:

```text
GR entropy
candidate dispersion
tail slope stability
distance from anchor
Z curvature
formation/boundary confidence
regional support quality
```

### 4.7 Optional Regional Structural Prior

TIN / kriging / implicit field should not be primary at first. It can provide:

```text
delta_s_struct_i
sigma_struct_i
support_distance_i
neighbor_density_i
surface_disagreement_i
thin_layer_risk_i
```

Use as:

```text
feature
soft prior
uncertainty signal
candidate generator
```

Example loss term:

```text
L_struct = ((delta_s_hat - delta_s_struct) / sigma_struct)^2
```

weighted down when support is poor.

## 5. Loss Design

Primary:

```text
L_TVT = RMSE(TVT_hat, TVT_true)
```

Residual:

```text
L_delta = Huber(delta_s_hat, delta_s_true)
```

Smoothness:

```text
L_smooth = || d(delta_s_hat)/dMD || or || d2(delta_s_hat)/dMD2 ||
```

Formation:

```text
L_form = CE(q_i(g), g_true)
```

Boundary:

```text
L_boundary = BCE(b_i, boundary_true)
```

Uncertainty:

```text
L_uncertainty = Gaussian NLL(delta_s_true | delta_s_hat, sigma_s)
```

Total:

```text
L =
  L_TVT
  + lambda_delta * L_delta
  + lambda_smooth * L_smooth
  + lambda_form * L_form
  + lambda_boundary * L_boundary
  + lambda_uncertainty * L_uncertainty
```

## 6. Implementation Roadmap

### Stage A - Deterministic Baselines

Implement and freeze:

```text
TVT_base = TVT_anchor - (Z - Z_anchor)
TVT_tail_const
TVT_tail_slope
delta_s_tail diagnostics
```

Goal:

```text
know exactly what residual remains after Z skeleton
```

#### Stage A Experimental Protocol

Stage A is not a modeling step yet. It is a measurement step.

We want to answer:

```text
how much of TVT is explained by trajectory geometry alone?
what residual remains after the Z skeleton?
is the residual mostly level, slope, curvature, or boundary-driven?
does the residual differ by easy/mid/hard regime?
```

Visible/hidden split:

```text
visible = TVT_input is known
hidden  = TVT_input is missing and TVT is available
anchor  = last visible row
```

Core deterministic predictions:

```text
1. TVT_anchor_hold
   TVT_hat_i = TVT_anchor

2. TVT_z_skeleton
   TVT_hat_i = TVT_anchor - (Z_i - Z_anchor)

3. TVT_linear_tail
   fit TVT_input ~ MD on the visible tail, extrapolate hidden

4. s_anchor_hold
   s_anchor = TVT_anchor + Z_anchor
   TVT_hat_i = s_anchor - Z_i
   (same as TVT_z_skeleton)

5. s_linear_tail
   fit s_visible = TVT_input + Z ~ MD on visible tail
   TVT_hat_i = s_hat_i - Z_i
```

Residual targets to save:

```text
delta_s_true_i = TVT_i - TVT_z_skeleton_i
               = (TVT_i + Z_i) - (TVT_anchor + Z_anchor)

delta_tvt_hold_i = TVT_i - TVT_anchor

ds_true/dMD
d2s_true/dMD2
```

Metrics:

```text
RMSE(TVT_hat, TVT_true)
MAE(TVT_hat, TVT_true)
bias
residual std
drift at toe
RMSE by distance-from-anchor bins
RMSE by regime: easy / mid / hard
RMSE by formation interval if surfaces available
```

Diagnostics:

```text
correlation(dTVT/dMD, -dZ/dMD)
distribution of delta_s_true
tail slope of s vs hidden slope of s
tail slope stability over several tail lengths
curvature of hidden s
cases where TVT_anchor_hold beats TVT_z_skeleton
cases where s_linear_tail over-corrects
```

Expected interpretation:

```text
If TVT_z_skeleton beats TVT_anchor_hold:
  Z geometry should be the primary base.

If TVT_anchor_hold beats TVT_z_skeleton:
  lateral TVT is locally stable and Z geometry over-corrects.

If s_linear_tail beats both:
  residual structural drift is predictable from visible tail slope.

If s_linear_tail fails on hard:
  hidden residual curvature/boundary effects dominate.
```

Artifacts:

```text
outputs/stageA_deterministic_baselines/
  per_well_metrics.csv
  per_point_residuals.csv
  summary_by_regime.csv
  summary_by_distance_bin.csv
  summary_by_interval.csv
```

Decision after Stage A:

```text
Choose the deterministic base for Stage B.
Define the exact residual target for the sequence model.
Decide whether the model should predict:
  delta_s level,
  delta_s slope,
  or a bounded correction around TVT_anchor_hold / TVT_z_skeleton.
```

#### Stage A Result - Tail 320

Command:

```text
.venv_gpu/Scripts/python.exe -u stageA_deterministic_baselines.py --tail-points 320 --output-dir outputs/stageA_deterministic_baselines_tail320
```

Summary:

```text
group       n       wells  TVT_anchor_hold  TVT_z_skeleton  TVT_linear_tail  s_linear_tail
easy    2193890      455           12.55          102.01          113.74          39.82
mid     1304247      262           16.61          112.53          115.91          41.61
hard     253148       49           28.46          130.05          284.75          58.54
all     3751285      766           15.58          107.84          133.07          41.96
```

This is a major correction to the initial intuition.

Although:

```text
dTVT/dMD ~= -dZ/dMD
```

locally, the hidden interval behaves operationally as a stable TVT lateral in
this train split. Using the last visible TVT as a constant baseline is far
stronger than propagating the full `-Z` skeleton:

```text
TVT_anchor_hold all ~= 15.6
TVT_z_skeleton all ~= 107.8
```

The Z skeleton only beats TVT hold for about:

```text
0.5% of wells overall
```

Interpretation:

```text
the drill path is already geosteered to keep TVT approximately stable;
Z contains local derivative information, but applying it naively over the hidden
interval over-corrects;
the deterministic base for Stage B should be TVT_anchor_hold, not TVT_z_skeleton.
```

Revised residual target for Stage B:

```text
residual_i = TVT_i - TVT_anchor
```

with auxiliary diagnostics:

```text
delta_s_i = (TVT_i + Z_i) - (TVT_anchor + Z_anchor)
```

`delta_s` remains useful as a structural diagnostic, but not as the primary
base path.

### Stage B - Residual Sequence Model

Train:

```text
trajectory-only encoder -> delta_s
```

No GR first. This isolates how much the trajectory alone explains.

#### Stage B0 - Trajectory-Only Tabular Residual Baseline

Before training a neural sequence model, run a leak-free tabular residual
baseline.

Reason:

```text
If trajectory-only tabular features cannot beat TVT_anchor_hold,
then a larger sequence model may only memorize noise or need GR/formation input.
```

Target:

```text
residual_i = TVT_i - TVT_anchor
```

Base:

```text
TVT_hat_i = TVT_anchor + residual_hat_i
```

Features must be inference-safe and trajectory-only:

```text
distance_from_anchor
MD span / normalized MD
Z - Z_anchor
dZ/dMD
d2Z/dMD2
X, Y
X - X_anchor
Y - Y_anchor
horizontal distance from anchor
tail visible TVT slope
tail visible TVT std
tail visible s slope
tail visible s std
visible span
```

Strict protocol:

```text
GroupKFold by well
no surfaces
no GR
no hidden TVT-derived features except target
visible summary features use only TVT_input and observed trajectory
```

Model:

```text
HistGradientBoostingRegressor
```

This is not the final architecture. It is a controlled answer to:

```text
does trajectory geometry alone carry learnable residual information beyond
TVT_anchor_hold?
```

#### Stage B0 Result - HGB trajectory only

Command:

```text
.venv_gpu/Scripts/python.exe -u stageB0_trajectory_residual_hgb.py --eval-stride 5 --folds 5 --max-iter 250 --learning-rate 0.04 --l2 0.02 --max-leaf-nodes 31 --output-dir outputs/stageB0_trajectory_residual_hgb_stride5
```

OOF by well:

```text
regime      anchor_hold    HGB_residual
easy              12.55          11.99
mid               16.61          15.88
hard              28.45          27.60
all               15.58          14.94
```

Per-well behavior:

```text
fraction improved:
  easy ~= 56.5%
  mid  ~= 55.0%
  hard ~= 55.1%

median gain:
  easy ~= 0.67 ft
  mid  ~= 0.44 ft
  hard ~= 0.30 ft
```

Interpretation:

```text
trajectory-only residual signal exists,
but it is weak and unstable.
```

The model can learn a small correction beyond anchor hold, but many wells are
harmed when it predicts the wrong sign of the residual. This means Stage B0 is
not deployable as a direct replacement.

Important failure mode:

```text
true residual mean and predicted residual mean can have opposite signs.
```

Examples of severe harm:

```text
efe96181 hard: true mean residual -27 ft, predicted +15 ft
ab18d3fc mid: true mean residual -12 ft, predicted +15 ft
a056d01e easy: true mean residual ~0 ft, predicted +19 ft
```

Examples of strong help:

```text
fb03ae90 hard: anchor 42.9 -> HGB 18.6
9a95e33f mid:  anchor 32.3 -> HGB 13.9
15e154a1 easy: anchor 23.2 -> HGB 6.0
```

Decision:

```text
keep TVT_anchor_hold as base;
use trajectory residual model only as a candidate/correction signal;
next step must estimate correction reliability or add GR/typewell evidence to
resolve residual sign.
```

#### Delta-Z Sign Constraint Test

Hypothesis:

```text
use delta_Z = Z_i - Z_anchor to constrain correction sign
```

Tested variants on Stage B0 OOF predictions:

```text
free HGB residual
abs(HGB residual) * sign(delta_Z)
abs(HGB residual) * sign(-delta_Z)
hard: sign(delta_Z), easy/mid: sign(-delta_Z)
```

Command:

```text
.venv_gpu/Scripts/python.exe -u stageB0_delta_z_sign_constrained.py --input outputs/stageB0_trajectory_residual_hgb_stride5/oof_point_predictions.csv --output-dir outputs/stageB0_delta_z_sign_constrained
```

Result:

```text
regime      anchor     free_HGB   sign(delta_Z)  sign(-delta_Z)  regime_heuristic
easy         12.55        11.99          15.19          13.28             13.28
mid          16.61        15.88          19.35          16.99             16.99
hard         28.45        27.60          29.24          29.89             29.24
all          15.58        14.94          17.97          16.24             16.16
```

Per-well behavior:

```text
hard improved fraction:
  free HGB       ~= 55%
  sign(delta_Z) ~= 65%

easy/mid are harmed by sign constraints.
```

Conclusion:

```text
delta_Z carries sign information for hard-like cases,
but it is not a global correction sign rule.
```

Use it as a diagnostic / feature for a later confidence model, not as a hard
constraint.

### Stage C - Add GR / Typewell Evidence

Add:

```text
GR matcher features
formation probability
boundary probability
aliasing entropy
```

Test whether GR improves residual correction without breaking easy wells.

### Stage D - Add Regional Structural Prior

Add:

```text
delta_s_struct
sigma_struct
support diagnostics
```

Use softly, never as a hard replacement.

### Stage E - Particle / Viterbi Integration

Once residual and formation heads are calibrated, use them as emissions/priors:

```text
state = TVT or formation+relative_position
transition = continuity + allowed formation movement
emission = GR/typewell + residual structural likelihood
```

## 7. Guiding Principle

The model should not fight the physics:

```text
Z gives the first-order TVT path.
GR gives lithology and transition evidence.
XY/structure gives slow regional drift.
The learnable target is the residual stratigraphic correction.
```

## 8. v23B Structural Residual Mixture K=48

### Motivation

The next experiment follows the Kaggle-style idea:

```text
geo_z = TVT + Z
TVT   = geo_z - Z
```

Instead of asking a model to predict `TVT` directly, we first build a structural
prior:

```text
geo_z_prior(x, y)
```

Then we align that prior at the prediction start:

```text
PS = last visible TVT_input point

offset_align = (TVT_input_PS + Z_PS) - geo_z_prior_raw_PS
geo_z_prior  = geo_z_prior_raw + offset_align
```

The model only learns the relative residual after PS:

```text
geo_dz_true = (TVT + Z) - geo_z_prior
geo_z_pred  = geo_z_prior + geo_dz_pred
TVT_pred    = geo_z_pred - Z
```

This removes the absolute `C_well` offset from the learning target.

### Strict Anti-Leak Protocol

For each fold:

```text
train_wells = folds != fold
valid_wells = folds == fold
```

The validation prior is built only from `train_wells`.

For a validation/test well, allowed columns are:

```text
MD, X, Y, Z, GR, TVT_input visible
```

Forbidden for the target well prior/alignment:

```text
ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA
TVT in eval zone
```

### Implementation

Script:

```text
scripts/v23B_structural_residual_mixture_K48.py
```

Baseline prior:

```text
IDW local with cKDTree
k_neighbors = 64 by default
distance_floor = 50 ft
power = 2
```

Model:

```text
TCN encoder
mu_head -> K full residual trajectories [K, T]
pi_head -> K mixture weights
```

Loss:

```text
curve-level mixture NLL over eval_mask
+ smoothness penalty
+ amplitude penalty
+ diversity penalty
+ PS zero penalty
```

Core diagnostic question:

```text
Does the K=48 candidate universe contain a good structural residual trajectory
under a realistic OOF prior, and can the mixture weights select it without an
oracle?
```

Smoke command:

```text
.venv_gpu/Scripts/python.exe -u scripts/v23B_structural_residual_mixture_K48.py --data-dir data/raw/rogii-wellbore-geology-prediction --cache-final _final_pipeline_cache.csv --out-dir outputs/v23B_structmix_K48_smoke --folds 5 --epochs 1 --batch-size 4 --K 4 --seq-len 256 --max-wells 40 --control-stride 12 --line-stride 4
```

Full diagnostic command:

```text
.venv_gpu/Scripts/python.exe -u scripts/v23B_structural_residual_mixture_K48.py --data-dir data/raw/rogii-wellbore-geology-prediction --cache-final _final_pipeline_cache.csv --out-dir outputs/v23B_structmix_K48 --folds 5 --epochs 60 --batch-size 16 --K 48
```

## 9. GR Boundary Evidence

### Rationale

`GR_horizontal` should first be scanned over the whole eval interval to extract
evidence before solving a TVT path.  The intended signal is not:

```text
GR -> exact TVT point
```

but:

```text
GR -> boundary probability / regime change / allowed TVT transition
```

### Literature-Aligned Features

Boundary detection from GR is treated as 1D log segmentation:

```text
amplitude rupture: |dGR/dMD|, |d2GR/dMD2|
texture rupture: rolling mean/std/roughness changes
spectral rupture: STFT local band-energy changes
multiscale rupture: wavelet / Ricker response
```

Script:

```text
gr_boundary_multiscale_audit.py
```

The score is GR-only.  Labels are diagnostic only:

```text
true boundary = typewell Geology(TVT_true) changes along MD
```

### Full Train Audit

Command:

```text
python gr_boundary_multiscale_audit.py --out-dir outputs/gr_boundary_multiscale_audit
```

Results over 773 wells:

```text
label +/-25 ft:
  boundary_score  AP 0.164  AUC 0.844
  texture_score   AP 0.155  AUC 0.831
  amp_score       AP 0.154  AUC 0.785
  spectral_score  AP 0.123  AUC 0.761
  wavelet_score   AP 0.059  AUC 0.655

label +/-50 ft:
  boundary_score  AP 0.240  AUC 0.822
  spectral_score  AP 0.223  AUC 0.768
  texture_score   AP 0.208  AUC 0.779
  amp_score       AP 0.207  AUC 0.745
```

Interpretation:

```text
the fused score is best as a broad boundary/regime probability;
the amplitude score is best for the very top-ranked sharp boundaries;
wavelet alone is weak here, but can still contribute as multiscale context.
```

Use in path inference:

```text
if boundary_score high:
    allow larger transition variance / possible stratum jump / slope change
else:
    enforce stronger TVT continuity
```

### Segment Hypothesis Generator

Scripts:

```text
scan_eval_gr_typewell_signal.py
eval_gr_segment_hypotheses.py
eval_gr_hypothesis_path_solver.py
```

The workflow is:

```text
1. scan whole eval interval with GR-only boundary score
2. segment eval interval at high boundary-score peaks
3. for each segment, match GR_h(segment) against GR_typewell windows
4. emit multiple candidate TVT/typewell intervals
5. solve a complete scenario with beam/DP constraints
```

Initial result:

```text
GR-only segment candidates are heavily aliased.
If the solver keeps only the best GR matches, it selects wrong distant motifs
(often ANCC-like aliases) for mono-strate eval zones.
```

Critical fix:

```text
add an explicit null/stable hypothesis per segment:
    "remain near TVT_anchor / same bed"
```

With `top40 + anchor/continuity constraints + null hypothesis`, diagnostic RMSE
on the 3 local packaged test wells becomes:

```text
000d7d20: best scenario ~= 7.74 ft
00bbac68: best scenario ~= 14.69 ft
00e12e8b: best scenario ~= 8.20 ft
```

Interpretation:

```text
the candidate generator must include both:
  - GR-supported transition hypotheses
  - stable no-transition hypotheses

For mono-strate zones, the stable hypothesis dominates.
For real hard wells, boundary_score should decide when to pay the cost of
leaving the stable hypothesis.
```

### Stratigraphic Transition Constraints

A segment path must not be allowed to jump arbitrarily between typewell
formations.  The GR matcher may propose aliases like:

```text
ANCC -> EGFDL -> ANCC
```

even when such transitions are not stratigraphically plausible over adjacent MD
segments.  The solver now supports:

```text
--strict-formation
--max-formation-step 1
```

Implementation:

```text
1. derive formation order from median TVT in the typewell;
2. allow same or adjacent formation transitions;
3. reject non-adjacent jumps in strict mode;
4. leave ANCHOR_HOLD and unknown labels unconstrained.
```

Command used:

```text
python eval_gr_hypothesis_path_solver.py --input-dir outputs/eval_hypotheses_top40 --out-dir outputs/eval_hypothesis_paths_top40_anchor_null_strict_form --topk-per-segment 41 --beam 30 --lambda-anchor 3.0 --lambda-cont 5.0 --anchor-scale 160 --cont-scale 50 --boundary-relax 0.65 --add-null --null-half-span 4 --null-match-score 0.18 --strict-formation --max-formation-step 1
```

On the three local mono-strate examples, this does not change the best path,
because the stable/null hypothesis already dominates.  Its role is for hard
cases where GR aliases propose impossible non-adjacent formation jumps.

### Fuzzy Surface Membership

Hard thresholds are too brittle near boundaries.  A candidate should carry a
degree of membership to the current surface/bank:

```text
mu_surface(candidate) in [0, 1]
```

Current implementation in `eval_gr_hypothesis_path_solver.py`:

```text
mu_surface =
    exp(-0.5 * (|candidate_center - TVT_anchor| / sigma_anchor)^2)
  * exp(-0.5 * (max(0, candidate_span - span_free) / sigma_span)^2)
```

and:

```text
ANCHOR_HOLD -> mu_surface = 1
```

The path solver can use:

```text
--lambda-fuzzy-surface
```

as a soft bonus instead of a hard filter.

Command:

```text
python eval_gr_hypothesis_path_solver.py --input-dir outputs/eval_hypotheses_top40 --out-dir outputs/eval_hypothesis_paths_top40_fuzzy --topk-per-segment 41 --beam 30 --lambda-anchor 2.0 --lambda-cont 4.0 --lambda-fuzzy-surface 0.8 --anchor-scale 180 --cont-scale 60 --boundary-relax 0.65 --add-null --null-half-span 4 --null-match-score 0.14 --strict-formation --max-formation-step 1
```

Interpretation:

```text
fuzzy membership says "how compatible is this segment with staying near the
current surface?"

boundary_score says "how much evidence is there to leave that current surface?"
```

So the decision becomes:

```text
stable path unless GR boundary evidence + typewell match + stratigraphic order
jointly justify leaving it.
```

### Train Scenario Benchmark

Objectif: ne plus juger la méthode sur les 3 puits `test` locaux, car ils sont
des exemples faciles/mono-intervalle.  On génère maintenant un benchmark
diagnostique sur le train qui couvre plusieurs scénarios:

```text
regime PF actuel: easy / mid / hard
géométrie stratigraphique eval: mono / one_boundary / multi_boundary
qualité GR: faible / moyenne / forte fraction NaN
variation TVT: faible / moyenne / forte amplitude
```

Script:

```text
train_gr_scenario_path_benchmark.py
```

Le protocole reste diagnostic:

```text
1. masquer conceptuellement la zone eval train via TVT_input;
2. segmenter uniquement avec GR_h eval;
3. générer plusieurs hypothèses de segments depuis GR_h <-> GR_typewell;
4. ajouter une hypothèse stable ANCHOR_HOLD;
5. résoudre par beam search avec continuité, ordre stratigraphique et fuzzy membership;
6. scorer contre TVT vrai seulement après sélection.
```

Run léger représentatif:

```text
python train_gr_scenario_path_benchmark.py \
  --max-wells 20 \
  --wells-per-cell 3 \
  --topk 20 \
  --topk-per-segment 21 \
  --beam 16 \
  --tvt-step 15 \
  --max-boundaries 5 \
  --match-len 72 \
  --out-dir outputs/train_gr_scenario_path_benchmark_20
```

Couverture obtenue:

```text
easy:    mono 2, multi_boundary 1, one_boundary 2
mid:     mono 2, multi_boundary 2, one_boundary 2
hard:    mono 2, multi_boundary 2, one_boundary 2
unknown: mono 2, multi_boundary 1
```

Sorties:

```text
outputs/train_gr_scenario_path_benchmark_20/all_well_scenario_metadata.csv
outputs/train_gr_scenario_path_benchmark_20/selected_wells.csv
outputs/train_gr_scenario_path_benchmark_20/segments.csv
outputs/train_gr_scenario_path_benchmark_20/hypotheses.csv
outputs/train_gr_scenario_path_benchmark_20/scenario_paths.csv
outputs/train_gr_scenario_path_benchmark_20/scenario_line_predictions.csv
outputs/train_gr_scenario_path_benchmark_20/scenario_metrics.csv
outputs/train_gr_scenario_path_benchmark_20/summary_by_scenario.csv
outputs/train_gr_scenario_path_benchmark_20/plots/
```

Premiers résultats du run `20`:

```text
regime  scenario        anchor  rank1_path  oracle_path  PF
easy    mono             22.37       22.56        21.09   5.06
easy    multi            15.45       29.63        13.70   5.85
easy    one              13.11       13.21        13.20   5.58
hard    mono             34.67       34.14        29.14  35.56
hard    multi            42.23       42.19        41.95  44.76
hard    one              58.65       56.96        55.28  37.38
mid     mono             44.19       44.23        31.06  14.48
mid     multi             7.16        6.75         6.26  13.82
mid     one              35.26       40.71        29.98  12.37
```

Lecture:

```text
1. La génération de chemins contient parfois une meilleure hypothèse que
   l'ancre, surtout hard/mono, hard/one, mid/mono et mid/one.

2. Le rang 1 reste souvent trop proche de ANCHOR_HOLD ou choisit un faux
   départ aliasé. Donc le goulot immédiat n'est pas uniquement la génération
   d'hypothèses: c'est aussi le scoring/sélecteur.

3. Les cas multi-boundary ne sont pas automatiquement plus faciles: si le GR
   propose une transition aliasée non justifiée, le chemin peut être pire que
   l'ancre. D'où l'importance de contraintes stratigraphiques et de logique
   floue plutôt qu'un seuil dur.

4. Le benchmark confirme que les scénarios doivent être séparés. Les 3 puits
   locaux test ne suffisent pas: ils ne stressent pas les faux sauts, les zones
   GR fortement manquantes, ni les grands drifts TVT.
```

Conséquence pour la suite:

```text
Avant d'améliorer le prédicteur TVT final, il faut améliorer le score de chemin:

score = evidence_GR_boundary
      + typewell_shape_match
      + continuity_TVT
      + fuzzy_surface_membership
      + stratigraphic_transition_validity
      + prior_from_Z / delta_Z

Le prochain test utile n'est pas d'ajouter plus de candidats, mais de mesurer
quels termes du score permettent de faire monter le meilleur chemin non oracle
vers les chemins oracle déjà présents.
```

### Score-Term Ablation On Fixed Hypotheses

Objectif: séparer deux questions:

```text
candidate generator: est-ce que le bon chemin existe dans les hypothèses?
path selector: est-ce que notre score met ce chemin au rang 1?
```

Script:

```text
score_path_weight_ablation.py
```

Il réutilise les hypothèses déjà générées dans:

```text
outputs/train_gr_scenario_path_benchmark_20/hypotheses.csv
```

et ne modifie que les termes du score:

```text
match GR/typewell
anchor prior
continuity
fuzzy surface membership
strict formation order
```

Run:

```text
python score_path_weight_ablation.py \
  --input-dir outputs/train_gr_scenario_path_benchmark_20 \
  --out-dir outputs/score_path_weight_ablation_20
```

Résultat global:

```text
config          rank1_rmse  oracle_rmse  gain_vs_anchor  oracle_gap
stable_prior       33.56        30.07          +0.02        3.49
no_match           33.61        30.65          -0.03        2.96
strong_anchor      34.08        30.57          -0.51        3.52
current            34.63        30.05          -1.05        4.58
gr_driven          36.99        29.11          -3.41        7.88
no_anchor         111.70        87.24         -78.12       24.46
```

Lecture:

```text
1. Sans ancre, le solveur explose: GR/typewell seul choisit des aliases
   stratigraphiques trop éloignés. L'ancre est indispensable.

2. Le meilleur score global est stable_prior, mais il ne gagne presque rien
   sur l'ancre. Cela protège contre les faux sauts, mais ne récupère pas assez
   les vrais drifts.

3. gr_driven donne le meilleur oracle global, donc les hypothèses GR contiennent
   parfois des corrections utiles. Mais le rang 1 devient mauvais, car le même
   réglage sur-réagit aux aliases dans les easy/stables.

4. Le problème n'est donc pas "GR inutile". Le problème est conditionnel:
   savoir quand le GR doit dominer et quand il doit être fortement régularisé.
```

Meilleur réglage observé par scénario du run 20:

```text
easy mono          current       rank1 22.56
easy multi         no_cont       rank1 14.34
easy one           no_match      rank1 13.15
hard mono          no_cont       rank1 33.10
hard multi         current       rank1 42.19
hard one           gr_driven     rank1 50.52
mid mono           gr_driven     rank1 28.75
mid multi          current       rank1  6.75
mid one            no_match      rank1 35.47
```

Conséquence:

```text
il n'existe pas encore une pondération universelle correcte.

Il faut un sélecteur de régime local ou un score adaptatif:

if boundary evidence is weak:
    stable/anchor prior dominates

if boundary evidence is strong and coherent with typewell match:
    allow GR-driven correction

if hypotheses imply non-adjacent formation jump:
    reject or heavily penalize

if GR is sparse/NaN-heavy:
    downweight GR match, keep continuity/anchor
```

Prochaine étape logique:

```text
apprendre ou calibrer une pondération locale du score, à partir de features
disponibles à l'inférence:

boundary_score summary
GR missingness
top1-top2 match margin
candidate entropy / dispersion
distance from anchor
Z / delta_Z trajectory features
formation transition plausibility
fuzzy membership

Target diagnostic:
  does the local selector choose stable_prior vs gr_driven vs no_match/no_cont?
```

### Adaptive Policy Selector Diagnostic

Clarification importante:

```text
Le solveur actuel n'utilise PAS un modèle par scénario.

Il applique une politique de score fixe à tous les puits.
Les scénarios easy/mid/hard/mono/one/multi sont utilisés seulement après coup
pour comprendre les échecs.
```

Pour tester l'idée d'un solveur adaptatif, on a ajouté:

```text
adaptive_score_policy_selector.py
```

Politiques disponibles:

```text
stable_prior
no_match
current
no_cont
gr_driven
```

Features utilisées par le sélecteur, toutes disponibles à l'inférence:

```text
eval_n
eval_span
gr_missing_frac
n_segments
boundary score summaries
segment span summaries
GR std summaries
top1 typewell match score
top1-top2 margin
top1 distance from anchor
candidate center dispersion
candidate geology entropy
```

Run:

```text
python adaptive_score_policy_selector.py \
  --bench-dir outputs/train_gr_scenario_path_benchmark_20 \
  --ablation-dir outputs/score_path_weight_ablation_20 \
  --out-dir outputs/adaptive_score_policy_selector_20
```

Résultat:

```text
selector             RMSE    gain_vs_anchor
oracle_policy        30.36       +3.21
fixed_stable_prior   33.56       +0.02
fixed_no_match       33.61       -0.03
loo_rf_selector      34.10       -0.53
rule_selector        34.40       -0.82
fixed_current        34.63       -1.05
fixed_gr_driven      36.99       -3.41
```

Lecture:

```text
1. Il existe bien un gain potentiel si on choisit la bonne politique par puits:
   oracle_policy gagne environ 3.2 ft sur l'ancre.

2. Mais les proxies actuels ne savent pas encore choisir cette politique en
   OOF. Le RF leave-one-well-out et la règle transparente sont pires que
   stable_prior.

3. Le problème vient en partie de la saturation des features de frontière:
   boundary_high_frac vaut presque 1 sur la plupart des puits du benchmark.
   Le détecteur sait produire un score utile en AUC, mais notre résumé par
   segment est trop grossier pour sélectionner une politique.
```

Conséquence:

```text
Ne pas entraîner tout de suite un sélecteur plus complexe.

Avant cela, améliorer les features de scénario inférence-safe:

boundary peak count à plusieurs seuils
boundary score quantiles non saturés
peak prominence distribution
distance entre pics
fraction de MD sous faible/moyenne/forte évidence
GR missingness par segment
cohérence des candidats entre segments
cohérence du sens de correction avec delta_Z
```

Le solveur adaptatif doit donc être:

```text
policy_library + scenario_proxy_features + calibrated selector
```

mais le sélecteur n'est pas encore validé avec les features actuelles.

### Boundary / Scenario Feature Refinement

Diagnostic direct sur `outputs/train_gr_scenario_path_benchmark_20/segments.csv`:

```text
boundary_score_max:
  median = 1.00
  p75    = 1.00
  p90    = 1.00

n_segments per well:
  median = 6
  max    = 6
```

Donc notre résumé actuel est saturé:

```text
presque tous les puits semblent "fortement segmentés"
presque tous les segments ont boundary_score_max ~= 1
```

Cela rend le sélecteur local aveugle. Il ne peut pas distinguer:

```text
vrai changement de strate
oscillation GR intra-strate
gap/NaN imputation
alias typewell
simple texture locale sans transition TVT
```

Raffinement nécessaire:

```text
1. Ne plus utiliser seulement le score normalisé max.
   Garder les scores bruts avant normalisation:
     amp_raw
     texture_raw
     spectral_raw
     wavelet_raw

2. Remplacer "max score" par des quantiles non saturés:
     q50, q75, q90, q95, q99
     score_area = mean(score)
     peak_prominence_mean/max

3. Compter les pics à plusieurs seuils absolus/relatifs:
     n_peaks_q90
     n_peaks_q95
     n_peaks_q99
     peak_density_per_1000ft

4. Mesurer la géométrie des pics:
     distance moyenne entre pics
     min distance entre pics
     fraction du MD proche d'un pic

5. Qualifier les segments:
     segment length distribution
     GR missingness by segment
     GR variance by segment
     match margin by segment
     candidate TVT dispersion by segment

6. Ajouter la cohérence inter-segments:
     candidate centers monotonic/continuous?
     candidate geology adjacent?
     candidate correction direction stable?
     top candidates agree across neighboring segments?

7. Croiser avec la trajectoire:
     sign(delta_Z)
     cumulative delta_Z
     dZ/dMD variability
     Z curvature
     whether GR-driven correction has same sign as plausible trajectory drift
```

Le but n'est pas seulement de détecter une frontière GR. Le but est d'estimer:

```text
P(real TVT regime change | GR evidence, typewell candidates, Z trajectory)
```

Décision pratique:

```text
Avant d'entraîner un sélecteur plus riche, il faut produire un nouveau fichier:

outputs/.../scenario_proxy_features_v2.csv

avec des features non saturées.
```

#### Scenario Proxy Features v2

Script:

```text
scenario_proxy_features_v2.py
```

Ce script reconstruit les composantes brutes/non saturées sur chaque zone eval:

```text
amp_raw
texture_raw
spectral_raw
wavelet_raw
boundary_raw
```

puis produit:

```text
quantiles q50/q75/q90/q95/q99
peak counts q75/q90/q95/q99
peak density per 1000ft
peak prominence mean/max
candidate TVT dispersion
top1-top2 match margins
top1 distance from anchor
candidate geology entropy
delta_Z summaries
```

Run:

```text
python scenario_proxy_features_v2.py \
  --bench-dir outputs/train_gr_scenario_path_benchmark_20 \
  --ablation-dir outputs/score_path_weight_ablation_20 \
  --out-dir outputs/scenario_proxy_features_v2_20
```

Contrôle de non-saturation:

```text
boundary_raw_q90: mean 1.70, std 0.27
boundary_raw_q95: mean 2.33, std 0.59
boundary_raw_q99: mean 3.81, std 1.58
boundary_raw_max: mean 5.08, std 2.02
prom_count:       mean 45.8, std 14.6
```

Donc les nouvelles features portent plus de contraste que:

```text
boundary_score_max ~= 1 partout
```

Sélecteur avec features v2:

```text
selector             RMSE    gain_vs_anchor
oracle_policy        30.36       +3.21
loo_rf_v2            33.34       +0.24
fixed_stable_prior   33.56       +0.02
fixed_no_match       33.61       -0.03
fixed_current        34.63       -1.05
fixed_gr_driven      36.99       -3.41
rule_v2              37.92       -4.34
```

Lecture:

```text
1. Les features v2 améliorent le RF leave-one-well-out:
   ancien RF selector: 34.10
   RF v2:             33.34

2. Le gain reste modeste, mais il devient positif contre l'ancre et bat
   stable_prior.

3. La règle manuelle v2 est trop agressive: elle choisit des politiques de saut
   sur des cas où l'ancre doit rester dominante.

4. Les features v2 confirment qu'un sélecteur adaptatif est plausible, mais pas
   encore robuste sur un petit benchmark de 20 puits.
```

Exemples utiles:

```text
f6d009f4 hard/one:
  RF v2 choisit gr_driven
  RMSE 47.09 -> 34.20

86454a6f hard/one:
  RF v2 choisit current
  RMSE 70.31 -> 66.83

708caea9 hard/mono:
  RF v2 choisit no_cont
  RMSE 34.67 -> 32.59

b32902c0 mid/one:
  RF v2 choisit no_cont à tort
  RMSE 5.62 -> 20.82
```

Conséquence:

```text
Le bon problème devient:

learn local policy selection
not learn TVT directly
not trust GR directly

Mais il faut augmenter le benchmark et stabiliser la validation avant de
considérer le sélecteur comme exploitable.
```

### Minimal Supervised Oracle Policy Baseline

Motivation:

```text
Avant tout RL, tester le socle minimal:

features_v2 -> choix d'une politique de score
```

Chaque puits du benchmark possède une politique oracle:

```text
oracle_policy(well) = argmin_policy RMSE(rank1_path(policy))
```

Politiques candidates:

```text
stable_prior
no_match
current
no_cont
gr_driven
```

Script:

```text
oracle_policy_supervised_baseline.py
```

Validation:

```text
leave-one-well-out
features inférence-safe seulement
TVT utilisé uniquement pour définir l'oracle et scorer après coup
```

Run:

```text
python oracle_policy_supervised_baseline.py \
  --features outputs/scenario_proxy_features_v2_20/scenario_proxy_features_v2.csv \
  --ablation-dir outputs/score_path_weight_ablation_20 \
  --out-dir outputs/oracle_policy_supervised_baseline_20
```

Résultat:

```text
selector             accuracy  RMSE    gain_vs_anchor  oracle_gap
oracle_policy          1.00    30.36       +3.21          0.00
loo_ridge_reg          0.40    30.90       +2.68          0.54
loo_logreg             0.40    32.56       +1.02          2.20
loo_extra_cls          0.40    32.93       +0.65          2.56
fixed_stable_prior     0.35    33.56       +0.02          3.19
fixed_no_match         0.15    33.61       -0.03          3.25
fixed_current          0.05    34.63       -1.05          4.26
fixed_gr_driven        0.20    36.99       -3.41          6.62
```

Oracle policy counts on 20 wells:

```text
stable_prior  7
no_cont       5
gr_driven     4
no_match      3
current       1
```

Lecture:

```text
1. Le socle minimal est positif:
   loo_ridge_reg récupère la majeure partie du gain oracle de politique
   (30.90 vs 30.36), et bat nettement stable_prior (33.56).

2. La précision de classe n'est que 40%, mais les erreurs ne coûtent pas toutes
   pareil. L'objectif n'est pas nécessairement de prédire exactement la classe
   oracle, mais de choisir une politique à faible regret RMSE.

3. Le modèle le plus simple fonctionne mieux que les forêts sur ce petit
   benchmark. Cela suggère un signal plutôt linéaire dans les features v2, mais
   le n=20 est trop faible pour conclure.
```

Conclusion:

```text
Le pré-RL correct est:

learn expected regret / expected RMSE per policy
choose argmin expected RMSE

plutôt que:

direct multiclass policy classification
```

Prochaine étape:

```text
augmenter le benchmark représentatif (>=80-120 puits),
regénérer features_v2,
réévaluer loo_ridge_reg / ridge_reg group-CV,
puis seulement envisager contextual bandit ou RL.
```

#### Scale-up To 80 Wells

Command benchmark:

```text
python train_gr_scenario_path_benchmark.py \
  --max-wells 80 \
  --wells-per-cell 6 \
  --topk 20 \
  --topk-per-segment 21 \
  --beam 16 \
  --tvt-step 15 \
  --max-boundaries 5 \
  --match-len 72 \
  --out-dir outputs/train_gr_scenario_path_benchmark_80
```

Couverture:

```text
easy:    mono 17, multi 6, one 5
mid:     mono  9, multi 7, one 6
hard:    mono 12, multi 7, one 4
unknown: mono  6, multi 1
```

Résultat générateur / score actuel:

```text
regime  scenario      anchor  rank1_path  oracle_path  PF
easy    mono           21.86       22.18        19.59   5.00
easy    multi          18.55       21.01        13.89   5.44
easy    one            15.28       14.04        13.74   4.61
hard    mono           24.94       27.68        23.66  24.23
hard    multi          33.57       35.33        31.22  28.11
hard    one            36.85       39.35        35.88  28.49
mid     mono           27.07       27.13        23.69  11.95
mid     multi          17.14       17.50        13.55  12.38
mid     one            31.73       33.96        29.60  11.07
```

Lecture:

```text
1. Sur 80 puits, le rank1 actuel dégrade souvent l'ancre.
2. L'oracle de chemins reste meilleur que l'ancre, mais le gain moyen est plus
   petit et plus dispersé que sur 20 puits.
3. Le vrai goulot reste donc la sélection/scoring, pas seulement la génération.
```

Score ablation complet:

```text
python score_path_weight_ablation.py \
  --input-dir outputs/train_gr_scenario_path_benchmark_80 \
  --out-dir outputs/score_path_weight_ablation_80
```

Features v2:

```text
python scenario_proxy_features_v2.py \
  --bench-dir outputs/train_gr_scenario_path_benchmark_80 \
  --ablation-dir outputs/score_path_weight_ablation_80 \
  --out-dir outputs/scenario_proxy_features_v2_80
```

Résultat selector v2 sur 80:

```text
selector             RMSE    gain_vs_anchor
oracle_policy        23.89       +1.53
fixed_stable_prior   25.58       -0.16
fixed_no_match       25.61       -0.19
loo_rf_v2            26.48       -1.05
fixed_current        26.51       -1.09
fixed_no_cont        28.05       -2.63
fixed_gr_driven      30.86       -5.44
```

Le signal optimiste du benchmark 20 ne tient pas tel quel:

```text
RF v2 20 wells: +0.24 ft vs anchor
RF v2 80 wells: -1.05 ft vs anchor
```

Baseline ridge rapide:

```text
python oracle_policy_ridge_fast.py \
  --features outputs/scenario_proxy_features_v2_80/scenario_proxy_features_v2.csv \
  --ablation-dir outputs/score_path_weight_ablation_80 \
  --out-dir outputs/oracle_policy_ridge_fast_80
```

Résultat:

```text
selector              RMSE    gain_vs_anchor  oracle_gap
oracle_policy         23.89       +1.53          0.00
fixed_stable_prior    25.58       -0.16          1.69
loo_ridge_alpha_100   26.43       -1.01          2.54
fixed_current         26.51       -1.09          2.62
fixed_gr_driven       30.86       -5.44          6.97
```

Oracle policy counts:

```text
stable_prior 43
no_cont      15
gr_driven     9
no_match      8
current       5
```

Conclusion corrigée:

```text
Le socle minimal supervisé est positif sur 20 puits, mais ne généralise pas
sur 80 puits avec les features v2 actuelles.

La majorité des puits préfèrent stable_prior; les politiques alternatives sont
utiles mais rares et difficiles à détecter sans oracle.

Avant contextual bandit / RL, il faut soit:
  - améliorer les labels de décision au niveau segment plutôt que puits,
  - ou enrichir les features avec une vraie mesure de regret local,
  - ou générer des politiques moins extrêmes que gr_driven/no_cont.
```

Décision:

```text
ne pas passer au RL maintenant.

Le prochain levier rationnel est un apprentissage segment-level:
  features(segment, candidate, previous_state) -> reward/regret local

puis beam search avec score appris.
```

## 10. v23C Delta Structural Kriging

### Reframe

On revient à l'identité structurelle:

```text
TVT_i = A(X_i,Y_i) - Z_i + C_w
```

avec:

```text
A(X,Y) = potentiel structural commun, approximé par ANCC sur les puits train
C_w    = constante propre au puits
Z_i    = profondeur verticale mesurée
```

Comme `C_w` est constant sur le puits, il s'élimine au dernier point visible
`p`:

```text
TVT_i - TVT_p = [A(X_i,Y_i) - A(X_p,Y_p)] - [Z_i - Z_p]
```

La prédiction déployable devient:

```text
TVT_pred_i = TVT_input_p + [Ahat(X_i,Y_i) - Ahat(X_p,Y_p)] - [Z_i - Z_p]
```

Donc le bon objet de kriging n'est pas le niveau absolu de `ANCC`, mais:

```text
DeltaA_i = A(X_i,Y_i) - A(X_p,Y_p)
```

### Anti-Leak Protocol

Pour chaque fold:

```text
train_wells = folds != fold
valid_wells = folds == fold
```

Le nuage de contrôle `A(X,Y)` est construit uniquement avec `ANCC` des puits
train du fold. Pour un puits validation/test, seules les colonnes suivantes sont
autorisées dans la formule prédictive:

```text
MD, X, Y, Z, GR, TVT_input visible
```

`ANCC` et `TVT` du puits validation servent seulement au scoring:

```text
RMSE_TVT
RMSE_DeltaA
```

Si `RMSE_DeltaA` est proche de `RMSE_TVT`, l'erreur vient bien de la variation
structurale et non d'une erreur d'ancrage.

### Implementation

Script:

```text
v23C_delta_structural_kriging.py
```

Estimateurs testés:

```text
plane_only
plane_idw_iso
plane_idw_aniso
quadratic_idw_aniso
plane_local_plane_aniso
```

Correction importante:

```text
Les premiers tests donnaient plane_idw_iso == plane_only.
Ce n'était pas un résultat géologique.

Cause:
  les 120 plus proches points KDTree venaient souvent d'un seul puits voisin.
  Après cap par puits, le support multi-puits était insuffisant, donc le résidu
  IDW retombait à zéro.

Fix:
  séparer candidate_neighbors bruts et k_neighbors retenus.
  Exemple observé:
    k=120  -> 1 puits support, résidu IDW = 0
    k=5000 -> 11 puits support, résidu IDW non nul
```

Paramètres actuels:

```text
k_neighbors = 120 retenus après cap
candidate_neighbors = 5000 bruts KDTree
max_points_per_well = 6
min_neighbor_wells = 5
```

### Smoke 40 Wells

Command:

```text
python v23C_delta_structural_kriging.py \
  --max-wells 40 \
  --folds 4 \
  --control-stride 12 \
  --eval-stride 10 \
  --configs plane_only plane_idw_iso plane_local_plane_aniso \
  --out-dir outputs/v23C_delta_structural_kriging_smoke40_fixed
```

Results:

```text
config                    RMSE_TVT   mean_well   median_well   RMSE_DeltaA
plane_idw_iso               20.27       15.31        11.83          15.16
plane_local_plane_aniso     20.99       16.62        12.94          16.23
plane_only                  21.17       16.66        13.74          16.56
```

Interpretation:

```text
1. Le résidu IDW n'est plus nul.
2. `plane_idw_iso` bat le plan simple.
3. Le local plane anisotrope est plus instable sur petit échantillon.
```

### Medium 120 Wells

Command:

```text
python v23C_delta_structural_kriging.py \
  --max-wells 120 \
  --folds 5 \
  --control-stride 12 \
  --eval-stride 20 \
  --configs plane_only plane_idw_iso plane_idw_aniso \
  --out-dir outputs/v23C_delta_structural_kriging_mid120_fixed
```

Results:

```text
config            RMSE_TVT   mean_well   median_well   RMSE_DeltaA
plane_idw_iso       19.67       15.65        12.93          15.37
plane_idw_aniso     21.61       17.31        13.79          17.12
plane_only          28.16       21.39        17.23          20.63
```

By regime for `plane_idw_iso`:

```text
regime   n_wells   pooled_RMSE   mean_RMSE   median_RMSE
easy        68        17.99        14.76        12.13
mid         41        20.82        16.53        14.04
hard         9        21.39        14.72         8.37
all        120        19.67        15.65        12.93
```

Comparison to `plane_only`:

```text
all pooled: 28.16 -> 19.67
easy:       26.47 -> 17.99
mid:        26.65 -> 20.82
hard:       26.32 -> 21.39
```

Interpretation:

```text
1. v23C apprend bien une partie de DeltaA.
2. L'amélioration est nette contre un plan régional seul.
3. L'anisotropie fixe actuelle dégrade: elle ne doit pas être conservée sans
   grid search ou estimation directionnelle.
4. RMSE_DeltaA suit RMSE_TVT, ce qui valide la formulation incrémentale:
   l'erreur mesurée est l'erreur de variation structurale.
```

Decision:

```text
Le socle minimal v23C validé est:

  trend plane + residual IDW isotrope + ancrage DeltaA

Ce n'est pas encore un remplacement du pipeline PF/MoE, mais c'est maintenant
un candidat structure-primaire propre et anti-fuite.
```

Next diagnostics:

```text
1. comparer v23C à PF/final sur les mêmes puits et mêmes points;
2. identifier les puits où DeltaA IDW bat fortement l'ancre/PF;
3. tester un grid search anisotropie plutôt qu'une direction fixe;
4. accélérer les prédictions si on veut passer full 766 sans stride.
```

### Comparison With Current Final Pipeline

Comparison path:

```text
outputs/v23C_delta_structural_kriging_mid120_fixed/compare_final/
```

Protocol:

```text
match v23C sampled rows to _final_pipeline_cache.csv by well + rounded MD
compare on identical rows only
```

Result on matched rows:

```text
regime    wells    v23C     final    selector_base
easy        68     17.99      3.87       4.80
mid         41     20.82      9.19      10.12
hard         9     21.39     20.34      24.45
all        118     19.30      8.32       9.69
```

Critical interpretation:

```text
v23C is not a replacement predictor.

It is much worse than the deployed final model on easy/mid wells.
It is competitive only on hard, where it improves selector_base but remains
slightly worse than final in pooled RMSE.
```

However, per-well comparison shows that v23C contains useful structural rescue
cases:

```text
well      regime   v23C_RMSE   final_RMSE   gain_vs_final
173ed841  hard        6.14        22.43          +16.29
206b6193  hard        9.94        25.67          +15.73
113011eb  hard        6.01        20.10          +14.09
1a68190b  hard        4.25        17.58          +13.33
1b1c5372  hard        8.37        20.97          +12.60
```

and severe false-positive cases:

```text
well      regime   v23C_RMSE   final_RMSE   harm_vs_final
1e30dedf  easy       52.64         5.84          -46.80
059c8f24  mid        50.46         6.33          -44.13
25fd32b3  easy       44.31         2.82          -41.49
203721ab  easy       42.26         3.19          -39.07
14a53cb3  easy       35.94         2.77          -33.17
```

Decision:

```text
v23C must enter the pipeline as a gated structural candidate:

candidate_struct = TVT_input_anchor + DeltaA_IDW - DeltaZ

final_candidate = final_current + alpha * clip(candidate_struct - final_current)

The scientific question becomes:
  can we identify the rescue-hard cases without triggering the easy/mid harms?
```

Immediate next test:

```text
Build a v23C reliability diagnostic:
  features = support quality + DeltaA magnitude + distance from anchor +
             disagreement(candidate_struct, final/selector_base) +
             local neighbor geometry
  target   = whether v23C improves final on a well/segment

Do not deploy v23C raw.
```

### v23C Reliability Diagnostic

Script:

```text
v23C_reliability_diagnostic.py
```

Input:

```text
outputs/v23C_delta_structural_kriging_mid120_fixed/plane_idw_iso/oof_line_predictions.csv
_final_pipeline_cache.csv
```

Features, all inference-safe if both candidates are computed:

```text
candidate disagreement: |v23C - final|
candidate vs selector_base disagreement
DeltaA_hat mean/std/slope
DeltaZ mean/std/slope
eval span and number of points
```

Target diagnostic:

```text
gain_vs_final = RMSE(final) - RMSE(v23C)
```

Validation:

```text
leave-one-well-out ridge / random forest
choose v23C if predicted gain > threshold
```

Run:

```text
python v23C_reliability_diagnostic.py \
  --v23c outputs/v23C_delta_structural_kriging_mid120_fixed/plane_idw_iso/oof_line_predictions.csv \
  --final-cache _final_pipeline_cache.csv \
  --out-dir outputs/v23C_delta_structural_kriging_mid120_fixed/reliability \
  --threshold 1.0
```

Result:

```text
selector          chosen_RMSE  final_RMSE  v23C_RMSE  gain_vs_final  used_v23C
always_final          8.32        8.32       19.30        0.00             0
v23C_always          19.30        8.32       19.30      -10.98           118
ridge_gate            8.69        8.32       19.30       -0.37            10
rf_gate               8.32        8.32       19.30        0.00             0
```

Threshold sweep:

```text
ridge threshold 0:  chooses 13 wells, RMSE 8.59, gain -0.27
ridge threshold 3:  chooses  3 wells, RMSE 8.52, gain -0.20
ridge threshold 5:  chooses  0 wells, RMSE 8.32, gain  0.00
rf threshold 0:     chooses  2 wells, RMSE 8.36, gain -0.04
```

Conclusion:

```text
The v23C rescue signal is real but not reliably detectable from these coarse
well-level features.

A global well-level gate is not enough.
```

Failure mode:

```text
The ridge gate selects several false positives where v23C is worse than final.
The RF learns the conservative policy: never use v23C.
```

Decision:

```text
Do not add v23C as a raw blend or well-level gate.

Next valid direction:
  expose support diagnostics from the kriging itself:
    nearest support distance
    number of support wells
    angular coverage around query
    extrapolation direction from anchor
    DeltaA uncertainty from neighbor residual dispersion

  then gate locally/segment-wise rather than per well.
```
