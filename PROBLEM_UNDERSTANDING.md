# ROGII Wellbore — Compréhension Complète du Problème

## Table des Matières
1. [Structure du Problème](#1-structure-du-problème)
2. [Identité Algébrique Clé](#2-identité-algébrique-clé)
3. [Analyse des Puits](#3-analyse-des-puits)
4. [Historique Complet des Runs LGB](#4-historique-complet-des-runs-lgb)
5. [Leçons par Bloc de Features](#5-leçons-par-bloc-de-features)
6. [Diagnostic des Difficultés (Hard Wells)](#6-diagnostic-des-difficultés-hard-wells)
7. [Analyse PF vs LGB](#7-analyse-pf-vs-lgb)
8. [État Actuel et Meilleure Soumission](#8-état-actuel-et-meilleure-soumission)
9. [Stratégie de Ciblage par Cas de Figure](#9-stratégie-de-ciblage-par-cas-de-figure)
10. [Ce Qui Ne Marche Pas](#10-ce-qui-ne-marche-pas)

---

## 1. Structure du Problème

### Données
- **773 puits d'entraînement**, **3 puits test** : `000d7d20`, `00bbac68`, `00e12e8b`
- Chaque puits = `{wid}__horizontal_well.csv` + `{wid}__typewell.csv`
- ~5,092,255 lignes totales, ~6,585 lignes/puits en moyenne

### Métrique LB
- RMSE sur les lignes **eval (post-PS)** des 3 puits test = **14,151 lignes**
- LB = eval-only, PAS les lignes anchor (où TVT est connu)
- Rapport global OOF ≠ métrique LB : il faut comparer eval-only

### Structure par Puits

## Addendum 2026-07-27

This document still contains historical leaderboard assumptions that are no
longer valid as a targeting reference.

- `8.860 ft` must now be treated as a historical PF submission, not as a
  current medal threshold.
- Recent external measurements place the current gold frontier around
  `5.83 ft` and the top score around `4.679 ft`.
- Any strategy section calibrated around `8.860 ft = silver` is therefore
  stale and must be reinterpreted before guiding new work.

Recent oracle measurements also change the geometric conclusion. The local
audit in `experiments/audit_roof_model_ceiling.py` measured:

- hold anchor: `15.9099 ft`
- linear roof, anchor-pinned: `7.5875 ft`
- linear roof, free intercept: `5.9639 ft`
- spline roof, anchor-pinned, 3 controls: `4.3235 ft`
- spline roof, free, 3 controls: `3.7099 ft`

Implication: a single-slope roof model is structurally capped near the gold
boundary. Progress below `~5.8 ft` requires explicit roof curvature along MD,
with a small number of smooth degrees of freedom rather than a single straight
line.

See `experiments/audit_roof_model_ceiling.py` for the spline-ceiling audit
added after this recalibration.
```
TVT_input = NaN  → lignes EVAL (post-PS, ~74% des lignes) — à prédire
TVT_input ≠ NaN  → lignes ANCHOR (~26%) — TVT connu pendant l'entraînement
```
Progression typique : 1000-2000 lignes anchor → 3000-7000 lignes eval

### Puits Test (Caractéristiques)
| Puits | n_anchor | n_eval | pf_std_median | log_lik_median | Difficulté |
|-------|----------|--------|---------------|----------------|------------|
| `000d7d20` | 1,442 | 3,836 | 0.53 | −0.034 | Facile |
| `00bbac68` | 1,545 | 6,014 | 4.14 | −0.112 | Difficile (Type B) |
| `00e12e8b` | 2,083 | 4,301 | 6.27 | −0.059 | Modéré |

---

## 2. Identité Algébrique Clé

```
TVT = ANCC − Z + C_well
```

- **ANCC** = profondeur du toit de formation (varie avec X, Y) — approximation planaire
- **Z** = profondeur verticale de la trajectoire (connue)
- **C_well** = constante de calibration géologique par puits (mean=11219 ft, std=664 ft)

### Conséquences
- **Oracle ANCC** : si ANCC exact + C_well depuis anchor → RMSE ≈ 0.007 ft
- **100% de l'erreur** vient de l'estimation spatiale d'ANCC
- ANCC est **planaire** par puits : r=0.99 avec X et Y → 2 paramètres (dANCC/dX, dANCC/dY)
- Les 6 surfaces (ANCC, BUDA, ASTNU, EGFDU, EGFDL, ASTNL) sont des plans parallèles
- Résidus = **random walk** (biais lisses) : une fois divergé, reste divergé

### Base Anchor
```python
base_anchor = last_known_tvt_ffill()   # propagation avant de la dernière valeur connue
```
Baseline RMSE : **13.71 ft** (global OOF, 773 puits)

---

## 3. Analyse des Puits

### Clusters de Difficulté (OOF geol20)
| Cluster | n | Anchor RMSE | LGB RMSE | Comportement |
|---------|---|-------------|----------|--------------|
| Facile (anchor < 8 ft) | 169 | 4.5 ft | ~3 ft | LGB très efficace |
| Modéré (8-15 ft) | 252 | 11 ft | ~7 ft | LGB gagne 4 ft |
| Difficile (15-25 ft) | 94 | 19 ft | ~12 ft | LGB gagne 7 ft |
| Extrême (>25 ft) | 36 | 42 ft | ~24 ft | LGB gagne 18 ft |
| C4 LGB-dégradant | 222 | 7.6 ft | pire! | LGB pire qu'anchor |

**Insight C4** : 222 puits où LGB est pire que l'anchor. Anchor RMSE faible (7.6 ft), biais dominant. Ces puits sont **indétectables** depuis les features observables (corrélations < 0.10).

### Quintiles PF Confiance (pf_tvt_std)
| Quintile | n_rows | pf_std range | LGB RMSE | PF RMSE | Optimal α(LGB) |
|----------|--------|-------------|----------|---------|----------------|
| Q1 (confiant) | 756k | [0.01, 0.53] | 7.41 | **3.38** | 0.14 |
| Q2 | 756k | [0.53, 1.76] | 8.55 | 6.59 | 0.34 |
| Q3 | 757k | [1.76, 4.31] | 10.20 | 9.33 | 0.43 |
| Q4 | 757k | [4.31, 8.73] | 12.09 | 11.81 | 0.48 |
| Q5 (incertain) | 757k | [8.73, 39.09] | **16.76** | 17.81 | 0.56 |

**Insight** : PF domine massivement en Q1 (PF=3.4 ft vs LGB=7.4 ft). LGB légèrement meilleur en Q4-Q5.

### Type A vs Type B (Hard Wells > 20 ft RMSE)
| Type | n puits | Caractéristique | LGB RMSE | PF RMSE | MSE contribution |
|------|---------|-----------------|----------|---------|------------------|
| **Type A** | 5 | PF confiant, LGB aveugle | 24.4 ft | **7.1 ft** | 4.6% MSE total |
| **Type B** | 21 | LGB et PF échouent tous deux | ~50 ft | ~52 ft | 44.9% MSE total |

**Type B puits analysés (top 5 par RMSE) :**
| Well | pf_std | log_lik | GR best_r | Verdict |
|------|--------|---------|-----------|---------|
| `5f4d2a52` | 2.6 (bas!) | −0.218 (mauvais!) | 0.70 | **Multimodalité** — PF confiant ET faux |
| `1b1eba53` | 10.2 | −0.092 | 0.67 | H1 — particules dispersées (GR ambigu) |
| `86454a6f` | 9.0 | −0.048 | 0.32 | **H1 irréductible** — isolé géologiquement |
| `efe96181` | 14.2 | −0.083 | 0.74 | H2 potentiel (D2D possible) |
| `91b301ce` | 14.7 | −0.082 | 0.67 | H2 potentiel |

---

## 4. Historique Complet des Runs LGB

### Tableau de Référence

| Run | OOF Global | Eval-only | Feats | r/es | PF | C_well | Nouveauté clé |
|-----|------------|-----------|-------|------|----|---------|----|
| **geol4** | 11.222 | - | ~80 | 800/80 | ✗ | ✓ | Baseline propre. Expériences: base/WR/CE/all_core/knn/tda/geol |
| **geol5** | 10.469 | - | ~90 | 800/80 | ✗ | ✓ | +geol_ features (§9.1 TDA, §9.2 GR, §9.3 traj, §9.4 TVT slope) |
| **geol6** | 10.409 | - | ~90 | 1500/120 | ✗ | ✓ | +anc_calibration_err (leakage! non fiable) |
| **geol7** | 10.582 | - | ~90 | 2000/150 | ✗ | ✓ | Regression: analog OOF features = leakage indirect |
| **geol9** | 10.697 | - | ~90 | 1500/120 | ✗ | ✓ | +surface KNN per-well (Z_minus_EGFDU etc.) |
| **geol10** | 10.680 | - | ~73 | 1500/120 | ✗ | ✓ | +surface KNN +17 exclu +no_geol7 |
| **geol11** | 10.608 | - | ~90 | 1500/120 | ✗ | ✓ | Baseline propre: +surface KNN +no_geol7 (sans excl) |
| **geol13** | 10.576 | - | ~119 | 1500/120 | ✗ | ✓ | +perrow KNN v1 (bug: 7 puits ANCC=NaN) |
| **geol14** | 10.472 | - | ~119 | 1500/120 | ✗ | ✓ | +perrow KNN v2 (bug corrigé) |
| **geol15** | 10.451 | - | ~130 | 1500/120 | ✗ | ✓ | +perrow KNN v3/v4 (dedup surfaces parallèles) |
| **geol16** | 10.495 | - | ~130 | 1500/120 | ✗ | ✓ | +geol7 features réactivées → légère regression |
| **geol17** | 10.390 | - | ~130 | 1500/120 | ✗ | ✓ | +62 features exclues (pruning agressif) |
| **geol18** | 10.029 | - | ~130 | 1500/120 | ✗ | ✓ | **+cumsum_delta_tvt_knn** → percée −0.36 ft |
| **geol19** | 9.996 | - | ~145 | 1500/120 | ✗ | ✓ | +Tier1 géom: delta_Z_since_PS, well_inclination, dTVT_dMD_inst |
| **geol20** | 9.913 | **11.482** | 160 | 1500/120 | ✗ | ✓ | +Tier2 géom: dip_cross_traj, drill_dip_cos, rel_pos_in_formation, dip_divergence, credibility → **MEILLEUR LGB sans PF** |
| **geol21** | 9.926 | - | 160 | 1500/120 | ✗ | ✓ | Variante de geol20 (légère régression) |
| **geol22** | 9.958 | - | 168 | 5000/250 | ✗ | ✓ | rounds=5000 — **plus d'iterations ne aide pas** |
| **geol23** | **8.502** | **9.862** | 178 | 1500/120 | ✓ | ✗ | +PF features (8 cols), no C_well Ridge → **MEILLEUR LGB toutes catégories** |

### Progression par Phase

**Phase 1 — Baseline (geol4→geol7) :** 11.22 → 10.41 ft (−0.81 ft via features géophysiques)
- TDA features (offset typewell), GR proxys, slope TVT = utiles
- Analog OOF + gate = leakage/bruit → à éviter

**Phase 2 — Surface KNN (geol9→geol16) :** 10.41 → 10.39 ft (−0.02 ft, marginal)
- Per-well KNN ANCC/BUDA/ASTNU : corr=0.769 avec ANCC réel, MAE=68 ft
- Bug ANCC=NaN sur 7 puits : masquait le gain (geol13 vs geol14)
- Surface KNN per-well donne peu vs. perrow KNN

**Phase 3 — Perrow KNN + Pruning (geol15→geol18) :** 10.39 → 10.03 ft (−0.36 ft)
- Perrow KNN v4 (fold-safe, K=12, Z_minus_ANCC par position MD) = signal fort
- `row_cumsum_delta_tvt_knn` = **feature #1** par gain dans tous les runs post-geol18
- Pruning de 62 features (§9.2/9.3/9.4 GR+TVT slope hurt fold 0) = +0.07 ft

**Phase 4 — Géométrie (geol18→geol20) :** 10.03 → 9.91 ft (−0.12 ft)
- Tier1 : delta_Z, inclination, dTVT_dMD = utile
- Tier2 : dip_cross_traj, drill_dip_cos, rel_pos = utile mais diminishing returns
- Insight : ces features encodent la physique locale du forage

**Phase 5 — PF (geol23) :** 9.91 → 8.50 ft (−1.41 ft OOF global !)
- PF injecté comme features LGB (8 colonnes : pf_scale_3/5/8/12, pf_mean, pf_tvt_std, beam, pf_log_lik_mean)
- LGB absorbe le signal PF (corr(geol23_error, PF_error) = 0.801)
- Convergence très rapide : folds 1-4 stoppent à iter=167-403 (sur 1500 max)
- **Eval-only 9.862 ft** — encore pire que notre meilleure soumission PF (8.860 ft)

### Détail Per-Fold (Runs Clés)

```
         Fold0   Fold1   Fold2   Fold3   Fold4   → OOF Global
geol17:  11.577  9.293   9.749  10.852  10.300   → 10.390 ft
geol18:  11.515  9.037   9.283  10.270   9.811   → 10.029 ft  (+cumsum_delta_tvt)
geol19:  11.344  9.011   9.258  10.307   9.856   → 9.996 ft   (+géom Tier1)
geol20:  11.259  8.810   9.219  10.320   9.743   → 9.913 ft   (+géom Tier2)
geol22:  11.350  8.885   9.315  10.259   9.766   → 9.958 ft   (5000 rounds, pire!)
geol23:   9.780  7.834   7.730   9.130   7.795   → 8.502 ft   (+PF features)
```

**Fold 0 et Fold 3 persistamment difficiles** : high-anchor-RMSE folds, features LGB moins pertinentes.

---

## 5. Leçons par Bloc de Features

### ✅ Features qui Fonctionnent (Top par Gain, geol20)

| Rang | Feature | Gain relatif | Interprétation |
|------|---------|-------------|----------------|
| 1 | `perrow_row_cumsum_delta_tvt_knn` | 21.3% | Dérive TVT cumulée depuis voisins spatiaux |
| 2 | `anchor_known_frac_so_far` | 7.0% | Fraction de l'anchor déjà vue → confiance en base |
| 3 | `geol_tda_post_offset_mean` | 6.1% | Décalage moyen typewell dans zone eval |
| 4 | `geol_tda_offset_drift` | 5.9% | Drift du décalage typewell anchor→eval |
| 5 | `geol_anchor_tvt_nonlin` | 5.9% | Non-linéarité de TVT dans l'anchor |
| 6 | `X` | 4.6% | Position X (géographique) |
| 7 | `anchor_slope_last_10` | 4.2% | Pente locale TVT sur 10 derniers points |
| 8 | `perrow_row_Z_minus_EGFDL_knn` | 3.7% | Offset Z vs formation EGFDL voisins |
| 9 | `geol_tda_entropy_post` | 3.6% | Entropie du match typewell en eval |
| 10 | `geol_tda_post_offset_std` | 3.4% | Variabilité du décalage typewell eval |

### ✅ Features Géométriques (geol18-20)
- `delta_Z_since_PS` : chute verticale depuis le point de déviation
- `dTVT_dMD_inst` : taux instantané de changement TVT/MD
- `dip_cross_traj` : produit de la dip et de la direction de la trajectoire
- `drill_dip_cos` : cosinus entre direction de forage et dip plan
- `rel_pos_in_formation` : position relative dans la formation
- `running_dip_divergence` : accumulation de la divergence dip

### ❌ Features qui N'Aident Pas / Nuisent

| Feature | Raison |
|---------|--------|
| §9.2 GR features (eval_mean/std/p10/p90...) | NaN en anchor, hurt fold 0 |
| §9.3 Traj features (z_range_eval, xy_disp...) | NaN en anchor, hurt fold 0 |
| §9.4 TVT slope (slope_last20/50/100...) | NaN en anchor, hurt fold 0 |
| `gr_roll_*` (12 features) | 0.2% gain total — quasi-nuls |
| `GR` brut, `d_md`, `d_gr`, `seg_len`, `horiz_len` | Importance zéro |
| 6 surfaces parallèles `Z_minus_{BUDA,ASTNU...}` | Redondantes avec ANCC (même dip) |
| Analog OOF features | Leakage indirect (résidus vrais en train) |
| Gate model | Inefficace (+0.019 ft gain max) |
| anc_calibration_err (2-pass) | Leakage potentiel |
| cumsum_dANCC_knn | Exclu — moins utile que cumsum_delta_tvt |
| EGFDU/EGFDL/ASTNU/ASTNL knn_mean/std | Exclu — surfaces parallèles |

### Feature KNN #1 : `cumsum_delta_tvt_knn`
- Calcule la dérive TVT cumulée attendue à partir de K=12 voisins par XY
- Fold-safe (BallTree construit sur fold train uniquement)
- Correlation avec true_drift : +0.30 global, +0.24 en Q5
- Poids optimal standalone = 0.175 (LGB l'utilise en combinaison, gain réel >15%)

---

## 6. Diagnostic des Difficultés (Hard Wells)

### Anatomie de l'Erreur

**Source principale** : estimation spatiale d'ANCC/dip incorrecte
- Erreur croît avec la position dans le puits (Q0-20%: RMSE=0.71 ft → Q80-100%: RMSE=10.58 ft)
- Résidus = random walk → une erreur au PS se propage sans correction
- `ancc_minus_z_range` r=+0.487 avec RMSE des puits difficiles (variabilité ANCC = signal de difficulté)

### Les Deux Hypothèses pour les Type B

**H1 — Irréductible** (isolation géologique)
- Signature : mean_r faible avec voisins GR, pf_std élevé
- Le puits est dans un micro-faciès sans analogue dans le training set
- Aucune méthode ne peut prédire le TVT sans donnée de voisinage
- Exemples : `86454a6f` (mean_r=−0.04), `5f4d2a52` (multimodalité)

**H2 — Réparable** (typewell non-représentatif)
- Signature : best_r ≥ 0.65 avec au moins un voisin, pf_std élevé
- Le typewell global ne capture pas le comportement local
- D2D (Donor-to-Donor : remplacer le typewell par un analogue local) peut aider
- Exemples : `efe96181` (best_r=0.74), `91b301ce` (best_r=0.67)

### Routing Hard Fix (Testé)
- Meilleur gain avec routing dur (τ=15, δ=20) : **+0.059 ft** → 9.803 ft
- Routing soft apprend AUC=0.60 → gain marginal
- Conclusion : le routing ne scalé pas — Type B domine et est irréductible

---

## 7. Analyse PF vs LGB

### Performances Comparées (OOF eval-only sur 773 puits train)

| Modèle | RMSE eval-only | Note |
|--------|----------------|------|
| Anchor baseline | 15.58 ft | propagation constante |
| LGB geol20 seul | 11.48 ft | RMSE OOF puits train |
| PF seul (pf_scale_5) | 10.94 ft | per_row_pf_v1.csv |
| Blend fixe α=0.5 | 9.37 ft | geol20+PF |
| Blend optimal α=0.46 | 9.35 ft | geol20+PF (marginal amélioration) |
| Sigmoid blend | 9.23 ft | α variable par pf_tvt_std |
| LGB geol23 (PF en feature) | 9.86 ft | LGB absorbe PF mais pire que blend! |
| **PF+beam+selector (lb-8-860)** | **8.860 ft** | **LB réel sur 3 puits test** |

### Pourquoi LGB+PF < PF Seul sur le LB ?

1. Les 3 puits test sont **distribués différemment** des 773 puits train :
   - `000d7d20` est très facile (pf_std_med=0.53) — PF presque parfait
   - Puits train = mixture de faciles + difficiles → OOF LGB+PF = 9.23 ft

2. Le PF dans `lb-8-860` est **plus sophistiqué** que pf_scale_5 du CSV :
   - 256 seeds (vs CSV = 128 seeds?)
   - Beam search 14 configs
   - Selector par puits (scale + hold adaptatifs)
   - GR interpolation pour `000d7d20` (47% NaN GR)

3. LGB absorbe PF mais ne l'améliore pas : corr(geol23_error, PF_error) = 0.801 → même direction d'erreur

### KNN Spatial en Q5 (Test)
| Metric | Valeur |
|--------|--------|
| KNN_raw RMSE en Q5 | 35.9 ft (catastrophique) |
| KNN_calibré RMSE en Q5 | 21.1 ft |
| Poids KNN dans 3-way blend (geol20+KNN+PF) | **0.00** |
| Corrélation(KNN_drift, true_drift) en Q5 | +0.237 (positif, pas anti-corrélé) |

Conclusion : le gradient spatial KNN n'apporte aucune information au-delà de PF+LGB, même dans les zones PF-incertain.

---

## 8. État Actuel et Meilleure Soumission

### Silver Medal : `lb-8-860-rogii-sel15-256seeds.ipynb`
**Score LB = 8.860 ft — Médaille d'Argent**

Architecture pure PF :
```python
# Pour chaque puits test :
pf_by_scale = run_pf_lik_ensemble_scales(hw, tw, n_particles=500, n_seeds=256)
tvt_beam    = run_beam_ensemble(hw, tw)  # 14 configs beam search
selector    = per_well_code(n_eval, z_span)  # code 0-5
variant     = SELECTOR_BIN_VARIANTS[selector]  # ex: "pf_scale_5_hold_0.2"
final       = apply_selector_variant(variant, pf_by_scale, tvt_beam, last_known_tvt)
```

Détail par puits test :
| Puits | Code | Variant | n_eval | z_span |
|-------|------|---------|--------|--------|
| `000d7d20` | 0 | `pf_scale_5_hold_0.2` | 3,836 | 100.0 ft |
| `00bbac68` | 3 | `pf_scale_5_hold_0.15` | 6,014 | 176.5 ft |
| `00e12e8b` | 2 | `pf_scale_12_beam_0.2_hold_0.15` | 4,301 | 144.8 ft |

Le code = n_bin + 2×z_bin où :
- `n_bin = int(n_eval > 4840.0)`
- `z_bin = int(searchsorted([136.73, 185.51], z_span))`

### Artefacts LGB Disponibles
- `roiig_v15c_output_geol20/` — meilleur LGB sans PF (OOF=9.913 ft)
- `roiig_v15c_output_geol23/` — meilleur LGB avec PF (OOF=8.502 ft)
- `per_row_pf_v1.csv` — 5,092,255 lignes de prédictions PF
- `per_row_surface_knn_v5.csv` — 3,751,285 lignes de features KNN

---

## 9. Stratégie de Ciblage par Cas de Figure

### Taxonomie des Puits (4 Types)

```
                           PF confiant (pf_std < 1.76)
                           ┌─────────────────────────────┐
LGB bon (anchor_rmse < 8) │  TYPE 1 — Easy              │ → PF pur (pf_scale_5)
                           │  n=~170, RMSE~3-4 ft        │   ou PF+LGB blend α=0.14
                           └─────────────────────────────┘
                           
                           PF incertain (pf_std > 4.31)
                           ┌─────────────────────────────┐
LGB bon                   │  TYPE 2 — LGB-dominant      │ → LGB seul ou LGB+PF α=0.75
                           │  n=~380, RMSE~7-11 ft       │   (pf_std > 8 → LGB=0.82)
                           └─────────────────────────────┘
                           
                           PF confiant + LGB aveugle
                           ┌─────────────────────────────┐
anchor_rmse > 15           │  TYPE A — PF gagne          │ → PF pur, ignorer LGB
                           │  n=5, RMSE PF=7.1 ft        │
                           └─────────────────────────────┘
                           
                           PF incertain + LGB aveugle
                           ┌─────────────────────────────┐
anchor_rmse > 20           │  TYPE B — Irréductible      │ → Beam search + hold élevé
                           │  n=21, RMSE~50 ft           │   D2D pour H2 candidates
                           └─────────────────────────────┘
```

### Modèle Recommandé par Type

**TYPE 1 — Puits Faciles PF-Confiant**
- Signal : pf_tvt_std_median < 0.53 (Q1), pf_log_lik_mean > −0.05
- Modèle : PF pur (pf_scale_5) ou blend sigmoid avec α_LGB=0.14 (86% PF)
- Exemple test : `000d7d20`
- Gain possible sur OOF : déjà ~3.2 ft avec blend — difficile d'améliorer

**TYPE 2 — Puits LGB-Dominant (PF incertain)**
- Signal : pf_tvt_std_median > 4, pf_log_lik_mean entre −0.08 et −0.05
- Modèle : LGB geol20 avec poids PF réduit (α_LGB=0.75-0.82)
- Pour pf_std > 6.95 (Q5) : α_LGB = 0.82 (clamp)
- Exemple test : sections Q3-Q5 de `00e12e8b`

**TYPE A — Hard PF-Gagnant (LGB aveugle)**
- Signal : pf_tvt_std bas, pf_log_lik haut, anchor_rmse > 15
- Modèle : PF pur — LGB est contre-productif ici
- 5 puits train identifiés, pas encore classifiés pour puits test

**TYPE B H2 — Hard Réparable (GR match partiel)**
- Signal : pf_std > 10, best_r > 0.65 avec au moins un voisin, mean_r > 0.25
- Modèle : D2D (typewell remplacé par typewell du puits voisin le plus corrélé)
- Candidats train : efe96181 (best_r=0.74), 91b301ce (best_r=0.67)
- `00bbac68` test : possible H2 (pf_std=4.14, log_lik=−0.112) → tester D2D

**TYPE B H1 — Hard Irréductible**
- Signal : pf_std > 8, mean_r < 0.1, log_lik < −0.12
- Modèle : aucun modèle ne peut améliorer → fallback sur base_anchor ou hold élevé
- Puits 86454a6f (mean_r=−0.04), 5f4d2a52 (multimodalité)

### Plan d'Attaque pour Passer en Or

**Priorité 1 — Améliorer `00bbac68` (42% du score LB)**
1. Tester `pf_scale_12_beam_0.2_hold_0.15` (actuellement utilisé pour `00e12e8b`)
2. Tester D2D si un puits train corrélé existe à <5 km
3. Tester hold weight plus élevé (0.20-0.25) pour sections Q5

**Priorité 2 — Validation OOF**
- Sélectionner puits train similaires à `00bbac68` (n_eval > 4840, z_span > 136)
- Tester nouvelles variantes selector sur ces puits en OOF
- Mesurer gain avant de soumettre

**Ne Pas Faire**
- Soumettre geol20/geol23 LGB seul → pire que 8.860 ft
- Soumettre blend LGB+PF → OOF=9.23 ft, probablement pire sur test
- Augmenter rounds LGB (geol24) → LGB a déjà absorbé le signal PF à 942 iter

---

## 10. Ce Qui Ne Marche Pas

| Approche | Résultat | Raison |
|----------|----------|--------|
| Gate model (LGB/HGBT sur gamma oracle) | +0.019 ft max | C4 wells indétectables |
| anc_calibration_err en 2-pass | Leakage risqué | Dépend des preds OOF précédentes |
| §9.2 GR eval features | Hurt fold 0 | NaN dans anchor → imputation bruyante |
| D2C (256 seeds LGB) | Non testé, non pertinent | PF déjà à 256 seeds |
| Routing hard (τ=15, δ=20) | +0.059 ft | Type B irréductible domine |
| Routing soft (learned router) | +0.127 ft | AUC=0.60 insuffisant |
| KNN spatial drift en Q5 | 0.00 poids optimal | Corrélation=0.24, bruit dominant |
| geol24 (rounds=5000 avec PF) | Non testé | LGB a déjà convergé à 167-403 iter |
| C_well Ridge | Marginal négatif | geol23 meilleur sans C_well Ridge |
| Surface KNN per-well | +0.02 ft | Trop grossier (une valeur par puits) |
| Analog OOF features | Leakage | Utilise résidus OOF comme feature |

---

## Appendice : Paramètres Pipeline Standard

```python
# roiig_v15c_optimized.py — Config de référence (geol20)
LGB_PARAMS = dict(
    objective='regression', metric='rmse',
    learning_rate=0.035, num_leaves=128,
    feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
    min_data_in_leaf=80, lambda_l2=3.0,
    seed=42, num_threads=12
)
rounds=1500, early_stop=120
residual=True  # prédit TVT - base_anchor
n_splits=5, KFold(shuffle=True, seed=42)
```

```python
# Sigmoid blend (a=-0.773, b=0.071)
# alpha = poids LGB; (1-alpha) = poids PF
alpha_LGB = sigmoid(-0.773 + 0.071 * pf_tvt_std)
# Q1 (pf_std=0.5) → alpha=0.324 → PF reçoit 67.6%
# Q5 (pf_std=10)  → alpha=0.485 → PF reçoit 51.5%
# Clamp 00bbac68 Q5 (pf_std>6.95) → alpha=0.82
```

```python
# lb-8-860 — Sélecteur par puits
SELECTOR_N_EVAL_THRESHOLD = 4840.0
SELECTOR_Z_SPAN_THRESHOLDS = (136.73, 185.51)
SELECTOR_BIN_VARIANTS = {
    0: "pf_scale_5_hold_0.2",
    1: "pf_scale_3_hold_0.15",
    2: "pf_scale_12_beam_0.2_hold_0.15",
    3: "pf_scale_5_hold_0.15",
    4: "pf_scale_5_beam_0.05_hold_0.05",
    5: "pf_scale_12_beam_0.2_hold_0.05",
}
```
