# Kaggle Event Matching Training

## Objectif

Entrainer sur Kaggle le pipeline actuel de correspondance d'evenements GR:

1. detecter les evenements GR dans l'horizontal et le typewell;
2. construire les paires candidates horizontal/typewell;
3. entrainer le scoreur HGB en OOF par puits;
4. optionnellement entrainer le `EventPairMatcher` neural en OOF sur les memes paires;
5. optionnellement scorer les paires test.

Le HGB reste le baseline robuste actuel sur donnees reelles. Le neural est a
considerer comme experience de representation learning: il marche sur
synthetique, mais son v0 n'a pas encore depasse le HGB sur train reel.

## Commande Kaggle recommandee

Depuis la racine du repo dans Kaggle:

```bash
python -u experiments/run_kaggle_event_matching_training.py \
  --out-root /kaggle/working/event_matching_training \
  --jobs 4 \
  --max-wells 0 \
  --folds 5 \
  --with-test \
  --run-neural \
  --neural-epochs 10 \
  --neural-patience 3 \
  --neural-batch-size 512 \
  --max-negatives-per-event 8
```

`--max-wells 0` signifie tous les puits disponibles.

Pour un smoke test Kaggle plus court:

```bash
python -u experiments/run_kaggle_event_matching_training.py \
  --out-root /kaggle/working/event_matching_smoke \
  --jobs 4 \
  --max-wells 80 \
  --folds 5 \
  --run-neural \
  --neural-epochs 4 \
  --neural-patience 2
```

## Sorties principales

```text
/kaggle/working/event_matching_training/
  event_pairs_train/
    real_pair_candidates.csv
    real_cascade_summary.csv
    summary.json
  event_pairs_test/
    real_pair_candidates.csv
    summary.json
  hgb_event_scorer/
    oof_pair_predictions.csv
    oof_fold_metrics.csv
    feature_importance_permutation.csv
    test_scored_pair_candidates.csv
    summary.json
  event_pair_matcher_oof/
    real_oof_pair_predictions.csv
    real_oof_fold_metrics.csv
    summary.json
```

## Criteres de lecture

Comparer dans `summary.json`:

```text
model_prob_top1 / top3 / top5
score_top1 / top3 / top5
model_prob_top1_abs_tvt_error
score_top1_abs_tvt_error
```

Le score appris est utile seulement si:

```text
model_prob_top1 > score_top1
model_prob_top3 > score_top3
model_prob_top1_abs_tvt_error < score_top1_abs_tvt_error
```

Pour l'instant, le HGB est le garde-fou. Le neural doit etre juge contre lui,
pas seulement contre le score manuel.

## Reprise sans recalcul

Si une etape a deja produit ses CSV, relancer avec:

```bash
python -u experiments/run_kaggle_event_matching_training.py \
  --out-root /kaggle/working/event_matching_training \
  --reuse \
  --with-test \
  --run-neural
```

## Notes

- Les chemins Kaggle sont detectes automatiquement si le dataset est monte sous
  `/kaggle/input/rogii-wellbore-geology-prediction`.
- Le HGB tourne CPU.
- Le neural utilise `cuda` automatiquement si un GPU Kaggle est active.
- Les labels d'alignement utilisent `TVT` uniquement en train/OOF pour evaluer
  la correspondance. Le test est seulement score, sans label.
