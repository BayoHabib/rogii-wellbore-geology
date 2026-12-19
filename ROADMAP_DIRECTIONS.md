# ROGII Wellbore Geology Prediction — Roadmap des directions à explorer

## Contexte du problème

**Compétition Kaggle** : prédire le TVT (True Vertical Thickness) pour les sections horizontales de puits de forage pétrolier.

**Identité fondamentale découverte** :
```
TVT = ANCC − Z + C_well
```
- `ANCC` : profondeur de la surface géologique de référence (Formation Niobrara) à chaque point du puits — varie par ligne
- `Z` : profondeur verticale mesurée — connue exactement
- `C_well` : constante structurale par puits (position du puits dans le champ) — scalaire à estimer

**Conséquence** : le problème se décompose en deux sous-problèmes indépendants :
1. Estimer ANCC(X, Y, Z, MD) — surface géologique continue
2. Estimer C_well — scalaire par puits (673 puits d'entraînement)

**Oracle** : si ANCC vrai est utilisé directement → RMSE = 0.007 ft. Notre RMSE actuel = 9.913 ft. Toute l'erreur vient de l'estimation de ANCC et C_well.

---

## État actuel

### Runs complétés

| Run | RMSE OOF | Delta | Contenu |
|-----|----------|-------|---------|
| geol11 | 10.608 ft | baseline | Features de base |
| geol17 | 10.390 ft | −0.218 | perrow KNN v4 + nettoyage features |
| geol18 | 10.029 ft | −0.361 | cumsum_delta_tvt (ΔTVT = ΔANCC − ΔZ) |
| geol19 | 9.996 ft | −0.033 | Géométrie Tier1 (dip, trajectoire) |
| geol20 | 9.913 ft | −0.083 | Géométrie Tier2 (drill_dip_cos, rel_pos, running_dip_divergence) |
| geol21 | 9.926 ft | +0.013 | Tier3 anchor reliability (rounds insuffisants → non-convergence) |

### En cours

| Run | Config | ETA | Objectif |
|-----|--------|-----|---------|
| **geol22** | geol21 + D1(c_well_est) + C_well Ridge(R²=0.993) + rounds=5000 | ~2h | Valider D1 + C_well |
| **PF v1** | Particle Filter 64 seeds × 200 particles × 773 puits | ~1h | CSV per_row_pf_v1.csv |

### Leader board
- Notre meilleur : **9.913 ft** (geol20)
- LB leader : **8.860 ft** (particle filter pur + beam search)
- Écart à combler : **1.05 ft**

---

## Architecture pipeline actuel

```
horizontal_well.csv + typewell.csv
        ↓
[v16_compute_perrow_surface_knn.py]   KNN (X,Y) ou (X,Y,GR) BallTree → per_row_surface_knn_v5/v6.csv
[v17_compute_pf_predictions.py]       Particle Filter + Beam Search   → per_row_pf_v1.csv
        ↓
roiig_v15c_optimized.py
  ├── Section 2b3 : KNN features (perrow_row_Z_minus_ANCC_knn, ANCC_knn_std, ...)
  ├── Section 2b5 : Géométrie Tier1/2/3 (cumsum_delta_tvt, dip_cross_traj, ...)
  ├── Section 2b6 : D1 anchor calibration (perrow_c_well_est, perrow_tvt_knn_calib)
  ├── Section OOF : C_well Ridge model (perrow_c_well_pred, perrow_tvt_cwell_pred)
  └── LightGBM résiduel (prédit correction à base_anchor)
```

---

## Roadmap Direction 1 — Feature Engineering (court terme)

*Principe : améliorer l'estimation de ANCC et C_well via des features handcrafted.*

### D1A — KNN avec dimension GR (A1 du roadmap ANCC)
**Statut** : CSV v6 généré, test geol23 planifié
**Idée** : BallTree 3D (X, Y, GR_normalisé) sélectionne des voisins géologiquement similaires (même faciès) plutôt que juste spatialement proches.
**Gain attendu** : +0.1 à 0.3 ft (si GR encode bien la position stratigraphique)

### D1B — KNN multi-échelle (C1)
**Statut** : À faire
**Idée** : K=10 (local, capture structure fine) + K=50 (régional, capture tendance de champ). Le résidu local−régional = anomalie structurale locale (signal faille/anticlinal).

### D1C — IDW pondéré + fit quadratique (B1, B2)
**Statut** : À faire
**Idée** : Remplacer la moyenne uniforme par `w_i = 1/d_i²`. Le fit quadratique pondéré donne un gradient local plus précis que le fit non-pondéré actuel.

### D1D — Auto-calibration D2 (variance de l'offset anchor)
**Statut** : À faire
**Idée** : `std(TVT_anchor + Z_anchor)` = non-planéité de la surface ANCC dans la zone anchor → signal d'incertitude sur C_well. Wells avec forte variance = surface irrégulière.

### D1E — Réintroduire EGFDU / EGFDL (épaisseur inter-formation)
**Statut** : Exclu actuellement (redondant en KNN_mean), mais à reconsidérer comme ratio
**Idée** : `(Z − ANCC) / (ANCC − BUDA)` = position relative dans la formation. Déjà implémenté comme `rel_pos_in_formation`.

---

## Roadmap Direction 2 — Particle Filter (moyen terme)

*Principe : naviguer la courbe GR du puits en la comparant au typewell pour estimer TVT séquentiellement.*

### D2A — PF comme features LGB (geol23)
**Statut** : En préparation (CSV PF v1 en calcul)
**Features** :
- `perrow_pf_pf_scale_5` : estimation TVT pondérée (scale=5)
- `perrow_pf_pf_tvt_std` : spread des seeds = incertitude per-row
- `perrow_pf_beam` : beam search déterministe (14 configs)
- `perrow_pf_pf_log_lik_mean` : qualité du matching GR/typewell (per-well)
- `perrow_pf_residual` : pf_scale_5 − base_anchor (déplacement relatif)
**Gain attendu** : 0.3 à 0.7 ft

### D2B — PF comme prédicteur primaire + LGB pour résidus
**Statut** : À tester après D2A
**Architecture** :
```
TVT_pred = PF_scale_8 + LGB(features, target = TVT_true − PF_scale_8)
```
LGB prédit les résidus du PF au lieu du résidu anchor. Si le PF est déjà proche, les résidus sont plus petits et plus faciles à apprendre.

### D2C — Augmentation du PF (256 seeds × 500 particles)
**Statut** : À faire si D2A montre un gain
**Note** : Augmenter de 64→256 seeds améliore la couverture de l'espace d'états. ETA ~3h pour 773 puits.

### D2D — PF avec typewell personnalisé par zone géologique
**Statut** : À analyser
**Idée** : Le typewell unique peut être sous-optimal pour les puits qui forent dans une zone géologiquement différente. Sélectionner le typewell le plus similaire (par profil GR anchor) parmi plusieurs typewells.

---

## Roadmap Direction 3 — Deep Learning (moyen/long terme)

*Principe : apprendre les relations non-linéaires que le feature engineering ne capture pas.*

### D3A — TCN/LSTM hybride (le plus pratique)
**Idée** : Entraîner un réseau séquentiel sur chaque puits individuellement (zone anchor = supervision, zone eval = prédiction).
```
Input  : [GR_t, Z_t, dZ/dMD_t, MD_t]  (séquence causale)
Output : TVT_t
Entrainement : sur la zone anchor de chaque puits
Prédiction   : sur la zone eval
```
Ce modèle est l'analogue DL du particle filter. Il apprend la vraisemblance GR→TVT depuis les données au lieu de la fixer à une Gaussienne.
**Avantage** : capture les non-linéarités du GR que la Gaussienne PF rate.
**Risque** : overfitting si peu de données anchor.

### D3B — Transformer GR↔typewell (le plus ambitieux)
**Architecture** :
```
Encoder  : séquence puits horizontal [GR, Z, dMD] → attention causale
Cross-attn : attend la courbe typewell [GR_tw, TVT_tw]
Decoder  : prédit TVT row-by-row
```
Le cross-attention apprend à aligner GR horizontal avec GR typewell — exactement ce que le PF fait via vraisemblance Gaussienne, mais de façon entièrement apprise.
**Avantage** : alignment multi-modal possible (le GR peut matcher le typewell en plusieurs endroits).
**Contrainte** : dataset de 773 puits est petit pour un Transformer — régularisation forte nécessaire.

### D3C — GNN pour interpolation spatiale de C_well
**Architecture** :
```
Nœuds  : puits (features = X, Y, GR_mean, anchor_slope, ...)
Arêtes : K=10 voisins spatiaux
Target : C_well = mean(TVT_anchor + Z_anchor)
```
Le GNN apprend à agréger l'information des voisins de façon non-linéaire. Peut apprendre à **ignorer les voisins de l'autre côté d'une faille** (ce que le KNN fixe ne peut pas faire).
**Avantage vs KNN** : agrégation adaptative, encodage de la topologie du champ.

### D3D — Neural Process pour incertitude sur C_well
**Idée** : Prédire une distribution P(C_well | contexte voisins) plutôt qu'un scalaire.
```
Context  : {(X_i, Y_i, C_well_i)} pour les puits voisins → embedding
Target   : P(C_well_new) = N(μ, σ²)
```
μ et σ² deviennent des features dans LGB.

---

## Roadmap Direction 4 — Modèles Physiques / Probabilistes (long terme)

*Principe : encoder les contraintes physiques de la géologie directement dans le modèle.*

### D4A — Neural ODE pour la dynamique TVT (priorité haute)
**Idée** : Le PF utilise une transition fixée (momentum=0.998). Un Neural ODE apprend cette dynamique depuis les données.
```
d(TVT + Z)/dMD = f_θ(GR, Z, dZ/dMD, GR_typewell[TVT])
```
- Condition initiale : dernier TVT connu (zone anchor)
- `f_θ` entraîné sur 773 puits (zone anchor = données)
- Intégration RK45 depuis last_MD jusqu'à fin du puits

**Avantage vs PF** : le drift est appris depuis les données. Le PF suppose que la vitesse d'évolution de TVT est quasi-constante (momentum=0.998). Le Neural ODE peut apprendre que le drift varie avec le GR ou la géométrie du forage.

### D4B — Kriging ordinaire pour ANCC (B4 du roadmap)
**Idée** : Remplacer le KNN par un Kriging géostatistique. Le Kriging est l'interpolateur BLUP (Best Linear Unbiased Predictor) pour les processus stationnaires.
```
ANCC(x_0) = Σ λ_i · ANCC(x_i)
avec λ optimal selon le variogramme γ(h) ajusté sur les données
```
**Avantage** : minimise la variance d'estimation, donne une variance de prédiction (incertitude calibrée), encodage de la continuité géologique.
**Implémentation** : `scikit-learn` n'a pas de Kriging — utiliser `pykrige` ou `gstools`.

### D4C — PINN pour surface ANCC 3D
**Idée** : Réseau de neurones avec terme de régularisation physique.
```
L_total = L_données + λ₁·L_lissage + λ₂·L_GR

L_données  = Σ ||ANCC_prédit(X_i,Y_i,Z_i) − ANCC_vrai||²
L_lissage  = ||∇²_XY ANCC||²   (surface harmonique = continuité géologique)
L_GR       = ||GR_obs − GR_typewell(TVT_prédit)||²   (contrainte GR/typewell)
```
Ce que le PINN apporte que le KNN ne peut pas : les **discontinuités** (failles) peuvent être encodées comme contraintes de saut, et la **continuité géologique** est imposée analytiquement plutôt qu'approximée.

### D4D — Modèle espace-état bayésien (Kalman/UKF)
**Idée** : Variante déterministe du PF. Unscented Kalman Filter pour l'état (TVT+Z, rate).
**Avantage vs PF** : pas de variance stochastique entre runs, déterministe, plus rapide.

---

## Matrice de priorité

| Direction | Impact estimé | Effort | Risque | Priorité |
|-----------|---------------|--------|--------|---------|
| D2A — PF features LGB (geol23) | 0.3–0.7 ft | Faible (CSV prêt) | Faible | **1 — IMMÉDIATE** |
| D1A — KNN+GR v6 (geol24) | 0.1–0.3 ft | Faible (CSV prêt) | Faible | **2 — IMMÉDIATE** |
| D1B — KNN multi-échelle | 0.1–0.2 ft | Moyen | Faible | **3 — Court terme** |
| D2B — PF comme prédicteur primaire | 0.3–0.5 ft | Moyen | Moyen | **4 — Court terme** |
| D3A — TCN/LSTM hybride | 0.3–0.7 ft | Moyen | Moyen | **5 — Moyen terme** |
| D4A — Neural ODE | 0.2–0.5 ft | Moyen | Moyen | **6 — Moyen terme** |
| D4B — Kriging ANCC | 0.5–1.0 ft | Fort | Faible | **7 — Moyen terme** |
| D3B — Transformer GR↔typewell | 0.5–1.5 ft | Très fort | Élevé | **8 — Long terme** |
| D3C — GNN pour C_well | 0.2–0.4 ft | Fort | Moyen | **9 — Long terme** |
| D4C — PINN surface ANCC | 0.5–1.0 ft | Très fort | Élevé | **10 — Long terme** |

---

## Plan de runs immédiat

```
geol22  [EN COURS]  : geol21 + D1(c_well_est) + C_well Ridge
                      → verdict sur D1 et C_well

geol23              : geol22 + CSV v6 (KNN+GR) + PF features
                      → test A1 + D2A combinés
                      → commande :
                        python roiig_v15c_optimized.py
                          --perrow-knn-csv per_row_surface_knn_v6.csv
                          --pf-csv per_row_pf_v1.csv
                          --rounds 5000 --early-stop 250 --residual
                          --no-geol7-feats --experiments all_core

geol24 (si D2A positif) : augmenter PF à 256 seeds + ajouter B1/B2 (IDW)
```

---

## Questions ouvertes pour ChatGPT

1. **Neural ODE vs Particle Filter** : le Neural ODE apprend f_θ sur la zone anchor des 773 puits. Est-ce suffisant comme signal d'entraînement (anchor = ~30% des données) ? Comment régulariser pour éviter l'overfitting inter-puits ?

2. **PINN avec discontinuités** : comment encoder une faille géologique (saut de ANCC) comme contrainte dans un PINN ? La discontinuité est détectable dans les données (résidu anchor élevé) mais sa localisation géographique est inconnue.

3. **Transformer avec séquences de longueurs variables** : chaque puits a un nombre de lignes différent (~4000–8000). Architecture recommandée ? Positional encoding basé sur MD (continu) plutôt que position discrète ?

4. **Hybridation PF + Neural ODE** : peut-on utiliser un Neural ODE comme modèle de transition dans un particle filter, en remplaçant le terme momentum fixé ?

5. **Label shift entre folds** : les 5 folds sont définis géographiquement (puits dans des zones spatiales différentes). Comment ce shift de distribution affecte-t-il l'apprentissage du GNN et du Transformer ?
