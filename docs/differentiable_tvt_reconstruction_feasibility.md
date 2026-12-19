# Audit de faisabilite - reconstruction differentiable TVT/GR

Date : 2026-07-23

## Verdict

La formulation est techniquement faisable et fournit un bon objectif de
raffinement local. Elle n'est pas suffisamment identifiable pour predire et
selectionner seule une trajectoire TVT globale.

Elle doit etre integree comme decodeur differentiable et comme energie
auxiliaire du matcher actuel, pas comme remplacement du volume MD x TVT ni du
maintien de plusieurs branches candidates.

## Controles executes

### Compatibilite des donnees

Audit sur les 155 puits OOF du fold 0 :

- 155/155 charges sans erreur ;
- masque visible prefixe sur 155/155 ;
- grille Typewell strictement croissante sur 155/155 ;
- TVT vrai conserve uniquement comme cible dans la region future.

### Differentiabilite

Le chemin suivant a ete execute avec autograd :

```text
u -> v_max * tanh(u) -> cumsum(delta_MD * v) -> TVT -> interpolation -> GR -> loss
```

Le gradient existe, reste fini, traverse l'interpolation lineaire et conserve
exactement le point d'ancrage. L'interpolation est piecewise differentiable par
rapport aux requetes TVT.

### Overfit synthetique

Une trajectoire generee par vitesse integree a ete reconstruite uniquement par
la loss GR :

```text
loss GR initiale          0.177839
loss GR finale            0.0000157
RMSE TVT final            1.129 ft
```

La reconstruction s'optimise donc facilement, mais une loss GR presque nulle
n'implique pas un TVT exact.

### Identifiabilite sur GR reel

Pour chaque puits OOF, la trajectoire vraie a ete injectee parmi 511 aliases
continus et ancres : petites translations, drifts, courbures, oscillations et
deformations lisses. Les signaux Typewell projetes ont ete compares au GR
observe.

```text
loss           verite top-1  verite top-5  RMSE TVT selectionne
value              68.4 %        89.7 %          2.58 ft
NCC                70.3 %        92.3 %          2.60 ft
gradient            5.8 %        17.4 %         28.85 ft
multiscale         70.3 %        92.3 %          2.60 ft
combinaison        69.7 %        91.0 %          2.50 ft
```

La mediane de la selection combinee est exacte, mais le p95 atteint 4.60 ft et
le pire puits 24.89 ft. Le terme de derivee propose est nettement nuisible et
ne doit pas recevoir un poids positif important sans nouvelle justification.

Lorsque la cible est le signal canonique exact `Typewell(TVT_true)`, la verite
est classee premiere dans 100 % des puits. Ce controle est attendu mais ne
represente pas l'inference reelle : le signal canonique est inconnu.

## Diagnostic mathematique

Pour une interpolation locale lineaire, le gradient suit approximativement :

```text
d GR_hat_i / d u_j
  = GR_Typewell'(TVT_i)
    * delta_MD_j
    * v_max * sech(u_j)^2
    * 1[j <= i]
```

Consequences :

- gradient faible ou nul dans les portions Typewell plates ;
- plusieurs minima dans les motifs GR repetitifs ;
- saturation possible de `tanh` ;
- couplage triangulaire de tous les increments passes avec les points futurs ;
- accumulation des petites erreurs sur les longues zones cachees.

Une courbure quadratique renforce en plus le biais vers les trajectoires
plates, deja observe dans les audits PF.

## Formulation bonifiee

Le matcher actuel conserve son volume de vraisemblance :

```text
(GR_h, Typewell, XY, ancre)
  -> logits MD x TVT, probabilites, entropie, GR_canon_hat
```

Le nouveau decodeur raffine plusieurs trajectoires PF :

```text
TVT_hat_m(i) = TVT_PF_m(i)
             + cumsum(delta_MD * v_corr * tanh(u_m))(i)
```

Il ne predit pas une trajectoire absolue unique. Chaque branche complete recoit
une energie :

```text
E_m = lambda_like * sum_i q_i * -log p_i(TVT_hat_m(i))
    + lambda_rec  * sum_i q_i * rho(Typewell(TVT_hat_m(i)) - GR_canon_hat_i)
    + lambda_phys * R(TVT_hat_m)
    + lambda_range * L_range
```

`q_i` est une precision locale de matching issue de l'entropie, de la marge
entre modes, de la stabilite multi-echelle et de la qualite GR. La loss sur le
GR observe reste auxiliaire et conditionnee par cette qualite.

Une loss listwise supervisee est indispensable :

```text
Q_m proportional exp(-RMSE(TVT_m, TVT_true) / sigma)
L_rank = -sum_m Q_m * log P_model(m)
```

La regularite doit etre robuste (`Huber` ou variation totale sur les changements
de vitesse), afin d'autoriser des coins geologiques. La decision finale utilise
la branche MAP complete, jamais l'esperance de modes incompatibles.

## Strategie d'entrainement recommandee

1. Geler les encodeurs et le readout du matcher actuel.
2. Entrainer le raffineur residuel et le ranker sur banques PF avec
   `L_TVT + L_rank + L_anchor + L_range`.
3. Introduire faiblement la reconstruction canonique ; exclure d'abord la loss
   de derivee.
4. Degeler seulement les dernieres couches du volume de matching avec un faible
   learning rate.
5. Selectionner par RMSE TVT pooled, p90/p95, regret par rapport a l'oracle de
   banque et nombre d'erreurs catastrophiques.

Les donnees synthetiques doivent partir de vrais Typewells et des transformations
geologiques/instrumentales deja implementees. Le generateur sinusoidal simple
reste uniquement un test unitaire.

## Artefacts

- `experiments/audit_differentiable_tvt_reconstruction_feasibility.py`
- `outputs/differentiable_tvt_feasibility_oof155_hard/summary.json`
- `outputs/differentiable_tvt_feasibility_oof155_hard/per_well.csv`
- `outputs/differentiable_tvt_feasibility_oof155_hard/identifiability.png`

