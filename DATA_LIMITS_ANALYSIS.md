# Limites des données — ROGII Wellbore TVT Prediction

*Synthèse de l'analyse approfondie (session 2026-06-20/21). Chaque limite est mesurée, pas supposée.*

---

## 0. Structure du problème (acquis fondamental)

- **`TVT = ANCC(x,y) − Z + C`**, exact (résidu de C par puits ~0.01 ft). C constant par puits, varie 9603–12469 ft entre puits.
- **Les 6 surfaces (ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA) sont PARFAITEMENT parallèles** (épaisseurs inter-surfaces std = 0.00) → il n'y a qu'**UNE forme de surface** + 5 offsets constants.
- **Z est mesuré exactement.** Donc toute l'erreur de TVT vient de l'estimation de la **surface** `ANCC(x,y)+C` (= `pos`).
- **(x,y) sont de vraies coordonnées géoréférencées** (Texas SP South Central NAD27, prouvé par R²=0.916 du pendage planaire 193 ft/mi vers le SE). Champ 33×24 mi, pads denses (voisin médian 478 ft au heel).
- **Le « test » fourni (3 puits) = 3 puits d'entraînement** avec TVT caché (artefact de packaging) ; le vrai test est côté serveur.

Décomposition observable : **`GR_horizontal(MD) = typewell_GR(TVT) + R(position)`**, où R est le faciès latéral. Deux inconnues (TVT, R), une équation → **sous-déterminé** = source de toutes les limites.

---

## 1. LIMITE — Aliasing de la vraisemblance GR (le mur de sélection)

La vraisemblance du PF est **par-valeur** : `L(TVT) ∝ exp(−½·((GR_obs − typewell_GR(TVT))/gs)²)`.

- Le typewell GR(TVT) est **non-monotone** (cyclicité géologique : alternances shale/calcaire) → une valeur de GR matche **plusieurs** TVT.
- **Mesuré** (bande ±20 ft, gs≈10) : la vraisemblance par-ligne a **9 modes** ; la vraie TVT n'est le max global que **16%** du temps.
- Une **signature longue** lève l'ambiguïté : fenêtre 5 ft → 93% de « jumeaux » ; 30 ft → 5% ; 60 ft → 2% (quasi-unique). La vraie TVT est dans les candidats à 99% (problème de SÉLECTION, pas d'information).
- **MAIS la vraisemblance-forme (fenêtrée) est NON-MARKOVIENNE** (dépend de la trajectoire), incompatible avec le resampling du PF. Tentatives : PF markovien (échoue), importance-sampling sur chemins (variance explosive), BiGRU séquentiel (a *hedgé* — prédit la moyenne). **Même un modèle non-markovien idéal ne l'extrait pas.**

→ **Le GR localise à ~un banc près, jamais la position fine. La continuité (PF) sélectionne, mais reste plafonnée par cet aliasing.**

---

## 2. LIMITE — Le faciès latéral R (le mur irréductible, mesuré)

`R = GR_horizontal − typewell@vrai-TVT`. Caractérisé sur 300 puits :

- **Pas un offset de calibration** : moyenne par puits = −1.1 (std inter-puits 1.7). **Le GR est déjà bien calibré au typewell** — aucun décalage d'outil. (La calibration affine est donc inutile.)
- **Pas du bruit blanc** : autocorr lag-1 = 0.88. C'est un **champ lisse**.
- **Amplitude std ≈ 11** = exactement le `gs` irréductible de la vraisemblance.
- **Longueur de corrélation ≈ 50 ft** (ACF : 1ft→0.96, 20ft→0.49, 50ft→0.23, 100ft→0.10).
- **Cohérence spatiale 3D** (points proches en (x,y,TVT), puits différents) : **+0.39 à <50 ft**, ~0 au-delà (50-200ft : +0.04).

→ **R est un VRAI champ géologique 3D lisse de longueur 50 ft — pas du bruit.** C'est le caractère de la roche qui varie graduellement latéralement.

---

## 3. LIMITE — Sous-échantillonnage (la cause UNIFIANTE)

C'est le cœur. R (et la structure fine) sont **lisses à ~50 ft**, mais :

- Les puits sont des **lignes 1D** dans un champ 3D. Espacement >> 50 ft dans l'espace (x,y,TVT).
- **Seulement ~1% des points eval ont un voisin d'un autre puits à <50 ft** (en 3D).
- Donc le transfert inter-puits moyen de R/dérive ≈ **0.067** (dominé par les points sans voisin proche), bien que le champ soit *localement* cohérent (0.39 à <50 ft).

→ **L'information (faciès, structure fine) EXISTE et est lisse, mais à 50 ft, et les puits l'échantillonnent à >>50 ft.** Le mur n'est ni du bruit, ni un défaut de modèle : c'est un **déficit d'échantillonnage** mesuré (50 ft de corrélation vs >>50 ft d'espacement).

---

## 4. LIMITE — Le PF est une troncature au 1ᵉ ordre (la dérive)

Formulation du PF (`v17_compute_pf_predictions.py`) : état `(pos=TVT+Z, rate=d(pos)/dMD)` ; `rate_i = 0.998·rate_{i-1} + 0.002·ε` (momentum 0.998 → rate quasi-constant) ; `pos` intègre ; `TVT = pos − Z`.

- **Le PF modélise la surface au 1ᵉ ordre** (niveau + pente constante de l'ancre). La dérive = **le terme d'ordre ≥2 (courbure)** tronqué : `dérive(MD) = ∫(rate_PF − pente_vraie)ds ≈ −½·κ·ΔMD²`.
- **Vérifié** : la dérive est captée par un polynôme bas-ordre (deg2-3 : 56-87% de variance). Autocorr du résidu = 1.0 (dérive lisse). ~12 ft heel→toe (mid), 32 ft (hard).
- **La vraie pente varie de ~40%** (r_std/mean=0.40, autocorr 1.0) → l'hypothèse « rate constant » est FAUSSE, et sa variation EST la dérive (drift_implied 13 ft ≈ dérive réelle).
- **MAIS le processus AUTORISE la variation** (AR(1) std stationnaire 0.032 > vraie 0.017). Le PF n'en produit que 0.0076, mal-phasée (corr 0.39 avec la vraie pente). **C'est l'OBSERVATION (GR aliasé) qui ne peut pas piloter la pente, pas le processus.** Le momentum 0.998 est une régularisation délibérée (sinon le GR aliasé ferait exploser à ±40-59 ft, mesuré).

→ **Monter d'un ordre n'aide pas : l'ordre du modèle est limité par l'ordre que l'observation peut contraindre, et le GR ne contraint fiablement que le 1ᵉ ordre.**

---

## 5. LIMITE — La structure encadre, mais le GATE est le goulot (et l'oracle est un mirage)

Pipeline déployé : `final = selector_base + alpha·clip(struct − sel, ±12)`, `struct = 0.5(IDW+TIN)`, `alpha∈[0,1]` appris (oracle = `(y−sel)/delta`).

- **La structure ENCADRE la vérité** : avec l'oracle alpha, plafond **4.94 (uncapped)** vs déployé 8.75 vs sel_base 10.06. La dérive EST rattrapable via la structure (BiGRU −0.215 OOF, hard −0.71, le prouve).
- **Contre-intuitif** : la struct basique `0.5(IDW+TIN)` (précision brute 16.3, pire qu'ANCC_k 10.7) a un **meilleur plafond oracle** (4.94 vs 7.53) — parce qu'elle *bracket* y (dépasse dans le bon sens) plus souvent.
- **MAIS `corr(alpha_appris, alpha_oracle) = 0.34`** → **l'oracle 4.94 est un MIRAGE** (utilise la vérité). L'alpha = *où est y entre sel et struct* = la détection de dérive, **faiblement prédictible** (mur `hard_detection_unobservable`, ≤0.60). Le plafond réalisable ≈ 8.4 (BiGRU), pas 4.94.
- Le plafond ±12 coûte 0.38 (oracle) sur les grosses dérives hard.

→ **La structure n'est pas le goulot (elle encadre). Le GATE (alpha) l'est — et il est plafonné par la détection de dérive, faiblement prédictible.**

---

## 6. LIMITE — La difficulté n'est pas détectable depuis le mono-puits

- La difficulté (easy/mid/hard) **n'est PAS prédictible** depuis les observables single-well : features ≤0.60, GR-only CNN = 0.52 (hasard).
- Détectable à 0.85 SEULEMENT via désaccord d'estimateurs (dit le *risque*, pas *qui a raison*).
- Ni la profondeur (corr 0.01), ni l'azimuth (champ mono-azimut along-dip, 753/766), ni la position régionale ne la portent.

→ **On ne peut pas gater une correction sur « le PF se trompe ici » sur les régimes LB-visibles (easy/mid).** Tout biais correctif assez fort pour le mid casse l'easy.

---

## 7. CE QUI N'EST PAS une limite (pistes fermées par la mesure)

- **Prétraitement du signal** : le GR brut interpolé est OPTIMAL pour le match (corr 0.70). Savgol/lissage **dégrade** (le haute-fréquence est du SIGNAL de bancs minces, pas du bruit). Le PF utilise déjà le brut.
- **Imputation des NaN** : 26% de NaN mais **gaps courts** (64% de longueur 1, p99=9 ft) ; l'interpolation linéaire est la meilleure méthode (cubic dépasse). Déjà optimal.
- **Calibration GR** : déjà calibré (offset par puits ~0). Calibration affine = invariante en corrélation, cosmétique.
- **Bruit de mesure** (std 4.8) : sous le plancher `gs`=10 (dominé par le faciès latéral), donc non-binding.

---

## 8. LIMITE de FORMULATION (le diagnostic-cadre)

Toutes les méthodes testées (PF, BiGRU, vraisemblance-forme, gate, filtre à chemins) sont **GR-primaires** : elles localisent le bit en matchant le GR au typewell. Elles foncent toutes dans le **même** mur (§1-2) parce que la formulation met au centre l'objet le plus dégradé (GR aliasé + R).

Reformulation candidate (non testée) : **structure-primaire** — co-estimer la structure (champ coarse, résoluble conjointement par tous les puits = géomodèle 3D type NORCE/Alyaev) qui donne `TVT = ANCC−Z+C` ; le GR ne raffine que dans l'incertitude structurale. Bornée par la résolution structurale (~17 ft krigeage), mais ne *repose pas* sur le GR aliasé.

---

## 9. SYNTHÈSE — la limite unique

> **Le facteur limitant n'est ni le bruit, ni le modèle, ni le prétraitement. C'est un DÉFICIT D'ÉCHANTILLONNAGE : les champs corrects (faciès latéral R, relief structural fin) sont réels et lisses à ~50 ft, mais les puits les échantillonnent à >>50 ft.** Le GR (objet dense le long du puits) est aliasé (ne lève pas l'ambiguïté de niveau) ; la structure (coarse) encadre mais le gate qui décide quand la croire = la détection de dérive, faiblement prédictible.

**Conséquence pratique :** le 7.728 LB est proche du plafond des canaux mono-puits + 2D-kriging + gate. Les leviers résiduels :
- **Réalisable, modeste** : meilleur gate séquentiel (BiGRU 8.41 vs 8.84 OOF) ; débridage ±12 (hard) ; hedge privé.
- **Réformulation** : géomodèle 3D conjoint (structure-primaire) — non testé.
- **Saut qualitatif** : nécessite une **donnée à échelle fine** (densité de puits / sismique 3D) pour résoudre le champ 50-ft. C'est `information_deficit_synthesis`, désormais *mesuré*.

---

### Scripts de référence
`v17_compute_pf_predictions.py` (PF) · `train_deploy_constrained_moe.py` (MoE déployé) · `v22_tvt_process.py` · `v22_likelihood_analysis.py` · `v22_shape_likelihood_pf.py` · `v22_path_filter.py` · `v22_alpha_gate.py` · `v22_field_clean.py` · `v22_interwell_feasibility.py` (+ analyses inline R / corrélation / échantillonnage).
