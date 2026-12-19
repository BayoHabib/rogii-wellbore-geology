# Reformulation « géologue » : découper le GR puis apparier au typewell

Statut : **cadre de conception** (2026-06-24, idée Habib). On met **de côté le filtre
particulaire** et on repart de la pratique géologique de corrélation de logs.

## 1. Le problème (sans aucune méthode)

- On connaît le **typewell** : `GR = φ(TVT)` (référence verticale, TVT connue).
- On veut la **TVT horizontale** le long du puits (portion eval).
- **Solution incrémentale (Habib) :** lire un segment de GR horizontal, chercher dans le
  typewell la portion qui s'y **aligne**, lire la TVT correspondante.
- **Donc le problème premier se scinde en deux :**
  1. **Découper** le GR horizontal en unités « comme un géologue ».
  2. **Retrouver** la portion correspondante dans le typewell.

C'est exactement l'approche **« stratification-based »** de la littérature geosteering :
projeter le log observé dans le domaine stratigraphique et mesurer la similarité de motif
(coefficient de corrélation) par **décalages + étirements** (shift / stretch-squeeze).

## 2. Pourquoi segmenter+apparier (et pas point-à-point / fenêtre uniforme)

Le géologue ne corrèle ni point par point ni par fenêtre glissante fixe : il identifie des
**unités** et des **marqueurs** distinctifs et les corrèle **dans l'ordre**. Deux leviers
que l'appariement ponctuel n'avait pas (cf nos tests : ponctuel = ~hasard, recall 8-23 %) :
- **Distinctivité** : un marqueur rare (hot shale) → **une seule** profondeur, pas 7.
- **Ordre** : les unités apparaissent en **séquence** stratigraphique → contrainte qui
  verrouille le niveau absolu là où un segment isolé reste ambigu (aliasing Δ).

## 3. Sous-problème 1 — DÉCOUPER (les trois primitives, à garder toutes)

### 3a. Changepoints (ruptures) — squelette minimal
Détecter les frontières d'unités par rupture de distribution du GR.
- Méthodes : segmentation binaire / PELT ; **Bayesian online changepoint detection**
  (le GR comme série, un changepoint = profondeur où la loi de proba change).
- Rôle : fronts robustes, peu de paramètres ; base sur laquelle greffer 3b/3c.

### 3b. Formes d'unités — le vocabulaire géologue
Classer chaque segment (entre deux changepoints) par **forme** du GR :
- **Cloche** (bell) = fining-up (chenal fluviatile, point-bar) — GR croissant vers le haut.
- **Entonnoir** (funnel) = coarsening-up (barre d'embouchure, lobe deltaïque) — GR décroissant.
- **Cylindre** (blocky) = chenal massif / éolien — GR ~constant.
- (+ symétrique). Rôle : étiquette correlable, invariante à l'amplitude, proche du raisonnement.

### 3c. Marqueurs distinctifs — les ancres
Extraire les **pics rares et francs** (hot shales, surfaces d'inondation = GR maxima nets).
- Rôle : ancres de corrélation **uniques** → attaquent directement l'anti-aliasing par
  distinctivité. Peu nombreux mais à fort pouvoir de verrouillage.

> Principe commun aux trois : extraire les **traits correlables et distinctifs**, pondérer
> par la **rareté**. Le fond cyclique répétitif (cycles Δ) est ce qu'on IGNORE pour corréler.

## 4. Sous-problème 2 — APPARIER au typewell

- Segmenter AUSSI le typewell (mêmes primitives) → séquence d'unités de référence.
- Apparier la séquence d'unités horizontales à la séquence typewell, **sous contrainte
  d'ordre**, pondéré par **distinctivité** (alignement de séquences, façon bio-informatique /
  DTW contraint). Lire la TVT de l'unité appariée.
- **Stretch / squeeze (clé géométrique, validée littérature + nos mesures) :** un petit
  intervalle stratigraphique (TST) du typewell est traversé sur une **bien plus grande**
  distance MD dans l'horizontal → on **comprime** le log horizontal jusqu'à ce que le
  caractère matche le template. L'axe naturel d'appariement est la **TST / RSD** (true
  stratigraphic thickness / relative stratigraphic depth) avec **points d'ancrage**.

## 5. La contrainte géométrique qu'on a MESURÉE (à respecter)

Le découpage-appariement n'a de contenu **que là où le puits TRAVERSE la section** :
- Réel far-field, corr(fenêtre, typewell au vrai chemin) par taux de traversée verticale :
  Q1 plat **0.18** (faciès latéral pur) → Q4 steering **0.67**.
- Donc : corréler **aux franchissements** (steering), pas en zone (à plat = rien à corréler,
  et la TVT y est de toute façon contrainte par continuité).
- ⚠️ Le gate de traversée n'est PAS lisible depuis Z seul (`corr(|dZ/dMD|, align)=0.03`) car
  la traversée de strates `dTVT/dMD = dip − dZ/dMD` dépend du **dip** (inconnu). Gate candidat
  = traversée nette estimée par la solution courante (forme relative), à concevoir.

## 6. Carte de la littérature (recherche 2026-06-24)

- **Stratification-based geosteering / stretch-squeeze / TST + anchors** — le cadre exact :
  - "Horizontal-Well Correlation in Geosteering Complex Reservoirs of Saudi Arabia", JPT.
    https://jpt.spe.org/horizontal-well-correlation-geosteering-complex-reservoirs-saudi-arabia
  - "Geosteering Using True Stratigraphic Thickness", URTeC 2013.
    https://pubs.geoscienceworld.org/urtec/proceedings-abstract/urtec2013/urtec2013/1196/708604
  - "Typelog alignment for automated geosteering" (brevets, optimisation pénalisée multi-étapes) :
    https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11466560 ;
    https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11867050
- **DTW + ondelettes (CWT) pour segmentation multi-échelle + warping :**
  - "A step toward the practical stratigraphic automatic correlation of well logs using CWT and DTW",
    J. Applied Geophysics. https://www.sciencedirect.com/science/article/abs/pii/S0926985118304336
  - "Stochastic dynamic time warping for automated stratigraphic correlation" (brevet US 11,391,856).
    https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11391856
  - "Enhancing DTW by integrating stratigraphic constraints", Paleoceanography 2025.
    https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024PA005082
- **Relative geologic time / chronostratigraphie (Wheeler & Hale) :**
  - Sylvester 2023, Basin Research. https://onlinelibrary.wiley.com/doi/10.1111/bre.12787
- **Deep learning corrélation stratigraphique :**
  - "Automated stratigraphic correlation using Attention Based Dense Network", ScienceDirect.
    https://www.sciencedirect.com/science/article/pii/S2666544123000278
  - "Stratigraphic Correlation Using Geology-Informed Deep Learning", MDPI Processes 2025.
    https://www.mdpi.com/2227-9717/13/5/1288
  - "Well Logging Stratigraphic Correlation Algorithm Based on Semantic Segmentation", Springer.
    https://link.springer.com/article/10.1007/s11770-024-1085-8
- **Formes de logs (bell/funnel/cylinder) :** AAPG Wiki "Quick-look lithology from logs".
  https://wiki.aapg.org/Quick-look_lithology_from_logs
- **Détection de frontières / changepoints multivarié :** "Fast Automatic Detection of Geological
  Boundaries from Multivariate Log Data Using Recurrence", arXiv 1910.01581.
  https://arxiv.org/pdf/1910.01581

## 7. Ce que ça implique / questions ouvertes (à reprendre avec Habib)

1. **DTW contraint est l'outil mûr** de la littérature pour l'appariement (stretch-squeeze sur
   TST, ancré). Mais nos tests : warp libre sur-ajuste ; DTW doit être **stratigraphiquement
   contraint** (ancres + monotonie + pénalité), et n'opérer **qu'aux traversées**.
2. **Le mur d'axe demeure** : corr typewell↔horizontal ~0.53 en moyenne, ~0.18 à plat. Aucune
   segmentation ne crée de la ressemblance absente ; elle peut seulement mieux EXPLOITER celle
   qui existe (aux franchissements) via distinctivité + ordre.
3. **Plan de build (synthétique d'abord)** : (a) changepoints GR horizontal + typewell ;
   (b) étiqueter formes/marqueurs ; (c) alignement de séquences ordre-contraint (DTW pénalisé
   sur TST) ; (d) ne l'activer qu'aux fenêtres à forte traversée ; (e) valider recall de niveau
   vs ponctuel, synthétique → réel. Lien mémoire : [[local_warp_via_Z_matcher]],
   [[boundary_mixture_sequence_lever]] (changepoint localise le contact 3× mieux), [[gr_ambiguity_is_selection]].
