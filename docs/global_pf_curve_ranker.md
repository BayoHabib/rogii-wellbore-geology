# Classement global des courbes PF

## Objectif

Le filtre particulaire produit une banque de trajectoires completes

\[
\mathcal T=\{\tau^{(1)},\ldots,\tau^{(K)}\}.
\]

Le module ne predit pas TVT point par point. Il attribue un score joint a
chaque courbe complete apres projection du Typewell :

\[
g_j(m_i)=G_T(\tau^{(j)}(m_i)),
\qquad
S_j=S_\theta(GR_h,g_j,\tau^{(j)},MD).
\]

Le TVT vrai et l'erreur des candidats ne font pas partie de l'interface
d'inference. Ils sont utilises exclusivement par la loss d'entrainement.

## Architecture implementee

### Encodage geologique multi-echelle

Le signal horizontal est encode une seule fois. Les `K` projections sont
encodees en un batch aplati :

\[
H_i^{(s)}=E_h^{(s)}(GR_h)_i,
\qquad
T_{j,i}^{(s)}=E_T^{(s)}(g_j)_i.
\]

Pour chaque echelle `s`, l'interaction conserve l'ordre MD :

\[
I_{j,i}^{(s)}=
\left[
H_i^{(s)},T_{j,i}^{(s)},
|H_i^{(s)}-T_{j,i}^{(s)}|,
H_i^{(s)}\odot T_{j,i}^{(s)}
\right].
\]

Il n'y a pas de canaux deterministes de derivee GR. L'encodeur apprend ses
filtres. La geometrie optionnelle ne contient ni `Z`, ni TVT absolu : elle
utilise la variation relative de la courbe, sa pente par rapport a MD et sa
courbure.

### Conservation du contexte longitudinal

Contrairement a `PFSignalSetMatcher`, les interactions ne sont pas reduites
immediatement a moyenne/max/variance. Elles sont fusionnees, ramenees a `T`
tokens ordonnes, puis traitees par un TCN bidirectionnel dilate :

\[
Z_j=\operatorname{TCN}(I_j),
\qquad T=64\ \text{par defaut}.
\]

Une attention sur les tokens produit un descripteur de courbe et rend
inspectables les zones qui portent la decision :

\[
\alpha_{j,t}=\operatorname{softmax}_t(a(Z_{j,t})),
\qquad
e_j=\sum_t\alpha_{j,t}Z_{j,t}.
\]

### Concurrence entre courbes

Un Transformer sans encodage de position agit sur l'ensemble des `K`
descripteurs. Il est donc equivariant a toute permutation des candidats :

\[
(\widetilde e_1,\ldots,\widetilde e_K)
=\operatorname{SetTransformer}(e_1,\ldots,e_K),
\qquad S_j=h(\widetilde e_j).
\]

La probabilite et la confiance exposees a l'inference sont :

\[
p_j=\frac{\exp(S_j)}{\sum_l\exp(S_l)},
\qquad
c=1-\frac{H(p)}{\log K}.
\]

Cette confiance mesure la concentration du classement, pas une probabilite
calibree d'exactitude TVT.

## Loss

La cible listwise est graduee en pieds :

\[
e_j=RMSE_{TVT}(\tau^{(j)},\tau^\star),
\qquad
q_j=\frac{\exp(-e_j/\tau)}{\sum_l\exp(-e_l/\tau)}.
\]

\[
\mathcal L_{list}=-\sum_jq_j\log
\operatorname{softmax}(S/T)_j.
\]

Les aliases eloignes qui recoivent les meilleurs scores courants sont
penalises explicitement :

\[
\mathcal L_{alias}=\frac1{|\mathcal H|}
\sum_{j\in\mathcal H}
\operatorname{softplus}(m+S_j-S_{j^\star}),
\]

ou `H` contient les model-hard negatives situes au moins a 5 ft du meilleur
candidat. Une esperance de risque complete la loss :

\[
\mathcal L_{risk}=\sum_jp_j\min(e_j,100)/100.
\]

La valeur par defaut est :

\[
\mathcal L=\mathcal L_{list}
+0.5\mathcal L_{alias}
+0.15\mathcal L_{risk}.
\]

## Donnees et validation

Une unite du DataLoader est un puits entier. Le constructeur de cache prend
les lignees terminales d'un PF complet, conserve une moitie de candidats a
fort score PF et complete la banque par couverture geometrique gloutonne.

Pour le train seulement, la verite et huit micro-offsets ancres
`+-0.5, +-1, +-2, +-5 ft` sont injectes. Cela enseigne la gradation fine sans
supprimer les aliases PF reels. Par defaut, la validation ne recoit jamais la
verite injectee : son oracle est le meilleur candidat operationnel de la
banque. L'option `--inject-validation-truth` est reservee aux controles de
faisabilite.

Les signaux sont reechantillonnes ensemble sur une grille MD physique commune
et limites a 2048 points. Le padding entre puits est masque. Les candidats sont
melanges a chaque lecture train pour verifier l'absence de dependance a leur
rang.

## Strategie d'entrainement

1. Initialiser l'encodeur avec le checkpoint comparatif/reconstructeur retenu.
2. Geler l'encodeur pendant 15 epochs et entrainer le TCN, l'attention et le
   comparateur d'ensemble avec leur propre optimiseur.
3. Degeler l'encodeur avec un learning rate environ 15 fois plus faible.
4. Utiliser un scheduler cosinus sans early stopping obligatoire.
5. Selectionner le checkpoint par RMSE TVT du candidat retenu sur les banques
   operationnelles de validation.

Les metriques comprennent RMSE selectionne, RMSE oracle de banque, top-1,
Recall top-5 a 1/2/5 ft, marge top-1/top-2, diametre physique du top-5 et
concentration du classement.

## Complexite

Pour un batch `B`, `K` courbes, `L` points, `S` echelles, largeur `H` et `T`
tokens :

\[
\text{temps}
=O(BKLSH)+O(BKTH^2)+O(BK^2H),
\]

\[
\text{memoire dominante}=O(BKLH)+O(BKTH).
\]

Le terme quadratique ne porte que sur les `K` descripteurs de courbes, pas sur
les points MD. `max_points`, `batch_size` et `K` bornent la memoire. Le calcul
encode toutes les courbes simultanement pour saturer le GPU; un futur mode de
chunking sur `K` sera necessaire uniquement si les banques depassent la VRAM.

## Fichiers

- `models/global_pf_curve_ranker.py`
- `models/global_pf_curve_data.py`
- `experiments/build_global_pf_curve_cache.py`
- `experiments/train_global_pf_curve_ranker.py`
- `tests/test_global_pf_curve_ranker.py`

## Objectif retrieval top-64 (23 juillet 2026)

Le matcher n'est plus selectionne uniquement par son top-1. Pour une banque de
taille strictement superieure a 64, il doit retrouver au moins une courbe
physiquement correcte et concentrer son shortlist sur les meilleures courbes
disponibles.

Pour la tolerance physique `delta=5 ft`, l'ensemble acceptable est

\[
P_\delta=\{j:e_j\leq\delta\}.
\]

Lorsque cet ensemble n'est pas vide, la premiere loss maximise sa masse
probabiliste totale :

\[
\mathcal L_{recall}
=-\log\sum_{j\in P_\delta}p_j.
\]

Si la banque ne contient aucune courbe a moins de 5 ft, son oracle remplace
`P_delta` pour conserver un gradient sans confondre erreur du generateur et
erreur du matcher.

Pour rendre le top-64 homogene, on definit `Q_64` comme les 64 candidats de
plus faible RMSE TVT dans la banque. La separation de shortlist est :

\[
\mathcal L_{64}
=\frac{1}{|Q_{64}||\bar Q_{64}|}
\sum_{i\in Q_{64}}\sum_{j\notin Q_{64}}
\operatorname{softplus}(m+S_j-S_i).
\]

La loss complete devient :

\[
\mathcal L
=0.25\mathcal L_{list}
+\mathcal L_{recall}
+0.5\mathcal L_{64}
+0.25\mathcal L_{alias}
+0.05\mathcal L_{risk}.
\]

Le DataLoader utilise par defaut 128 candidats tires du pool PF. Il reserve une
partie de la liste au PF teacher et a ses voisins physiques, puis une partie
aux candidats ayant un bon matching GR mais une erreur TVT superieure d'au
moins 5 ft. Le TVT vrai determine uniquement cet echantillonnage train et les
losses; il ne fait jamais partie de l'interface d'inference.

Les metriques obligatoires sont separees :

- `bank_recall_5ft` : couverture maximale permise par le generateur PF ;
- `top64_recall_5ft` : au moins une courbe correcte dans le shortlist ;
- `top64_conditional_recall_5ft` : rappel du matcher lorsque la banque le permet ;
- `top64_precision_5ft` : fraction du shortlist a moins de 5 ft ;
- `top64_mean_error_ft` et `top64_q90_error_ft` : concentration physique du shortlist.

Le checkpoint est choisi lexicographiquement par rappel top-64, precision
top-64, RMSE top-1 puis loss. Une banque de seulement 64 courbes ne peut pas
entrainer cette frontiere; le trainer impose donc `train_candidates > 64`.

## Audit representatif du 23 juillet

Le premier run groupe par Typewell utilise 200 puits train, 50 puits de
validation, 2048 particules et 64 courbes par banque. La validation ne contient
aucune trajectoire vraie injectee. Le cache a ete construit sans echec.

Le meilleur checkpoint est atteint tres tot, a l'epoch 3, alors que l'encodeur
est encore gele. Le panneau exact calcule sur les 50 puits donne :

\[
RMSE_{selection}=16.09\ \mathrm{ft},\qquad
RMSE_{oracle\ banque}=8.94\ \mathrm{ft}.
\]

Le run surapprend ensuite : la loss train descend de `4.14` a `2.47`, mais la
loss validation remonte de `3.68` a `5.69` et le RMSE selectionne termine a
environ 19 ft. Le deblocage de l'encodeur ne resout pas cet ecart.

L'inspection par quantiles montre deux limites distinctes :

1. la banque PF est insuffisante sur certains puits, ce que mesure l'oracle ;
2. lorsque le bon candidat est present, le ranker prefere parfois une ancre
   prolongee ou une courbe trop plate. Il apprend donc un raccourci de forme au
   lieu de departager uniquement la compatibilite globale des signaux.

La confiance entropique n'est pas calibree : sa correlation avec l'erreur est
positive et faible (environ `+0.20`). Le diametre RMSE du top-5 est un meilleur
indicateur de difficulte (correlation environ `+0.45`), mais ne suffit pas pour
la selection.

Enfin, l'audit a revele que le trainer moyennait des RMSE de batches. La mesure
a ete corrigee pour accumuler les erreurs quadratiques puis calculer une seule
racine :

\[
RMSE_{pooled}=\sqrt{\frac{1}{N}\sum_{n=1}^{N}e_n^2}.
\]

La prochaine experience doit regenerer plusieurs banques concurrentes par
puits au cours de l'entrainement, supprimer l'ecart train/validation cree par
l'injection systematique de la verite et inclure explicitement des aliases
plats difficiles dans chaque liste.

## Banque dynamique v2

Le cache v2 conserve maintenant un pool de 256 courbes par puits train, mais le
modele n'en recoit que 64 a chaque lecture. Un meme puits fournit quatre tirages
independants par epoch. Le cout du modele reste donc inchange tandis que le
nombre de listes concurrentes possibles devient combinatoire.

Chaque candidat porte un type reserve au DataLoader : lignee PF, verite,
micro-offset ou alias plat. Une banque train contient la verite avec probabilite
`0.25`, les huit micro-offsets avec probabilite `0.5`, quatre aliases plats et
un melange de lignees PF elites et aleatoires. La validation conserve sa banque
PF fixe sans aucune injection.

Les aliases plats ne sont pas des droites arbitraires. Ils sont obtenus par
contraction d'une lignee PF bien scoree autour de son ancre, avec une faible
oscillation lisse :

\[
\tau_{flat}(u)=\tau_0+lambda[\tau_{PF}(u)-\tau_0]
+a[\sin(2\pi f u+\phi)-\sin(\phi)]r(u),
\]

avec `lambda` dans `{0, 0.08, 0.16, 0.28, 0.4}`, une amplitude inferieure a
`0.45 ft` et une rampe `r(0)=0`. Le raccord a l'ancre est donc exact et le
negatif reproduit le raccourci observe dans le premier run.

### Resultat v2 sur le meme fold

Le meilleur checkpoint v2 est l'epoch 17. Le readout FP32 exact donne :

\[
RMSE_{v1}=16.09\ \mathrm{ft},\qquad
RMSE_{v2}=14.06\ \mathrm{ft},\qquad
RMSE_{oracle}=8.94\ \mathrm{ft}.
\]

La comparaison appariee compte 23 puits ameliores, 11 deteriores et 16
inchanges. Ce gain pooled n'est toutefois pas uniforme : le puits `f88ddb26`
passe de `51.39` a `2.34 ft`. Sans cet outlier, v1 passe de `14.50` a seulement
`14.20 ft`. La banque dynamique corrige donc certains echecs catastrophiques,
mais n'ameliore pas encore le classement moyen de maniere robuste.

Les aliases plats restent selectionnes sur quelques cas difficiles. La
confiance est encore peu informative (correlation erreur-confiance `+0.14`) et
le diametre top-5 ne donne que `+0.22`. Le prochain travail doit porter sur la
calibration de la concurrence entre familles de trajectoires et sur les puits
regresses, pas sur un nouvel allongement du run.

La validation du trainer est maintenant forcee en FP32. Le BF16 restait adapte
au train, mais de faibles marges de score modifiaient parfois l'argmax : le
trainer mesurait `14.35 ft` tandis que le readout FP32 du meme checkpoint
mesurait `14.06 ft`.

### Audit des 11 regressions

L'audit apparie v1/v2 sur exactement les memes 64 trajectoires. Les regressions
se decomposent en trois translations de branche et huit deformations de forme.
Le rang median de l'oracle sous v2 est 7 : le bon candidat reste souvent proche
du sommet, mais une branche alias le depasse.

Dans 9 cas sur 11, la trajectoire erronee v2 possede un RMSE GR inferieur a
celui de l'oracle TVT. Sur ces puits :

\[
RMSE_{GR}^{v2}=1.03 < RMSE_{GR}^{oracle}=1.24,
\]

\[
NCC_{GR}^{v2}=0.48 > NCC_{GR}^{oracle}=0.13.
\]

Le modele accomplit donc le matching de signal demande, mais une meilleure
correspondance GR n'identifie pas necessairement la bonne branche TVT. Cette
ambiguite est structurelle et non une simple erreur d'optimisation.

Le score PF initial ne fournit pas directement la solution : sa selection vaut
`27.87 ft` pooled et l'oracle est typiquement tres bas dans son classement sur
les regressions. Un gate top-K PF a ete rejete empiriquement :

| Gate | RMSE pooled | Rappel oracle |
|---|---:|---:|
| top-8 | 25.51 ft | 4 % |
| top-16 | 24.84 ft | 10 % |
| top-32 | 24.07 ft | 24 % |
| top-48 | 17.83 ft | 44 % |

La prochaine correction d'entrainement doit construire explicitement deux
roles a partir des PF train, dont TVT vrai est disponible uniquement pour la
loss :

1. un `PF teacher`, meilleur candidat reel de la banque, sans injecter la
   trajectoire vraie ;
2. des `signal aliases`, candidats dont le matching GR est meilleur mais dont
   l'erreur TVT depasse le teacher d'au moins une marge physique.

Chaque liste doit confronter ces deux roles. Cela apprend exactement la
decision qui manque aujourd'hui sans imposer le score PF a l'inference et sans
gating stable/difficile.

### Audit capacite PF et angles relatifs a l'ancre

Un audit emboite a conserve successivement 64, 128 puis 256 lignees parmi les
memes 2048 particules sur les 50 puits du fold. Les regimes sont etiquetes avec
TVT vrai uniquement pour l'analyse; ils ne constituent pas encore un detecteur
d'inference.

Le ratio de bruit robuste apres lissage physique de 4 ft confirme la reserve
sur la qualite du GR : sa mediane vaut `0.180` en oscillant contre `0.137` en
mixed et `0.136` en stable.

| Regime | N | Oracle K64 | Oracle K128 | Oracle K256 | Ranker K64 | Ranker K128 | Ranker K256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stable | 5 | 3.55 | 3.42 | 3.38 | 6.67 | 6.56 | 6.80 |
| mixed | 30 | 10.49 | 10.30 | 10.28 | 16.79 | 16.58 | 16.67 |
| oscillant | 15 | 6.49 | 6.36 | 6.34 | 8.73 | 9.45 | 9.42 |
| ensemble | 50 | 8.94 | 8.77 | 8.76 | 14.01 | 14.00 | 14.07 |

Davantage de courbes augmente donc bien la couverture, surtout jusqu'a 128,
mais presque plus au-dela. Le ranker actuel ne transforme pas ce meilleur
oracle en gain : sur les oscillants, les hypotheses supplementaires augmentent
les aliases et degradent la selection.

L'angle secant multi-echelle par rapport a l'ancre est defini par :

\[
\theta_j^{(s)}(m)=\arctan\frac{TVT_j(m)-TVT_j(m-s)}{s}.
\]

A 128 ft, l'angle oracle median vaut `0.62 deg` en stable contre environ
`1.01 deg` en mixed et `1.05 deg` en oscillant. Sa correlation avec le RMSE de
l'ancre vaut `0.45`. L'ecart angulaire entre selection et oracle est egalement
correle a l'exces d'erreur du ranker (`0.46`). L'angle est donc une feature
geometrique utile, particulierement pour les branches qui quittent a tort une
ancre stable, mais il ne separe pas a lui seul mixed et oscillant.

La consequence algorithmique sur la capacite reste un pipeline adaptatif
borne : garder 64 courbes en stable et produire au plus 128 hypotheses en
regime incertain. Envoyer directement 256 courbes est plus couteux, n'apporte
presque aucun oracle supplementaire et degrade le classement actuel.

Un second audit OOF a teste si les angles peuvent directement classer ces
courbes. Il utilise les 200 puits train pour calibrer les variantes apprises et
les 50 puits de validation pour les mesurer. Seules les trajectoires PF
naturelles sont conservees; les injections de verite et micro-offsets sont
exclues.

| Selection | RMSE pooled |
|---|---:|
| ranker v2 | 14.06 ft |
| angles seuls, MLP | 16.38 ft |
| ranker + correction angulaire apprise | 16.12 ft |
| angle minimal sur toute la banque | 16.68 ft |
| top-8 ranker puis angle minimal | 13.55 ft |
| top-16 ranker puis angle minimal | **13.37 ft** |
| oracle de banque | 8.94 ft |

La taille de shortlist est calibree sur les 200 puits train : `K=16` y atteint
`10.79 ft`, devant `K=8` a `11.12 ft` et `K=32` a `10.91 ft`. Le choix K=16
est ensuite applique sans ajustement aux 50 puits OOF.

La correlation de rang angle-erreur est positive dans 88 % des puits, avec
une mediane intra-puits de `0.35`. Les angles contiennent donc une information
reelle, mais elle ne doit ni remplacer le matching GR ni corriger librement son
score. Leur usage valide est un departage faible dans une shortlist deja
compatible avec le GR. La taille de cette shortlist et la force de la penalite
angulaire doivent etre auditees sans les regler sur le fold de validation.

### Version v3

La v3 conserve exactement le ranker listwise v2 et ajoute un selecteur
deterministe vectorise :

\[
\mathcal C_{16}=\operatorname{TopK}_{j,16}s_{GR}(j),
\qquad
j^\star=\arg\min_{j\in\mathcal C_{16}}
\frac{1}{4}\sum_{s\in\{32,64,128,256\}}E_j^{(s)}.
\]

La loss reste appliquee au score neural brut. Les checkpoints conservent deux
metriques distinctes, `raw_selected_rmse_ft` et `selected_rmse_ft`, afin que le
departage ne masque jamais une degradation du matcher. Le calcul angulaire est
effectue en distances MD physiques avec `torch.searchsorted` et reste
translation-invariant.

Le smoke de continuation a degrade des la premiere epoque la selection de
`13.37` a `15.36 ft` (`raw` de `14.06` a environ `15.9 ft`). La v3 officielle
est donc initialisee sans mise a jour des poids : elle promeut le checkpoint v2
avec le selecteur K=16. Un futur finetuning devra introduire une loss alignee
sur le departage au lieu de reutiliser telle quelle la loss v2. La validation
est executee puits par puits, car le pooling adaptatif historique varie avec le
padding lorsque plusieurs longueurs sont melangees dans un batch.

La lecture par puits empeche de sur-interpreter le seul pooled RMSE. V3
ameliore 11 puits, en degrade 21 et en laisse 18 identiques. Elle reduit deux
echecs catastrophiques de `20.27` et `19.82 ft`, ce qui explique le gain pooled,
mais l'erreur moyenne passe de `11.19` a `11.84 ft` et la mediane de `9.31` a
`10.53 ft`. V3 est donc un correcteur de queue d'erreur. La prochaine evolution
doit conditionner la force angulaire par l'ambiguite du matcher ou par le
critere de stabilite HiFormer deja identifie, sans abandonner la selection
brute lorsque son evidence est nette.

### Generation PF avec segments chevauchants

L'oracle de banque a `8.94 ft` reste un plafond insuffisant. Une variante PF a
fenetres chevauchantes a donc ete implementee. Pour une longueur `L=128 ft` et
un overlap `O=96 ft`, la premiere proposition couvre 128 ft, puis chaque etape
n'ajoute que `L-O=32 ft`. Les 96 ft precedents sont conserves par l'ensemble
des lignees et concatenees au nouveau morceau uniquement pour le scoring :

\[
W_r=[m_r-O,\ m_r+(L-O)].
\]

La sortie ne contient aucun point duplique. La continuite au raccord est
exacte, car la partie gauche provient de la meme particule apres resampling.
Pour ne pas compter deux fois l'evidence, l'increment de log-vraisemblance est
pondere par :

\[
\rho_r=\frac{MD_{end}-MD_{start}}{MD_{end}-MD_{context}}.
\]

Ablation sur quatre puits difficiles, 2048 particules :

| Puits | Oracle O=0 | Oracle O=96 | MAP O=0 | MAP O=96 |
|---|---:|---:|---:|---:|
| 684a6fc1 | 24.41 | 18.78 | 30.02 | 26.15 |
| f6824bb0 | 21.41 | 11.85 | 62.44 | 13.24 |
| da3cf798 | 17.17 | 17.17 | 41.14 | 99.02 |
| 1a68190b | 17.00 | 17.00 | 33.89 | 17.16 |

L'overlap ameliore donc fortement la couverture sur 2/4 cas et ne la degrade
pas sur les deux autres grace a l'ancre candidate. Il ne fiabilise pas le MAP :
le score et le resampling peuvent encore selectionner une mauvaise famille.
Le cout observe est environ multiplie par trois a quatre, coherent avec
`L/(L-O)=4`. La prochaine evaluation doit separer deux ablations : stride plus
fin avec score nouveau seulement, puis contexte chevauchant avec score
conditionnel, avant de reconstruire les banques OOF.

Cette ablation a ete realisee. Reduire seul les segments a 32 ou 64 ft est trop
court pour un matching GR non ambigu et degrade souvent le MAP. La meilleure
configuration commune parmi les valeurs testees est :

\[
L=96\ \mathrm{ft},\qquad O=32\ \mathrm{ft},\qquad stride=64\ \mathrm{ft}.
\]

| Puits | Oracle 128/0 | Oracle 96/32 | MAP 128/0 | MAP 96/32 |
|---|---:|---:|---:|---:|
| 684a6fc1 | 24.41 | 24.41 | 30.02 | 62.86 |
| f6824bb0 | 21.41 | 3.31 | 62.44 | 15.93 |
| da3cf798 | 17.17 | 6.47 | 41.14 | 30.52 |
| 1a68190b | 17.00 | 15.71 | 33.89 | 27.72 |
| pooled | **20.24** | **14.96** | **43.71** | **38.42** |

Le contexte overlap est donc indispensable : sur `684a6fc1`, une fenetre de
32 ft sans contexte laisse l'oracle a `24.41 ft`, alors que la variante
128/96 l'abaissait a `18.78 ft`. Inversement, l'overlap maximal n'est pas un
optimum general. `96/32` est retenu comme candidat pour une ablation plus large,
pas encore comme nouveau defaut de production.

Artefacts : `experiments/ablate_pf_segment_overlap.py`,
`outputs/pf_overlap_ablation_*/`, `outputs/pf_segment_length_ablation_*/` et
`outputs/pf_segment96_overlap_ablation_*/`.

### PF comme correcteur du kriging

Le PF ne doit pas etre charge de reconstruire seul toute la trajectoire. Une
banque centree sur le kriging a ete construite sans utiliser TVT vrai :

\[
T_{j,\alpha}(MD)=T_{krig}(MD)
+\alpha\left[T_j^{PF}(MD)-T_{krig}(MD)\right],
\qquad \alpha\in\{0.25,0.50,0.75\}.
\]

Le kriging exact est toujours le premier candidat. Vingt-et-une directions PF
diversifiees et trois amplitudes donnent une banque de 64 courbes, ensuite
classee par le checkpoint v3 actuel. Sur les memes 50 puits OOF :

| Methode | Pooled | Moyenne | Mediane |
|---|---:|---:|---:|
| kriging | 15.39 | 12.89 | 10.29 |
| PF brut + v3 | 13.37 | 11.84 | 10.53 |
| **kriging + corrections PF + v3** | **12.21** | **10.66** | **9.72** |
| oracle banque corrigee | 6.85 | 5.87 | 4.63 |

V3 ameliore le kriging sur 22 puits, le conserve exactement sur 14 et le
degrade sur 16. Il choisit `alpha=0.25` sur 28 puits, `0.50` sur 4 et `0.75`
sur 4 : le signal empirique confirme que les directions PF doivent fournir de
petites corrections plutot que remplacer le prior spatial. Le principal echec
est `f6824bb0` (`18.23 -> 33.79 ft`), alors que le nouveau generateur PF 96/32
ameliore fortement sa couverture. La prochaine banque doit donc combiner le
centre kriging avec les directions du PF 96/32, puis reevaluer le meme ranker
avant tout reentrainement.

Artefacts : `experiments/audit_kriging_centered_pf_ranker.py` et
`outputs/kriging_centered_pf_ranker_v3_oof50/`.

Artefacts :

- `experiments/audit_anchor_angle_candidate_information.py` ;
- `outputs/anchor_angle_candidate_information_oof/`.

### Audit qualite des banques generees, 96/32 vs 128/0 (25 juillet 2026)

Le generateur candidat `L=96, O=32` a ete execute sur les 50 puits OOF du
fold 0 (2048 particules, meme protocole de reconstruction de lignees et de
selection diverse que le cache v2). La reference par puits est l'oracle de
banque 128/0 du manifest v2. La verite ne sert qu'a la mesure.

| metrique (pooled, 50 puits) | 128/0 | 96/32 | union |
|---|---:|---:|---:|
| oracle banque 64 | 9.12 | 9.89 | **8.07** |
| recall banque a 5 ft | — | 11/50 | 19/50 |
| recall banque a 2 ft | — | 0/50 | — |
| MAP du PF | — | 46.75 | — |
| ancre seule | — | 17.09 | — |

Constats :

1. **96/32 ne remplace pas 128/0** : 9 puits ameliores, 21 degrades. Mais les
   gains sont la ou 128/0 echouait (`f6824bb0` 21.4→3.9, `bb337fa0` 8.8→3.5,
   `58850d2c` 12.4→5.5) et les pertes la ou 128/0 etait bon (`b37fd114`
   4.6→15.8, `729f4217` 4.6→12.6). Les deux generateurs sont
   **complementaires** : l'union des deux banques donne 8.07 pooled et double
   presque le rappel a 5 ft (19/50).
2. **Sur 24/50 puits, la meilleure courbe de la banque est le candidat
   ancre** (extension plate injectee), pas une lignee PF — le filtre ne
   genere rien de mieux que l'ancre sur la moitie des puits (mediane ancre
   7.85 ft sur ces puits). Sur les 26 autres, une lignee PF bat l'ancre
   nettement (mediane 6.65 vs 15.02).
3. **Aucune banque ne contient de courbe a 2 ft** (0/50) : le plafond de
   resolution du generateur est structurel, pas un probleme de selection —
   `bank64_oracle == all_particle_oracle` presque partout, la selection
   diverse ne perd rien ; c'est le pool des 2048 lignees qui ne contient
   pas la courbe.
4. Le MAP reste inutilisable (pire que l'ancre sur 34/50) — coherent avec
   les audits precedents ; la valeur de la banque est son oracle + ranker.

Artefacts : `experiments/audit_pf_bank_generation_quality.py`,
`outputs/pf_bank_quality_9632_oof50/` (`bank_quality.csv`, `summary.json`).

### Banque combinee kriging + double generateur (25 juillet 2026)

Correctif des deux limites mesurees ci-dessus, execute sur les memes 50
puits OOF. Banque de 64 courbes par puits : centre kriging (premier
candidat, zone visible = TVT_input) + 21 directions diverses regenerees a
la volee (11 du generateur 128/0 + 10 du 96/32, les payloads caches ayant
ete purges) x alphas {0.25, 0.50, 0.75}. Selection par le checkpoint v3
inchange. Invariant verifie : kriging pooled 15.47 = reference 15.39.

| metrique (pooled, 50 puits) | ref 128/0 seul | combinee |
|---|---:|---:|
| oracle banque 64 | 6.85 | **5.34** |
| oracle etendu (alpha=1 inclus) | — | 5.95 |
| recall banque a 5 ft | — | 33/50 |
| selection v3 | 12.21 | **11.67** |
| kriging seul | 15.39 | 15.47 |

Constats :

1. **La generation est reparee** : oracle 6.85 -> 5.34 (-22 %), 27 puits
   ameliores contre 9 degrades, et le recall a 5 ft passe de 11/50 (banque
   brute 96/32) a 33/50. Les banques brutes n'avaient AUCUNE courbe a 2 ft ;
   la famille kriging-centree en produit (f07d7037 1.99, e149204f 2.09,
   f6824bb0 2.40).
2. Les directions 96/32 sont reellement utilisees : la selection v3 choisit
   une courbe issue du 96/32 sur 17/50 puits ; `f6824bb0` passe d'oracle
   21.4 (128/0 seul) a 2.4.
3. **Le goulot est maintenant la selection** : v3 11.67 vs oracle 5.34.
   30 puits ameliores vs 13 degrades par rapport a la reference, mais
   la selection reste pire que le kriging nu sur 8/50 puits, avec des
   echecs concentres (708caea9 31.5, 684a6fc1 21.3, e149204f 13.6 quand
   l'oracle y est a 2.1). Le ranker v3 a ete entraine sur des banques
   brutes 128/0 ; il n'a jamais vu la famille kriging-centree combinee —
   un reentrainement sur ces banques est la suite logique.
4. `f88ddb26` : l'oracle etendu (2.71, alpha=1) bat l'oracle 64 (5.43) —
   sur les puits ou le kriging est tres faux (44.7), la contraction vers
   le kriging detruit la bonne direction ; garder quelques alpha=1 dans la
   banque de production est a considerer.

Artefacts : `experiments/audit_combined_bank_kriging_ranker.py`,
`outputs/combined_bank_kriging_ranker_oof50/`.

### Audit par-candidat du ranker v3 sur les banques combinees (25 juillet)

3200 candidats (64 x 50 puits OOF), memes banques que ci-dessus (seed
identique), dump complet : erreur TVT, score neural, rang, energie
angulaire, NCC eval, type et alpha de chaque candidat.

1. **Le score neural place l'oracle pres du sommet mais pas au sommet** :
   rang median 12, top-16 sur 29/50 seulement, top-1 sur 5/50. Rappel
   conditionnel de la shortlist : quand la banque contient une courbe
   <= 5 ft (33 puits), la shortlist top-16 en contient une sur 25/33.
2. **Le departage angulaire NUIT sur cette famille** : argmax neural brut
   10.99 pooled contre 11.67 avec le tie-break v3 (nuit sur 21 puits, aide
   sur 13). Le selecteur K=16-angle avait ete calibre sur des lignees PF
   brutes ; sur des courbes kriging-centrees, deja lisses, il choisit
   systematiquement la plus calme (angle choisi 5.44 deg vs oracle 5.95).
   Correctif immediat sans reentrainement : `angle_tiebreak_shortlist=0`
   sur les banques combinees -> 11.67 devient 10.99. Le plafond d'un
   selecteur parfait dans la shortlist-16 est 7.34.
3. **L'ambiguite GR est confirmee et plus severe que sur banques brutes** :
   sur les 35 puits ou v3 rate (>2 ft au-dessus de l'oracle), la NCC eval
   de la courbe choisie ne vaut que 0.018 median contre -0.018 pour
   l'oracle — les deux sont dans le bruit. Le signal GR de la zone eval ne
   separe pas les candidats de cette famille (coherent avec le verdict E1
   fixed-shape) ; les decisions du modele y sont dominees par des priors
   de forme.
4. **Biais de forme modere mais mesurable** : v3 sur-selectionne le centre
   kriging (7 fois contre 1 pour l'oracle) et sous-selectionne les grands
   alphas (alpha moyen choisi 0.35 vs oracle 0.48) — le raccourci
   « courbe calme » du premier run est attenue mais pas elimine.

Hierarchie des gains possibles mesuree : v3 actuel 11.67 -> sans angle
10.99 -> selecteur shortlist parfait 7.34 -> oracle banque 5.34. Le
reentrainement du ranker sur cette famille doit viser les deux premieres
marches (mettre l'oracle DANS la shortlist, puis apprendre le departage
que l'angle ne sait pas faire ici).

Artefacts : `experiments/audit_ranker_on_combined_banks.py`,
`outputs/ranker_audit_combined_oof50/per_candidate.csv`.

### Decodage a risque (marche 1) : resultat NEGATIF (25 juillet)

Test de deux decodeurs sans reentrainement sur les banques combinees,
calibres sur 60 puits train du fold, evalues figes sur les 50 OOF :

| decodeur (OOF, fige) | pooled |
|---|---:|
| argmax neural (reference marche 0) | **10.99** |
| kriging systematique | 13.43 |
| calibre train (T=0.25, gate entropie 0.02) | 13.43 |
| medoide de Bayes (T=1, sans gate) | 15.12 |

1. **Le medoide de Bayes echoue** (15.12) : la masse posterieure du score
   est souvent concentree sur le MAUVAIS bassin — le « consensus » des
   candidats credibles est lui-meme biaise par les priors de forme du
   modele. Prendre le centre de cette masse aggrave l'argmax au lieu de
   le corriger. (Le 5.11 observe sur un smoke de 3 puits etait du bruit.)
2. **La calibration train ne transfere pas** : sur le sous-ensemble train,
   le kriging nu (10.47) battait l'argmax (11.43), l'inverse de l'OOF
   (13.43 vs 10.99) — le split est groupe par typewell, les familles
   train/validation ont des comportements de decodage inverses. Toute
   calibration de seuil trans-famille est donc fragile ; le gate
   d'entropie est abandonne sous cette forme.
3. Conclusion de la marche 1 : **aucune astuce de decodage n'extrait le
   gap 10.99 -> 7.34** ; l'information manquante n'est pas dans la
   distribution des scores actuels. Le decodeur de production reste
   l'argmax sans tie-break angulaire (10.99). La suite est la marche 2 :
   reentrainement avec tete structuree (direction, alpha) et comparaison
   par paires masquee sur les zones de divergence.

Artefacts : `experiments/eval_risk_decoding_combined_banks.py`,
`outputs/risk_decoding_combined_oof50/summary.json`.

### Scorer de courbe pur (run F, 26 juillet, H100)

Reformulation en SCORER par-courbe absolu : `absolute_scoring` (pas de
SetTransformer, score invariant a la banque), cible `sigmoid(score) =
exp(-erreur/8ft)` + marge monotone. Entrees : match GR + geometrie
seulement (pas de champ, pas de kriging, pas de stats de banque). Cache
combine 250 puits, verite + 8 micro-offsets bakes en train, validation
vierge. 30 epochs, encodeur gele 15. Selection checkpoint par
`score_error_spearman`.

Entrainement : spearman monte 0.47 -> 0.58 (plateau des l'epoch 8), le
DEGEL de l'encodeur (epoch 16) n'ajoute que +0.01. Quand doubler la
capacite entrainable ne fait presque rien, le plafond est le SIGNAL, pas le
modele (coherent E1). Pas de surapprentissage (val loss stable ~0.35).
Meilleur checkpoint epoch 20.

Evaluation calibration (`eval_scorer_calibration.py`, 50 OOF) :

| mesure | valeur |
|---|---|
| spearman(score,-err) **par puits** (mediane) | **0.66** (p25 0.40, p75 0.79) |
| spearman(score,-err) **poole** (inter-puits) | **0.51** |
| top-decile score : erreur moyenne | 8.9 ft |
| top-decile score : part <= 5 ft | 25 % |
| top-decile score : part <= 2 ft | 1 % |
| selection argmax : RMSE poole | 10.93 ft (oracle 6.08) |
| top-1 a moins de 2 ft de l'oracle | 34 % (17/50) |

Verdict :

1. **Bon classeur INTRA-puits, mauvais scoreur ABSOLU inter-puits.** La
   spearman par puits (0.66) depasse nettement la poolee (0.51) : le score
   ordonne correctement les courbes d'UN meme puits, mais un score X ne
   veut pas dire la meme erreur d'un puits a l'autre. C'est le defaut de
   calibration inter-puits predit (aucune normalisation de difficulte par
   puits dans l'architecture).
2. **Un score eleve NE garantit PAS une courbe proche** en absolu : les
   courbes du decile de score le plus haut sont encore a ~9 ft en moyenne,
   1 % seulement a moins de 2 ft. La table de fiabilite est monotone
   (score haut -> erreur plus faible en moyenne) mais l'echelle ne colle
   pas a `exp(-e/tau)`.
3. Comme selecteur : 10.93 ft, sous le kriging (15.4) mais PAS mieux que le
   reranker relatif (10.99). Le scorer pur n'apporte pas de gain de
   selection.

Consequence directe et etayee par les donnees : l'ecart intra-vs-inter
puits (0.66 vs 0.51) localise le manque a la calibration inter-puits, i.e.
une ancre de niveau PAR PUITS. La seule evidence par-puits identifiee est
le champ (residu d'ancre vs voisins). Le scorer par-courbe PUR (GR+forme)
plafonne donc en scoreur absolu ; retrouver un scoreur ou "score eleve =
courbe proche" exige de reintroduire une reference par-puits — ce que la
version pure exclut par construction.

Artefacts : `experiments/train_global_pf_curve_ranker.py` (mode
`--absolute-scoring`), `experiments/eval_scorer_calibration.py`,
`outputs/ranker_v4_runF_scorer/`.

### Calibration des limites : injection de verite + alias realistes (25 juillet)

Banque combinee (64) + famille verite (verite + micro-offsets rampes
+-0.5..5 ft) + alias de repeat realistes (verite +-kDelta, Delta par
autocorrelation du typewell detrende, k=+-1,+-2) + alias plats (recette
d'entrainement v2). 50 puits OOF, checkpoint v3 inchange.

| mesure | valeur |
|---|---|
| famille verite en top-1 | **39/50** |
| verite exacte en top-1 | 4/50 (les micro-offsets gagnent, normal) |
| rang median de la verite | 3 |
| un repeat alias bat la verite | 3/50 |
| un alias plat gagne | 1/50 |
| un candidat PF ordinaire gagne | 9/50 |
| marge mediane verite vs meilleur repeat | +0.018 |
| marge mediane verite vs meilleur candidat PF | +0.004 (negative 15/50) |
| gradation fine (Spearman score vs -|offset|) | 0.58 median (<0.3 sur 16/50) |

Lecture :

1. **Le modele SAIT reconnaitre la trajectoire vraie** quand elle est dans
   la banque (78 % top-1 famille) et confond rarement avec les repeats ou
   les plats. La strategie v2 a reussi ce qu'elle entrainait : verite
   injectee + micro-offsets.
2. **Mais tout tient a un fil** : les marges sont minuscules (+0.004 a
   +0.018 pour une dynamique de score >1). Le classement correct est un
   quasi-tirage, pas une decision robuste. Des que le meilleur candidat
   disponible s'eloigne de la verite exacte (production : 5-6 ft), cette
   micro-preference est submergee par le bruit inter-candidats — c'est
   exactement le mecanisme du 10.99 operationnel vs 7.02 avec verite.
3. **La confusion dominante n'est ni le repeat ni le plat : c'est le
   sur-score de candidats PF quelconques** (9/11 echecs, et marge negative
   verite-vs-PF sur 15/50 puits alors que la verite est presente).
4. Croisement avec l'ablation de famille d'oracle (`ablate_bank_family_oracle.py`,
   `outputs/bank_family_oracle_oof50/`) : l'axe grille-alpha est epuise
   (alpha continu parfait 5.52, rampe continue parfaite 4.55 vs base 6.07,
   recall 2 ft 4/50) — le goulot generatif restant est le pool de
   directions PF, pas la parametrisation autour.

**Consequence pour la strategie d'entrainement (marche 2 recalibree)** :
la loss doit creer de la MARGE la ou la production decide — listes
d'entrainement SANS verite injectee, teacher = meilleure courbe
operationnelle de la banque combinee, negatifs durs = (a) candidats
imparfaits voisins (5-15 ft) et (b) repeat aliases +-kDelta, avec une
marge cible proportionnelle a la difference d'erreur en pieds. La
reconnaissance de la verite exacte est acquise ; c'est la pente du score
autour d'elle qu'il faut raidir.

Artefacts : `experiments/audit_truth_injection_combined_banks.py`,
`outputs/truth_injection_combined_oof50/`.
