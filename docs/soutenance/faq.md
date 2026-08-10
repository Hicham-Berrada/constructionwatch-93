# FAQ Soutenance — Détection de constructions illégales par segmentation sémantique

Fichier de préparation aux questions du jury (10 min de Q/R après les 20 min de présentation).
Chaque entrée = une question précise + une réponse concise. Organisé par section pour
recherche rapide (Ctrl+F). Les chiffres viennent des runs réels (`models/6`, `models/7`).

## Sommaire (Ctrl+F sur le code de section, ex. `[S03]`)

- [S01] Contexte, problématique et objectif métier
- [S02] Sources de données (IGN, BDTOPO)
- [S03] Constitution du dataset et prétraitement
- [S04] Distribution des classes et déséquilibre
- [S05] Choix de modélisation (U-Net vs SegFormer)
- [S06] Architecture SegFormer-B0
- [S07] Fonction de perte (weighted CE, Dice, CE+Dice)
- [S08] Rééquilibrage des classes (median frequency, sampler, focus bâtiment)
- [S09] Optimisation (batch, accumulation, AMP, clipping)
- [S10] Learning rate (OneCycleLR, LR finder)
- [S11] Métriques d'évaluation
- [S12] Résultats chiffrés (run 6 vs run 7)
- [S13] Le cas de la route
- [S14] Diagnostic, généralisation, surapprentissage
- [S15] Détection de constructions illégales (pipeline)
- [S16] Validation par simulation
- [S17] Démonstrateur Streamlit et recette d'inférence
- [S18] Reproductibilité et suivi
- [S19] Limites et faux positifs
- [S20] Perspectives et améliorations
- [S21] Questions pièges et transverses
- [S22] Mémo chiffres clés

---

## [S01] Contexte, problématique et objectif métier

**Q : Quel est le sujet du projet en une phrase ?**
Repérer automatiquement des constructions potentiellement illégales (bâti non déclaré) à
partir d'orthophotos IGN, en croisant l'image avec le référentiel administratif BDTOPO.

**Q : Pourquoi la segmentation sémantique plutôt qu'une classification d'image ?**
La classification dirait seulement « il y a du bâti sur cette image » ; la segmentation
classe **chaque pixel**, donc elle dit *où* au pixel près. Cela rend la comparaison avec
la BDTOPO précise et gère les objets allongés/discontinus (routes, contours de bâtiments).

**Q : Pourquoi pas de la détection d'objets (bounding boxes / YOLO) ?**
On veut une emprise au sol précise et comparable pixel à pixel avec un masque administratif.
Une box rectangulaire est trop grossière pour mesurer une surface ou détecter un débordement.
La segmentation produit directement un masque mesurable en m².

**Q : À quel type de problème ML ça correspond ?**
Segmentation sémantique multi-classes (6 classes), problème de classification au niveau pixel.
Pas de la régression ni du clustering.

**Q : Quel est l'objectif métier final ?**
Réduire la surface à inspecter manuellement : l'outil présélectionne des candidats « non
déclarés » à vérifier, il ne rend pas un verdict de légalité.

**Q : Pourquoi avoir choisi la Seine-Saint-Denis (93) ?**
Territoire dense, urbain et hétérogène : bon terrain d'essai pour la détection de bâti,
avec beaucoup de constructions et de configurations variées.

---

## [S02] Sources de données (IGN, BDTOPO)

**Q : Quelles sont les deux sources de données ?**
1) Les **orthophotos IGN 2021** (image aérienne RGB, 15 cm/pixel, format JPEG2000 `.jp2`,
géoréférencées en Lambert 93). 2) Les **vecteurs BDTOPO** (shapefiles `.shp`) qui servent
à reconstruire les masques d'annotation.

**Q : Ces données sont-elles libres ? Qui en est propriétaire ?**
Données ouvertes IGN (orthophotos et BDTOPO sont diffusées par l'IGN, gratuites et
réutilisables). Propriétaire : l'IGN (Institut national de l'information géographique).

**Q : Pourquoi combiner image continue et vecteurs structurés ?**
L'image apporte l'information visuelle continue ; les shapefiles apportent une annotation
structurée et automatique. Le croisement permet de passer de l'observation à l'annotation
automatique, puis à la détection d'écarts.

**Q : Quelles classes ont été extraites et de quelles couches BDTOPO ?**
5 classes annotées + le fond :
- bâtiment ← `BATI/BATIMENT.shp`
- route ← `TRANSPORT/TRONCON_DE_ROUTE.shp`
- végétation ← `OCCUPATION_DU_SOL/ZONE_DE_VEGETATION.shp`
- eau ← `HYDROGRAPHIE/SURFACE_HYDROGRAPHIQUE.shp`
- terrain de sport ← `BATI/TERRAIN_DE_SPORT.shp`
- fond = tout ce qui n'est pas annoté.

**Q : C'est quoi le Lambert 93 et pourquoi c'est important ?**
Système de projection cartographique officiel français. Travailler dans la même projection
pour l'image et les vecteurs limite les décalages lors de la rasterisation des masques.

**Q : Quelle est la variable cible ?**
La carte de classes par pixel (le masque de segmentation). En aval, la classe centrale est
le **bâtiment**, celle qu'on compare à la BDTOPO.

---

## [S03] Constitution du dataset et prétraitement

**Q : Comment le dataset a-t-il été généré ?**
Pipeline automatisé (`colab_generate_dataset.py`) en ordre fixe pour la reproductibilité :
découpe de l'orthophoto, rasterisation des vecteurs, filtrage des tuiles trop pauvres,
export en arborescence standardisée (images PNG + masques PNG).

**Q : Quelle est la chaîne de découpe des tuiles ?**
Dalles de 5000×5000 → découpées en tuiles de 500×500 → redimensionnées en **256×256**
(taille d'entrée du modèle). Les masques multi-classes sont rasterisés en parallèle.

**Q : Pourquoi 256×256 et pas plus grand/plus petit ?**
Compromis. Trop grand = chargement coûteux et objets d'intérêt dilués ; trop petit = perte
de contexte spatial. 256×256 = format stable pour les modèles, résolution suffisante pour
le bâti.

**Q : C'est quoi le filtre « < 1 % annoté » et pourquoi ?**
On supprime les tuiles avec moins de 1 % de pixels annotés (quasi vides). Sans lui, la
majorité des tuiles serait dominée par le fond, ce qui aggraverait le déséquilibre et
ralentirait l'apprentissage sans rien apporter. Il réduit le bruit, ne résout pas le
déséquilibre.

**Q : Quelle est la volumétrie finale ?**
**666 dalles JP2** → **58 974 tuiles** générées (~89 tuiles/dalle), chacune en PNG 256×256
avec son masque associé.

**Q : C'est quoi la rasterisation ?**
Conversion des vecteurs (polygones/lignes des shapefiles) en image matricielle : chaque
pixel reçoit l'identifiant entier de sa classe (0 à 5). C'est ce qui produit le masque
de segmentation.

**Q : Pourquoi copier le dataset sur le SSD local Colab ?**
Le zip est copié depuis Google Drive vers `/content/local_dataset/`, extrait, puis l'archive
est supprimée. Les accès répétés à Google Drive sont beaucoup plus lents ; la copie locale
accélère significativement le chargement des tuiles pendant l'entraînement.

**Q : Avez-vous normalisé les images ?**
Oui : pixels ramenés en [0,1] puis normalisés avec les statistiques **ImageNet**
(moyennes 0,485/0,456/0,406 ; écarts-types 0,229/0,224/0,225), car l'encodeur SegFormer
est pré-entraîné sur ImageNet et « attend » cette normalisation.

**Q : Quelles augmentations de données ?**
Augmentations géométriques : flips horizontaux et verticaux, rotations aléatoires. Pas
d'augmentations colorimétriques agressives (on reste fidèle aux statistiques d'image réelle).

**Q : Pourquoi pas de réduction de dimension (PCA, etc.) ?**
On travaille sur des images RGB pour un Transformer ; la réduction de dimension classique
n'a pas de sens ici. La « réduction » se fait via le redimensionnement 500→256 et l'encodeur
qui extrait des représentations à plusieurs échelles.

---

## [S04] Distribution des classes et déséquilibre

**Q : Quelle est la distribution des pixels par classe ?**
- Fond : 66,0 %
- Bâtiment : 18,1 %
- Végétation : 13,2 %
- Eau : 1,44 %
- Terrain de sport : 0,91 %
- Route : 0,33 %

**Q : Quelle est l'ampleur du déséquilibre ?**
La route est **200× moins représentée** que le fond et **55× moins** que les bâtiments.
C'est le verrou principal du projet.

**Q : Pourquoi tracer la distribution en échelle logarithmique ?**
En échelle linéaire, les 5 classes utiles sont écrasées par le fond (54 M pixels de route
contre ~11 milliards pour le fond). Le log permet de voir le rapport de 1 à 200.

**Q : Comment classer les classes par difficulté ?**
3 groupes : 1 classe dominante (fond, 66 %), 2 fréquentes (bâtiment 18 %, végétation 13 %),
3 rares sous 1,5 % (eau, sport, route). Ce classement se retrouve dans les résultats.

**Q : Que se passe-t-il sans rééquilibrage ?**
Le modèle minimise sa perte en prédisant le fond presque partout : ~66 % d'accuracy
« gratuite » sans rien apprendre d'utile. D'où la nécessité de pondérer.

---

## [S05] Choix de modélisation (U-Net vs SegFormer)

**Q : Quelles architectures avez-vous essayées ?**
Deux : un **U-Net** convolutionnel entraîné from scratch (baseline) et un **SegFormer-B0**,
Transformer pré-entraîné récupéré sur HuggingFace.

**Q : Pourquoi le U-Net n'a-t-il pas été retenu ?**
Entraîné de zéro, sans poids pré-entraînés, il a vite plafonné en prédisant surtout le fond
sur ce jeu très déséquilibré. Ce n'est pas un échec : ça a prouvé que le plafond venait du
manque de transfert et pas d'un bug dans la chaîne de données.

**Q : À quoi a servi le U-Net alors ?**
De **garde-fou / baseline**. Il utilise exactement les mêmes données et la même évaluation,
donc quand le SegFormer progresse, on sait que le gain vient bien du modèle et des réglages,
pas d'un artefact du pipeline.

**Q : Sur quoi porte vraiment la comparaison chiffrée ?**
Pas tant U-Net vs SegFormer que **deux réglages du SegFormer-B0** (run 6 vs run 7), qui
isolent l'effet de la fonction de perte à architecture identique.

**Q : Pourquoi avoir choisi le SegFormer-B0 et pas un modèle plus gros ?**
Il est minuscule (~13 M de paramètres, ~43 Mo de poids), donc l'inférence tourne en local
sur CPU — indispensable pour la démo Streamlit. Et l'encodeur pré-entraîné apporte déjà
beaucoup sur un jeu déséquilibré.

**Q : Le gain vient-il du fait que c'est un Transformer ?**
Surtout pas du Transformer en soi : c'est surtout le **transfert** (encodeur pré-entraîné
qui connaît déjà contours et textures) qui explique l'écart avec la baseline from scratch.

---

## [S06] Architecture SegFormer-B0

**Q : Comment fonctionne le SegFormer-B0 ?**
Encodeur Transformer hiérarchique (MiT-b0) qui sort des représentations à plusieurs échelles,
puis un décodeur léger basé sur des couches MLP qui fusionne ces échelles pour produire la
carte de segmentation.

**Q : Combien de paramètres ?**
Environ **13 millions** de paramètres, ~43 Mo de poids. Léger, exécutable sur CPU.

**Q : D'où viennent les poids et qu'est-ce qui est réentraîné ?**
L'encodeur part des poids pré-entraînés `nvidia/mit-b0` (HuggingFace). On réapprend la tête
de classification (segmentation) sur les **6 classes** du projet (fine-tuning).

**Q : Pourquoi le pré-entraînement change-t-il autant les choses ?**
L'encodeur connaît déjà des représentations bas niveau (contours, textures) apprises sur
ImageNet ; il n'a plus qu'à les spécialiser sur l'occupation du sol, au lieu de tout
réapprendre de zéro comme le U-Net.

**Q : Quelle taille d'entrée le modèle attend-il ?**
256×256, 3 canaux RGB normalisés ImageNet. Les logits sortent à résolution réduite et sont
ré-interpolés en 256×256 (bilinéaire) avant l'argmax.

---

## [S07] Fonction de perte (weighted CE, Dice, CE+Dice)

**Q : C'est quoi la cross-entropy pondérée (weighted CE) ?**
Une CrossEntropyLoss qui pénalise chaque pixel mal classé, avec un poids plus fort sur les
classes rares. Elle agit **pixel par pixel**.

**Q : Quelle est la limite de la weighted CE seule ?**
Elle regarde la classification locale et ne garantit pas le recouvrement des objets fins.
Sur la route, le modèle peut apprendre des contours « moyens » → bonne précision locale mais
**IoU faible**.

**Q : C'est quoi le Dice et que mesure-t-il ?**
Le Dice mesure directement le **recouvrement** (overlap) entre la zone prédite et la vérité
terrain, pas pixel à pixel. Il pousse à faire coïncider les surfaces.

**Q : Pourquoi combiner CE + Dice ?**
Complémentarité : la CE apprend à **bien classer** chaque pixel, le Dice pousse à **bien
recouvrir** les surfaces. Ensemble, ils améliorent surtout les objets minoritaires, petits
ou fins.

**Q : Quel est l'effet mesuré du passage à CE+Dice (run 6 → run 7) ?**
Les plus gros gains sur les classes rares : **eau +0,15 d'IoU**, **sport +0,11**.
C'est le changement le plus décisif du projet.

**Q : Quel poids pour le terme Dice ?**
`dice_weight = 1.0` (poids égal entre CE pondérée et Dice).

**Q : Pourquoi ne pas avoir utilisé que le Dice ?**
Le Dice seul est moins stable pour apprendre la classification fine et peut être bruité sur
de très petites classes. La CE apporte le signal de classification pixel par pixel ; les
deux ensemble sont plus robustes.

---

## [S08] Rééquilibrage des classes (median frequency, sampler, focus bâtiment)

**Q : C'est quoi le median frequency balancing ?**
Une méthode de pondération des classes : `poids(classe) = fréquence_médiane / fréquence(classe)`.
La fréquence médiane sert de référence ; une classe plus rare que la médiane a un poids > 1,
une classe plus fréquente un poids < 1.

**Q : Quels poids concrets obtient-on ?**
De **0,117** (fond) à **18,83** (route). La route pèse donc ~160× plus que le fond dans la
perte, ce qui force le modèle à ne pas l'ignorer.

**Q : Pourquoi le median frequency et pas l'inverse de fréquence pur (1/fréquence) ?**
L'inverse pur donne des poids énormes aux classes ultra-rares et déstabilise l'entraînement.
La médiane amortit : les poids restent dans une plage gérable.

**Q : D'où vient cette méthode ?**
Méthode classique et bien documentée pour la segmentation déséquilibrée (issue des travaux
sur SegNet). Simple à calculer une fois la distribution connue.

**Q : C'est quoi le WeightedRandomSampler ?**
Au lieu de tirer les tuiles uniformément à chaque epoch, on donne une **probabilité de
tirage plus forte** aux tuiles contenant du bâtiment. Le modèle voit donc plus souvent des
exemples pertinents.

**Q : Différence entre pondération de loss et sampler ?**
La pondération de loss change **combien** on pénalise une erreur ; le sampler change **à
quelle fréquence** on montre la classe. Ce sont deux leviers complémentaires, pas redondants.

**Q : Comment la classe bâtiment a-t-elle été renforcée spécifiquement ?**
3 leviers : (1) median frequency balancing, (2) **sur-pondération** explicite de sa
contribution à la perte (multiplicateur 1,35 au-delà du poids médian), (3) **sur-échantillonnage**
des tuiles qui en contiennent (boost de tirage 2,0 via WeightedRandomSampler).

**Q : Pourquoi insister sur le bâtiment ?**
C'est la classe qui porte l'objectif métier : c'est elle qu'on compare à la BDTOPO pour
détecter le non-déclaré. Résultat : recall bâtiment de **0,90** sur le run 7.

---

## [S09] Optimisation (batch, accumulation, AMP, clipping)

**Q : Pourquoi un batch size aussi bas (4) ?**
Contrainte mémoire GPU, pas un choix de principe. En 256×256 sur SegFormer, un batch plus
gros ne rentre pas dans la VRAM du GPU Colab (les cartes d'attention prennent beaucoup de
place).

**Q : C'est quoi l'accumulation de gradient et pourquoi l'utiliser ?**
On cumule les gradients de 4 mini-batchs avant un seul pas d'optimiseur. Le modèle « voit »
16 tuiles avant chaque mise à jour → **batch effectif de 16**, tout en ne tenant que 4
images en mémoire. Gradient moins bruité sans exploser la VRAM.

**Q : Réponse courte sur le batch ?**
*Batch 4 par contrainte mémoire, mais batch effectif 16 grâce à l'accumulation de gradient.*

**Q : C'est quoi l'AMP (précision mixte) ?**
Automatic Mixed Precision : la plupart des calculs se font en **float16** au lieu de float32.
Gains : moins de mémoire (donc batch 4 confortable) et plus rapide sur GPU récent.

**Q : Quel est le risque du float16 et comment le gérer ?**
Plage de valeurs limitée : les petits gradients peuvent tomber à 0 (underflow) ou déborder
(overflow). Un **gradient scaler** multiplie la perte avant backward puis la retire avant le
pas ; en cas d'overflow, le pas est sauté et l'échelle réduite automatiquement.

**Q : L'entraînement était-il stable malgré le float16 ?**
Oui : seulement **20 pas sur ~41 100 sautés** (0,05 %) sur le run 7. C'est ce qui permet
d'affirmer la stabilité numérique.

**Q : C'est quoi le gradient clipping ?**
On plafonne la norme du gradient à une valeur max (**1,0**). Évite qu'un batch produisant un
gradient énorme (classes très pondérées, poids 18,83) ne fasse « sauter » le pas et
déstabilise les poids.

**Q : C'est quoi la détection des gradients non finis ?**
On vérifie l'absence de NaN/inf dans les gradients (ça arrive avec le float16 ou des pertes
mal conditionnées). Si détecté, on saute le pas plutôt que de propager des poids corrompus.

**Q : Quelle est la logique d'ensemble de ces garde-fous ?**
Individuellement petits, mais ensemble ils ont rendu les runs reproductibles et évité de
perdre des heures sur une divergence numérique.

**Q : Combien de temps a duré l'entraînement du run 7 ?**
~280 s/epoch (4,7 min), soit ~3,9 h pour 50 epochs et ~41 100 pas d'optimisation.

---

## [S10] Learning rate (OneCycleLR, LR finder)

**Q : C'est quoi le LR finder ?**
Un mini-balayage où le learning rate augmente progressivement (de 1e-6 à 1e-2) en traçant
la loss, pour repérer la zone où elle descend le plus vite. Ici, cette zone est autour de
**1e-2**.

**Q : Piège classique — pourquoi pas 1e-2 puisque le finder le recommande ?**
Parce que 1e-2 s'est révélé **trop agressif** sur ce jeu déséquilibré : loss qui oscille,
premiers overflows AMP. On a retenu un max LR plus conservateur de **1e-4**. Le finder a
servi à *borner* la recherche, pas à imposer la valeur finale. Réponse en un mot : **stabilité**.

**Q : C'est quoi OneCycleLR ?**
Un scheduler en courbe « en cloche » : le LR monte jusqu'à son maximum sur la première partie
(exploration) puis redescend doucement jusqu'à très bas (convergence fine). Convergence plus
rapide et plus propre qu'un LR constant, moins de réglage manuel epoch par epoch.

**Q : Quel max LR et quel weight decay ?**
Max LR = **1e-4**, weight decay = **0,01** (régularisation L2 classique contre le
surapprentissage).

**Q : Le LR finder a-t-il dicté le réglage final ?**
Non. Il a objectivé et cadré la recherche pour ne pas régler à l'aveugle, mais la valeur
finale (1e-4) a été choisie pour la stabilité, en dessous de la recommandation brute.

---

## [S11] Métriques d'évaluation

**Q : Quelle est la métrique principale et pourquoi ?**
La **mIoU foreground** (mean IoU sur les seules classes d'intérêt, hors fond). L'IoU mesure
le recouvrement réel prédiction/vérité terrain ; le « foreground » évite que le fond
dominant gonfle artificiellement le score.

**Q : C'est quoi l'IoU (Intersection over Union) ?**
IoU = intersection / union entre la zone prédite et la zone réelle d'une classe. 1 = parfait,
0 = aucun recouvrement. Métrique de référence en segmentation.

**Q : Pourquoi pas l'accuracy globale comme métrique principale ?**
Avec 66 % de fond, l'accuracy est trompeuse : prédire le fond partout donne déjà ~66 %.
L'IoU par classe et la mIoU foreground reflètent mieux la qualité réelle.

**Q : Différence precision / recall ?**
La **precision** mesure les faux positifs (parmi ce que je prédis classe X, combien est
juste) ; le **recall** mesure les faux négatifs (parmi les vrais X, combien je retrouve).

**Q : C'est quoi le F1 et pourquoi l'utiliser ?**
Moyenne harmonique précision-rappel. Robuste au déséquilibre des classes, résume en un seul
chiffre l'équilibre faux positifs / faux négatifs.

**Q : C'est quoi le support ?**
Le nombre de pixels par classe. Sert à pondérer la lecture des autres scores (un IoU sur une
classe à 0,33 % se lit différemment d'un IoU sur une classe à 18 %).

**Q : Comment les résultats sont-ils exportés ?**
En JSON, pour comparer les runs entre eux, repérer des dérives et documenter les choix.
Réutilisés tels quels pour les tableaux et figures du rapport.

**Q : Auriez-vous pu utiliser mAP (mean Average Precision) ?**
Le mAP est surtout la métrique de la **détection d'objets** (bounding boxes). Pour la
segmentation sémantique, l'IoU/mIoU est plus adaptée. Le mAP aurait du sens si on passait
en détection d'instances.

---

## [S12] Résultats chiffrés (run 6 vs run 7)

**Q : Qu'est-ce qui distingue le run 6 du run 7 ?**
Run 6 = weighted CE seule, 19 epochs, meilleure epoch à la 9e. Run 7 = CE+Dice + focus
bâtiment (sur-pondération + sur-échantillonnage), 50 epochs. Même architecture (SegFormer-B0).

**Q : Quels sont les résultats globaux du run 7 ?**
mIoU (avg) 0,564, **mIoU foreground 0,5545**, accuracy globale 0,741.

**Q : Progression run 6 → run 7 sur les indicateurs globaux ?**
mIoU fg : 0,484 → 0,554 (+0,070). Accuracy : 0,670 → 0,741 (+0,071).

**Q : IoU par classe sur le run 7 ?**
Fond 0,613 ; bâtiment 0,735 ; route 0,027 ; végétation 0,577 ; eau 0,775 ; sport 0,658.

**Q : Quelles sont les classes les mieux segmentées ?**
**Eau** (IoU 0,775, recall 0,921) et **bâtiment** (IoU 0,735, recall 0,902). Leurs surfaces
homogènes (eau) ou leur contexte urbain clair (bâtiment) facilitent la segmentation.

**Q : Quels gains les plus spectaculaires entre les deux runs ?**
Eau **+0,152** d'IoU et sport **+0,112** : classes rares, mais mieux traitées par CE+Dice et
l'entraînement prolongé.

**Q : Quel est le chiffre le plus important du projet et pourquoi ?**
Le **recall bâtiment de 0,90** (run 7) : pour ne pas manquer une construction non déclarée,
il faut d'abord détecter de façon fiable les pixels de bâti.

**Q : Le F1 bâtiment ?**
0,85 (run 7). IoU bâtiment 0,735.

---

## [S13] Le cas de la route

**Q : Pourquoi la route a un IoU si faible (0,027) ?**
Parce qu'elle a beaucoup de faux positifs (précision 0,03). Le modèle détecte bien les
pixels de route (recall 0,80) mais déborde sur les surfaces minéralisées proches (parkings,
cours).

**Q : Recall 0,80 mais IoU 0,027 — comment expliquer cette contradiction ?**
Recall élevé = on retrouve les vrais pixels de route. IoU faible = beaucoup de faux positifs.
L'IoU pénalise l'union (prédiction + réel), donc les débordements la font chuter.

**Q : Quelle est la cause profonde dans les données ?**
Dans la BDTOPO, la route est annotée par un **trait fin au centre de la chaussée** (tronçon),
pas par la surface entière. Le modèle généralise à partir d'une annotation quasi linéaire
vers la surface réelle, donc il déborde.

**Q : Quelle leçon en tirer ?**
Une métrique basse ne traduit pas toujours un mauvais modèle, parfois une **vérité terrain
inadaptée** à la tâche. La route souffre à la fois de sa rareté (0,33 %) et de son annotation
linéaire.

---

## [S14] Diagnostic, généralisation, surapprentissage

**Q : Y a-t-il du surapprentissage ?**
Non, pas marqué. L'écart train/val sur la mIoU foreground n'est que de **0,069** (run 7),
niveau sain.

**Q : Comment avez-vous surveillé la généralisation ?**
Suivi du `best_epoch`, des courbes d'apprentissage, des overflows AMP et du gap train/val.
`eval.py` inclut un diagnostic de surapprentissage avec recommandations.

**Q : Qu'apporte la matrice de confusion ?**
Normalisée par classe réelle, sa diagonale donne les recalls : bâtiment 0,90, eau 0,92,
sport 0,86 bien retrouvés ; fond seulement 0,66 (il récupère des pixels des classes voisines).
La route a 0,80 en diagonale mais son IoU reste faible à cause des faux positifs (que cette
normalisation ne montre pas).

**Q : Conclusion principale du diagnostic ?**
Les gains les plus solides viennent de la **combinaison** loss adaptée + rééquilibrage
explicite + pipeline propre, davantage que de l'architecture seule. Le SegFormer apporte un
cadre moderne mais ne fait pas de miracles si la chaîne amont est défaillante.

**Q : Comment être sûr qu'un gain n'est pas dû au hasard ?**
Grâce au suivi par run (history, diagnostics, métriques foreground séparées) et à la baseline
U-Net partageant données et évaluation. Le passage run 6 → run 7 a été isolé et mesuré à
architecture constante.

---

## [S15] Détection de constructions illégales (pipeline)

**Q : Comment passe-t-on du masque de segmentation à la détection ?**
On confronte pixel à pixel la classe **bâtiment prédite** au masque **bâtiment BDTOPO**.
Tout pixel prédit bâti mais non déclaré devient un candidat « non déclaré ».

**Q : Quelle est la formule de la détection ?**
`non_déclaré = (prédiction == bâtiment) ET (BDTOPO != bâtiment)`. Simple opération booléenne,
sans seuil arbitraire.

**Q : Pourquoi le recall bâtiment est-il déterminant ici ?**
Pour ne pas manquer une construction non déclarée, le modèle doit d'abord détecter de façon
fiable les pixels de bâti. Le recall 0,90 du run 7 garantit qu'on rate peu de bâti réel.

**Q : Comment convertit-on les pixels en surface ?**
À 15 cm/pixel, chaque pixel couvre **0,0225 m²** (0,15 × 0,15). On multiplie le nombre de
pixels d'écart par ce facteur pour obtenir une surface estimée.

**Q : Comment hiérarchisez-vous les alertes ?**
3 régimes d'écart : nul/quasi nul (modèle = BDTOPO), faible (quelques dizaines de pixels =
bruit de bordure / décalage), notable (centaines de pixels formant une emprise cohérente =
à vérifier). Évite de traiter chaque pixel isolé comme une alerte.

---

## [S16] Validation par simulation

**Q : Pourquoi une validation par simulation ?**
Mesurer la performance de détection sur données réelles est impossible faute de vérité
terrain sur les constructions réellement illégales. On simule donc un cas connu.

**Q : Comment fonctionne la simulation ?**
On retire artificiellement le plus grand bâtiment **déclaré** du masque BDTOPO d'une tuile
(comme s'il n'avait jamais été déclaré), puis on vérifie que le pipeline le fait ressortir
comme « non déclaré ». Le taux de récupération quantifie la capacité de détection.

**Q : Quel résultat obtenez-vous ?**
Un bâtiment d'environ **1 320 m²** retiré du référentiel est **re-détecté à 100 %**. La
chaîne complète sait faire ressortir une construction absente de la BDTOPO, du moment
qu'elle est correctement segmentée.

**Q : Quelle est la vraie limite révélée par la simulation ?**
La qualité de segmentation : un bâtiment mal capté (petite emprise, faible contraste) ne
serait que partiellement récupéré.

**Q : Comment est repéré « le plus grand bâtiment » techniquement ?**
Étiquetage en composantes connexes (4-connexe) du masque bâtiment, puis sélection de la
plus grande composante (au-dessus d'un seuil de 30 pixels).

---

## [S17] Démonstrateur Streamlit et recette d'inférence

**Q : Sur quoi tourne le démonstrateur ?**
Application Streamlit, inférence **locale sur CPU** avec le SegFormer-B0 du run 7 (~13 M de
paramètres). Une tuile 256×256 tient largement en mémoire, donc démo interactive sans GPU.

**Q : Qu'affiche la démo pour chaque tuile ?**
4 vues : l'orthophoto d'origine, la prédiction du modèle, la référence BDTOPO, et la carte
des candidats « non déclarés » surlignés en **magenta** + la surface en m².

**Q : La recette d'inférence est-elle fidèle à l'entraînement ?**
Oui, c'est crucial pour que les métriques de validation restent valables : resize bilinéaire
256×256, conversion en [0,1], normalisation ImageNet (mêmes stats que l'encodeur pré-entraîné),
logits ré-interpolés en 256×256 puis argmax par pixel.

**Q : Comment le masque BDTOPO est-il rééchantillonné ?**
Au plus proche voisin (`nearest`), pour garder des identifiants de classe entiers et ne pas
créer de valeurs intermédiaires parasites.

**Q : Comment évitez-vous de saturer la RAM / faire crasher la démo ?**
`@st.cache_resource` charge le modèle une seule fois, `torch.set_num_threads(2)`, inférence
sous `torch.no_grad()`, **une tuile à la fois** (jamais les 100 en RAM). Contrainte machine :
~3,5 Go RAM dispo.

**Q : Pourquoi un venv Python 3.12 séparé ?**
Le venv principal est en Python 3.14, incompatible avec les wheels torch. Torch CPU pinné,
installé avec `--no-cache-dir` pour éviter un pic disque (une session précédente avait crashé
sous pression disque).

**Q : Quelles pages comporte l'app ?**
Multi-pages via `st.sidebar.radio` : Contexte → Données → Métriques (run 6 vs 7) →
Démo détection (cœur) → Bilan.

**Q : Comment éviter les chargements longs pendant la soutenance ?**
Lancer l'app à froid avant (télécharge la config `nvidia/mit-b0`, met le cache à chaud),
pré-charger le modèle une fois, repérer 2-3 tuiles à l'avance (une avec écart net, une
propre, une avec écart mineur).

---

## [S18] Reproductibilité et suivi

**Q : Comment l'entraînement est-il rendu reproductible ?**
Graine fixée (**seed 42**), découpage train/val déterministe (split 80/20), checkpoints
sauvegardés par run (`models/{run_id}/`) en gardant le meilleur epoch et le dernier.

**Q : Quel est le split train/val ?**
80/20 : **47 179 tuiles** d'entraînement, **11 795** de validation.

**Q : Quels artefacts de suivi génère chaque run ?**
`history.csv/json` (perte, mIoU, F1, accuracy, LR, norme du gradient epoch par epoch),
`training_curves.png`, `validation_preview.png`, `diagnostics.json` (best epoch, gap
train/val, overflows AMP), `lr_finder.png`, `final_val_metrics.json`, `class_distribution.json`.

**Q : À quoi a servi ce suivi ?**
À rattacher les gains à des causes précises (fonction de perte, rééquilibrage, durée) plutôt
qu'à de la chance, et à comparer les expériences sans tout relancer.

**Q : Quelle est la config exacte du run 7 ?**
SegFormer-B0 (`nvidia/mit-b0`), entrée 256×256, batch 4 × accumulation 4 (= 16 effectif),
50 epochs, base_lr 1e-4, weight decay 0,01, OneCycleLR, AMP, perte `ce_dice` (dice_weight 1.0),
seed 42, split 80/20, LR finder activé.

---

## [S19] Limites et faux positifs

**Q : Un écart prédiction/BDTOPO est-il toujours une construction illégale ?**
Non. Causes bénignes : décalage de géoréférencement, débordement de toiture, ombre portée,
ou simple décalage temporel entre l'orthophoto (2021) et la mise à jour de la BDTOPO.

**Q : Que fait réellement l'outil ?**
Il **présélectionne des candidats** à vérifier, il ne tranche pas sur la légalité. Il réduit
fortement la surface à inspecter manuellement.

**Q : Exemple de faux positif typique ?**
Sur une tuile, un écart de ~43 m² correspondant à des débordements de toiture : imprécision
des contours, pas une vraie construction non déclarée.

**Q : Quelles ont été les principales difficultés du projet ?**
Alignement IGN/BDTOPO parfois imparfait, fichiers `.jp2`/`.shp` lourds sous Colab, déséquilibre
marqué (fond 66 % vs route 0,33 %), annotation linéaire des routes, sensibilité du résultat à
la qualité des masques.

**Q : Quel a été le principal verrou scientifique ?**
Le déséquilibre extrême des classes combiné à des annotations imparfaites (route linéaire,
décalages géométriques). La réponse : pondération + perte adaptée + entraînement stable.

---

## [S20] Perspectives et améliorations

**Q : Quelles architectures plus ambitieuses tester ?**
SegFormer-B3/B5, Mask2Former, ou SAM, pour mesurer jusqu'où le gain de capacité améliore la
segmentation sur scènes urbaines complexes.

**Q : Quel post-traitement ajouterait de la valeur ?**
Lissage des contours et réduction des artefacts : CRF (Conditional Random Fields) ou
opérations morphologiques.

**Q : Quelle est la piste la plus actionnable pour le métier ?**
La **détection de changement** : comparer deux orthophotos à des dates différentes pour
repérer les constructions apparues entre-temps. Elle réglerait en partie les faux positifs
en se concentrant sur les nouveautés postérieures au référentiel.

**Q : Comment améliorer encore les performances ?**
Renforcer la classe bâtiment (sur-échantillonnage et pondération ciblée), enrichir le dataset
(données synthétiques), entraînement plus long, ou modèles plus lourds.

**Q : Priorité court terme vs moyen terme ?**
Court terme : consolider la classe bâtiment (porte l'objectif métier). Moyen terme : détection
de changement multi-dates.

---

## [S21] Questions pièges et transverses

**Q : Pourquoi pas de validation croisée (k-fold) ?**
Sur 58 974 tuiles, un split 80/20 fixe et déterministe suffit pour une estimation fiable, et
le k-fold multiplierait par k un entraînement déjà à ~4 h/run. Le suivi du gap train/val
joue le rôle de garde-fou de généralisation.

**Q : Pourquoi pas de Grid Search sur les hyperparamètres ?**
Coût prohibitif en Deep Learning (chaque run = heures sur GPU). On a procédé par itérations
raisonnées (run 6 → run 7) en isolant un facteur à la fois, et le LR a été cadré par le LR
finder plutôt que par un balayage exhaustif.

**Q : Avez-vous utilisé des techniques d'interprétabilité (Grad-CAM, SHAP) ?**
On s'appuie surtout sur l'**analyse visuelle** (image / vérité terrain / prédiction / IoU par
classe) et la **matrice de confusion**, qui sont les outils naturels en segmentation. Grad-CAM
serait une extension possible.

**Q : Pourquoi le fond a-t-il un IoU/recall modeste (0,61 / 0,66) ?**
Parce qu'on l'a volontairement dépénalisé (poids 0,117) pour forcer l'apprentissage des
classes utiles. Le fond récupère des pixels des classes voisines, mais c'est un compromis
assumé : on privilégie la qualité foreground.

**Q : Le modèle est-il utilisable en production tel quel ?**
Comme **aide à la décision** oui (présélection de candidats), mais pas comme système de
verdict automatique. Il faut une vérification humaine et idéalement un croisement avec des
dates de référentiel.

**Q : Qu'est-ce qui a apporté le plus gros gain : architecture ou pipeline ?**
Le pipeline (perte CE+Dice, rééquilibrage, stabilité d'entraînement) plus que l'architecture.
Le passage CNN → Transformer compte moins que le transfert pré-entraîné et la fonction de
perte adaptée.

**Q : Si vous deviez refaire le projet, que changeriez-vous ?**
Annoter la route par surface plutôt que par tronçon linéaire (ou la traiter à part), et
intégrer dès le départ la dimension temporelle (détection de changement).

**Q : Le modèle généralise-t-il hors du 93 ?**
Non testé hors 93. Le 93 est dense et urbain ; en zone rurale (objets plus dispersés), la
généralisation serait probablement inégale. À valider sur d'autres départements.

**Q : Pourquoi 6 classes et pas plus / moins ?**
6 = fond + 5 classes d'occupation du sol pertinentes et disponibles dans la BDTOPO. Le
bâtiment porte l'objectif ; les autres apportent du contexte et évitent que tout le reste
soit confondu avec du bâti.

**Q : Comment gérez-vous les effets de bord du découpage en tuiles ?**
C'est une limite identifiée (objets coupés en bordure de tuile). Atténuée par le
redimensionnement et le contexte 256×256 ; un post-traitement ou un recouvrement de tuiles
pourrait l'améliorer.

---

## [S22] Mémo chiffres clés

- Résolution : **15 cm/pixel** → 1 pixel = **0,0225 m²**.
- Dataset : **666 dalles JP2** → **58 974 tuiles** ; filtre « < 1 % annoté ».
- Split : **47 179** train / **11 795** val (80/20).
- Distribution : fond 66 %, bâtiment 18,1 %, végétation 13,2 %, eau 1,44 %, sport 0,91 %,
  route 0,33 %.
- Poids median frequency : fond **0,117** → route **18,83**.
- SegFormer-B0 : ~**13 M** paramètres, ~**43 Mo**, encodeur `nvidia/mit-b0`.
- Run 7 : mIoU fg **0,5545**, accuracy **0,741**, **recall bâtiment 0,90**, F1 bâtiment 0,85.
- IoU run 7 : eau 0,775, bâtiment 0,735, sport 0,658, végétation 0,577, fond 0,613, route 0,027.
- Gains run 6→7 : eau +0,152, sport +0,112, mIoU fg +0,070, accuracy +0,071.
- Route : IoU 0,027, recall 0,80, precision 0,03 (annotation linéaire = tronçon central).
- Généralisation : gap train/val mIoU fg **0,069** (sain) ; overflows AMP **20 / 41 100** (0,05 %).
- Entraînement run 7 : 50 epochs, ~280 s/epoch, ~3,9 h, ~41 100 pas, batch 4 × accum 4 = 16.
- LR : finder ~1e-2, max LR retenu **1e-4** (OneCycleLR), weight decay 0,01, seed 42.
- Détection simulée : bâtiment de **1 320 m²** retiré → re-détecté à **100 %**.
