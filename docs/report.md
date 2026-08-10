# Détection de constructions illégales
## par segmentation sémantique sur orthophotos IGN

Rapport final - DataScientest

Hicham Berrada | 22/06

# Introduction

Les orthophotos aériennes actuelles offrent une résolution suffisante pour une analyse fine du terrain. En parallèle, les référentiels gouvernementaux recensent les bâtiments déclarés.
Le projet consiste à repérer des constructions potentiellement illégales à partir d'orthophotos IGN. L'énoncé est simple, mais sa mise en œuvre demande de croiser des images très détaillées, des référentiels géographiques et des masques de segmentation parfois imparfaits.

Au-delà de la production d'une carte de classes, il a fallu construire une chaîne complète, du prétraitement à l'analyse des résultats, sur un terrain difficile pour un modèle: images hétérogènes, forte présence du fond, classes rares et petits décalages de géoréférencement.

![Vue d'ensemble du projet](assets/hero.png)

# 1. Contexte et objectif

Le point de départ du projet est une question opérationnelle: comment repérer automatiquement des constructions potentiellement illégales à partir d'orthophotos IGN? La réponse technique choisie repose sur la segmentation sémantique, car cette approche permet de traiter le problème au niveau pixel plutôt qu'au niveau image. On obtient ainsi une lecture fine des zones bâties, des routes, de la végétation, de l'eau et des terrains de sport.

Comparée à une simple classification d'image, cette approche rend la confrontation avec les données administratives plus précise et distingue les objets allongés ou discontinus, utiles pour les routes et certains contours de bâtiments. Les sorties obtenues sont directement exploitables et faciles à visualiser.

Deux familles de modèles ont été envisagées: un U-Net convolutionnel entraîné from scratch, comme première baseline, et un SegFormer-B0 pré-entraîné via HuggingFace. Le U-Net a servi de point de départ exploratoire pour vérifier que la chaîne de données tenait la route; c'est ensuite le SegFormer-B0 qui a été retenu pour toutes les expériences chiffrées présentées ici, l'apport d'un encodeur pré-entraîné s'étant révélé déterminant sur un jeu aussi déséquilibré.

# 2. Données et préparation

## 2.1 Sources utilisées

Le projet repose sur deux familles de données complémentaires, couvrant le département de la Seine-Saint-Denis (93) sur des orthophotos de 2021. Les orthophotos IGN constituent la base visuelle principale: elles fournissent une image aérienne à la résolution de **15 cm/pixel** (code `0M15` dans le nom des fichiers du dataset), en 3 bandes RGB, au format JPEG2000 (`.jp2`), et géoréférencée. Les vecteurs BDTOPO complètent cette vision en apportant les couches thématiques nécessaires pour reconstruire les masques de segmentation.

Ce couple de sources combine une information continue, issue de l'image, et une information structurée, issue des shapefiles. Cinq classes d'occupation du sol sont extraites des shapefiles:

- **bâtiment** (`BATI/BATIMENT.shp`)
- **route** (`TRANSPORT/TRONCON_DE_ROUTE.shp`)
- **végétation** (`OCCUPATION_DU_SOL/ZONE_DE_VEGETATION.shp`)
- **eau** (`HYDROGRAPHIE/SURFACE_HYDROGRAPHIQUE.shp`)
- **terrain de sport** (`BATI/TERRAIN_DE_SPORT.shp`)

En les combinant, on dispose d'une annotation automatique plutôt que d'une simple observation visuelle.

Sur le plan géométrique, les données sont exploitées dans une projection Lambert 93 cohérente avec les référentiels français. Cette cohérence limite les décalages lors de la rasterisation, même si de petites erreurs d'alignement peuvent subsister localement. Ces écarts sont discutés plus loin, car ils influencent la qualité des masques produits et la pertinence de certaines prédictions.

![Exemple de tuile et de masque](assets/montage_tuiles.png)

## 2.2 Constitution du dataset

La génération du dataset a été automatisée dans `colab_generate_dataset.py`. Le script enchaîne les opérations dans un ordre fixe pour garantir la reproductibilité: découpe de l'orthophoto, rasterisation des vecteurs, filtrage des tuiles trop pauvres en annotations et export dans une arborescence standardisée. Cet ordre fixe simplifie ensuite l'entraînement et l'évaluation.

On part de tuiles de taille constante 5000x5000 pour:
- Découper les orthophotos en tuiles de 500x500 avant redimensionnement en 256x256.
- Rasteriser les shapefiles pour produire des masques multi-classes à valeurs discrètes.
- Supprimer les tuiles contenant moins de 1% de pixels annotés afin d'éviter les exemples quasi vides.
- Organiser le dataset pour être prêt pour l'entraînement du modèle.

Le pipeline a traité **666 dalles JP2** couvrant la Seine-Saint-Denis, pour un total de **58 974 tuiles** générées (soit une moyenne d'environ 89 tuiles par dalle). Chaque tuile est exportée en PNG 256x256 avec son masque de segmentation associé. L'ensemble du dataset a été archivé au format zip pour faciliter son transfert vers Google Drive. Au lancement de chaque entraînement, le script copie le zip depuis Google Drive vers le SSD local de l'environnement Colab (`/content/local_dataset/`), l'extrait, puis supprime l'archive pour libérer l'espace. Cette copie locale évite les accès répétés à Google Drive (beaucoup plus lents) et accélère significativement le chargement des tuiles pendant l'entraînement.

La distribution des pixels par classe dans le dataset final est la suivante:

| Classe | Pixels | Proportion |
| --- | --- | --- |
| Fond (non annoté) | 10 989 956 532 | **66,0 %** |
| Bâtiment | 3 017 189 211 | **18,1 %** |
| Végétation | 2 197 293 000 | **13,2 %** |
| Eau | 240 304 021 | **1,44 %** |
| Terrain de sport | 150 951 604 | **0,91 %** |
| Route | 54 305 632 | **0,33 %** |
| **Total** | **16 650 000 000** | **100 %** |

Le déséquilibre est frappant: la classe `route` est **200 fois moins représentée** que le fond et **55 fois moins** que les bâtiments. Cette répartition justifie les stratégies de pondération adoptées plus loin.

Ce filtre de 1% a un effet net. Sans lui, une grande partie des tuiles serait dominée par le fond, ce qui aggraverait le déséquilibre des classes et ralentirait l'apprentissage. Le filtrage ne résout pas le déséquilibre, mais il réduit le bruit et concentre l'entraînement sur les zones informatives.

La taille des tuiles résulte d'un compromis. Des fenêtres trop grandes rendent le chargement coûteux et diluent les objets d'intérêt; des fenêtres trop petites cassent le contexte spatial. Le redimensionnement en 256x256 offre un format stable pour les modèles, avec une résolution suffisante pour les structures bâties.

![Distribution des classes](assets/distribution_classes.png)

## 2.3 Visualisation et contrôle qualité

Avant de lancer l'entraînement, plusieurs vérifications visuelles ont été effectuées. L'objectif était de contrôler l'alignement entre l'orthophoto et les shapefiles, la cohérence du masque rasterisé et la couverture globale des zones retenues. La qualité des modèles en aval en dépend directement.

Les contrôles ont fait apparaître des situations variées. Sur les zones bien alignées, les contours des bâtiments coïncident avec les objets visibles sur l'image. Ailleurs, un léger décalage géométrique apparaît, acceptable pour une segmentation large mais gênant pour les objets fins. Certaines dalles, enfin, sont trop pauvres en annotations, ce qui justifie le filtrage automatique appliqué au dataset.

Au-delà du simple alignement, ces visualisations permettent aussi d'anticiper les difficultés d'apprentissage. Les classes comme l'eau (1,44 %), les terrains de sport (0,91 %) ou les routes (0,33 %) sont rares et spatialement dispersées. Le cas de la route est particulier: dans les masques, elle n'est représentée que par un segment fin correspondant au centre de la chaussée (tronçons BDTOPO) et non par la surface entière, ce qui complique d'autant la tâche du modèle. À l'inverse, le fond représente **66 %** des pixels et les bâtiments **18 %**. Cette structure impose des stratégies de pondération (comme le *median frequency balancing*, qui attribue un poids de **18,83** à la classe route contre 0,117 au fond) et un suivi de métriques adaptées.

![Contrôle qualité des masques](assets/cell21_recolored.png)

La phase de préparation a transformé des sources géographiques brutes en un ensemble exploitable par des réseaux de neurones, et fixé les conventions du projet: classes retenues, granularité spatiale, règle d'exclusion des exemples faibles et structure des sorties. Disposer d'une base propre est indispensable: en cas d'échec d'un modèle, il faut pouvoir distinguer un problème de jeu d'entraînement, un masque mal aligné, une classe trop rare ou une limite réelle de l'architecture.

## 2.4 Lecture statistique de la distribution des classes

La distribution des pixels vue plus haut ne sert pas seulement à constater le déséquilibre, elle a aussi orienté plusieurs choix d'entraînement. On peut en retenir trois points.

Le premier concerne l'affichage. Sur la figure 4, les effectifs sont tracés en échelle logarithmique, car en échelle linéaire les cinq classes utiles sont totalement écrasées par le fond et la route (54 millions de pixels contre presque 11 milliards pour le fond) devient quasiment invisible. C'est seulement avec cette échelle qu'on arrive à voir le rapport de 1 à 200 entre la route et le fond.

Le deuxième point est que les classes ne sont pas toutes rares de la même façon. On peut les ranger en trois groupes: une classe qui domine (le fond, 66 %), deux classes assez fréquentes (bâtiment 18 %, végétation 13 %) et trois classes rares sous 1,5 % (eau 1,44 %, sport 0,91 %, route 0,33 %). On retrouve à peu près ce classement dans les résultats de la section 4: les classes fréquentes et celles qui sont visuellement homogènes sont bien segmentées, alors que la route, à la fois rare et annotée en lignes fines, reste le cas le plus compliqué.

Enfin, les poids du median frequency balancing suivent cette distribution mais à l'envers: la classe du milieu sert de référence (poids autour de 1), le fond descend à 0,117 et la route monte à 18,83. La répartition observée est donc reprise telle quelle dans la fonction de perte, pour compenser le biais qu'elle créerait sinon.

# 3. Approche de modélisation

## 3.1 Modèles retenus

Deux architectures encadrent le problème: le U-Net comme baseline (convolutionnel, rapide, facile à interpréter) et le SegFormer-B0, un Transformer pré-entraîné. Le U-Net a confirmé très tôt qu'un réseau entraîné from scratch peinait à dépasser le fond sur un jeu aussi déséquilibré, ce qui a motivé le passage à un encodeur pré-entraîné. La comparaison chiffrée détaillée en section 4 porte donc sur deux configurations du SegFormer-B0 (runs 6 et 7), qui isolent l'effet de la fonction de perte à architecture constante.

| Modèle | Nature | Intérêt |
| --- | --- | --- |
| U-Net | CNN entraîné from scratch | Baseline claire, robuste et simple à relancer. |
| SegFormer-B0 | Transformer pré-entraîné | Architecture plus récente, potentiellement plus performante. |

Le SegFormer-B0 utilise un encodeur Transformer (MiT-b0) qui sort des représentations à plusieurs échelles, puis un décodeur assez simple basé sur des couches MLP. D'après ce que j'ai compris, c'est ce qui lui permet de rester léger: environ **13 millions** de paramètres (à peu près 43 Mo de poids), donc assez petit pour faire tourner l'inférence en local sur CPU. L'encodeur n'est pas entraîné de zéro, il part des poids pré-entraînés `nvidia/mit-b0` récupérés sur HuggingFace, et seule la tête de classification est réapprise sur les six classes du projet.

Le fait de partir d'un encodeur déjà pré-entraîné a vraiment changé les choses. Le U-Net, lui, partait de zéro sans aucune connaissance des images et devait tout apprendre sur un jeu très déséquilibré: il a vite plafonné en prédisant surtout le fond. Le SegFormer profite au contraire de représentations bas niveau (contours, textures) déjà apprises, qu'il n'a plus qu'à spécialiser sur l'occupation du sol. Je pense que c'est surtout ce transfert qui explique l'écart avec la baseline, plus que le fait d'utiliser un Transformer en soi.

## 3.2 Entraînement

L'entraînement a été organisé pour rester reproductible. Le split adopté est de 80% pour l'entraînement (47 179 tuiles) et 20% pour la validation (11 795 tuiles), avec une attention particulière portée au rééquilibrage des classes. La méthode de `median frequency balancing` a été retenue pour limiter l'effet d'écrasement des classes rares par le fond: les poids obtenus vont de **0,117** (fond) à **18,83** (route).

- Augmentations géométriques: flips horizontaux et verticaux, rotations aléatoires.
- Taille d'entrée: **256x256**, batch size: **4** avec accumulation sur 4 pas, soit un batch effectif de **16**.
- Optimisation stabilisée via AMP et accumulation de gradients.
- Scheduler `OneCycleLR` (max LR: 1e-4, weight decay: 0,01).
- Recherche automatique du learning rate avant certains runs.
- Sauvegarde des checkpoints dans `models/{run_id}/`.

Sur des images de grande taille avec des classes déséquilibrées, la stabilité de l'optimisation conditionne fortement l'exploitabilité d'un run. C'est pourquoi des mécanismes de suivi et de reprise ont été mis en place dès le départ.

![Courbes d'entraînement](../models/7/training_curves.png)

Pour réduire les instabilités, le script combine `ce_dice`, `gradient clipping`, détection des gradients non finis et suivi des overflows AMP. Le passage à une perte `CE + Dice` a apporté le gain le plus visible: la composante Dice favorise le recouvrement global et aide sur les objets peu fréquents.

Concrètement, le run 7 (SegFormer-B0, 50 epochs, perte CE+Dice) a nécessité environ **280 secondes par epoch** (4,7 min), soit près de **3,9 heures** d'entraînement total pour environ **41 100 pas d'optimisation**. En comparaison, le run 6 (19 epochs, perte weighted CE seule) s'arrêtait à la 9e epoch comme meilleur point.

Le réglage du learning rate a également été rationalisé. Le LR finder situe la zone de descente la plus rapide de la loss autour de 1e-2, mais cette valeur s'est révélée trop agressive sur ce jeu déséquilibré (loss instable, premiers overflows AMP). Un maximum plus conservateur de **1e-4** a donc été retenu pour `OneCycleLR`, qui conserve malgré tout une dynamique plus nette qu'un pas constant. Le LR finder n'a donc pas dicté la valeur finale mais a borné la recherche et évité de partir à l'aveugle. On gagne ainsi en stabilité et en lisibilité du réglage.

## 3.3 Choix techniques d'optimisation

Plusieurs réglages d'optimisation ont un effet direct sur la qualité et la stabilité des runs. Ils sont détaillés ici car, sur une tâche aussi déséquilibrée, ils pèsent autant que le choix d'architecture.

### Taille de batch et accumulation de gradient

La taille de batch (**4**) n'est pas vraiment un choix théorique, c'est surtout une contrainte de mémoire: en 256x256 sur le SegFormer, un batch plus gros ne rentre pas dans la VRAM du GPU Colab (les cartes d'attention du Transformer prennent pas mal de place). Pour ne pas se retrouver avec un gradient trop bruité à cause de ces petits batchs, on accumule les gradients de **4 mini-batchs** avant de faire un pas d'optimiseur, ce qui revient à un **batch effectif de 16**. On a donc un gradient plus stable sans faire exploser la mémoire.

### Rééquilibrage par median frequency balancing

Le fond fait 66 % des pixels et la route seulement 0,33 %. Si on ne corrige rien, le modèle a tout intérêt à prédire le fond presque partout: il atteint mécaniquement 66 % d'accuracy sans rien apprendre d'utile. Le median frequency balancing donne à chaque classe un poids inversement proportionnel à sa fréquence, en prenant la fréquence médiane comme point de repère:

```
poids(classe) = fréquence_médiane / fréquence(classe)
```

Du coup, une classe plus rare que la médiane reçoit un poids supérieur à 1, et une classe plus fréquente un poids inférieur à 1. Ici les poids vont de **0,117** (fond) à **18,83** (route): la route compte donc environ 160 fois plus que le fond dans la perte. On aurait pu prendre l'inverse de fréquence pur (`1 / fréquence`), mais ça donne des poids énormes aux classes ultra-rares et ça rend l'entraînement instable; passer par la médiane garde des valeurs plus raisonnables.

### Fonction de perte: CE + Dice

La cross-entropy pondérée travaille pixel par pixel: elle pénalise chaque pixel mal classé, et un peu plus fort sur les classes rares. Son défaut, c'est qu'elle regarde surtout la classification locale et ne garantit pas que les objets fins soient bien recouverts; sur la route par exemple, le modèle peut apprendre des contours « moyens » avec une bonne précision mais un IoU qui reste faible. Le **Dice**, lui, mesure directement le recouvrement entre la zone prédite et la vérité terrain. En additionnant les deux, la cross-entropy s'occupe de bien classer chaque pixel et le Dice pousse à faire coïncider les surfaces. C'est ce passage de la weighted CE à CE + Dice (entre le run 6 et le run 7) qui explique la plus grosse partie des gains sur les classes minoritaires: **+0,15 d'IoU sur l'eau** et **+0,11 sur le sport**.

### Précision mixte (AMP) et stabilité numérique

L'entraînement tourne en précision mixte (AMP): la plupart des calculs se font en float16, ce qui prend moins de mémoire et va plus vite sur GPU. Le souci, c'est que le float16 couvre une plage de valeurs assez réduite, donc un gradient scaler multiplie la perte avant la rétropropagation pour éviter que les petits gradients ne soient arrondis à zéro; et quand un dépassement (overflow) arrive, le pas est sauté et l'échelle réduite automatiquement. À ça s'ajoutent trois garde-fous: le **gradient clipping** (norme limitée à 1,0) pour éviter les pas trop violents liés aux classes très pondérées, la **détection des gradients non finis** pour jeter les pas qui contiennent des NaN ou des inf, et le **suivi des overflows AMP** pour vérifier que tout reste stable. Sur le run 7, seulement **20 pas sur environ 41 100** ont été sautés (0,05 %), ce qui montre que l'entraînement est resté stable malgré le float16.

### Learning rate: OneCycleLR et LR finder

Le LR finder balaye petit à petit le learning rate (de 1e-6 à 1e-2) en traçant la perte, pour repérer la zone où elle descend le plus vite, qui se situe ici autour de **1e-2**. Sauf que cette valeur était trop agressive sur un jeu aussi déséquilibré (perte qui oscille, premiers overflows AMP). On a donc gardé un maximum plus prudent de **1e-4** pour le scheduler **OneCycleLR**, qui fait monter le learning rate jusqu'à ce maximum au début (phase d'exploration) puis le redescend petit à petit (convergence). Le LR finder n'a donc pas donné la valeur finale, il a surtout servi à cadrer la recherche et à ne pas régler complètement à l'aveugle. Un weight decay de 0,01 vient compléter la régularisation.

![Recherche du learning rate](../models/7/lr_finder.png)

### Focus sur la classe bâtiment

La classe bâtiment est la plus importante pour l'objectif final, vu que c'est elle qu'on compare ensuite à la BDTOPO. En plus du median frequency balancing, deux leviers l'ont renforcée: une **sur-pondération** de sa contribution à la perte (en plus du poids médian) et un **WeightedRandomSampler** qui fait tirer plus souvent les tuiles qui contiennent du bâti. Le premier joue sur le poids d'une erreur, le second sur la fréquence à laquelle la classe est montrée au réseau; les deux ne font pas la même chose et se complètent. Au final, le recall bâtiment monte à **0,90** sur le run 7, ce qui est le chiffre le plus important pour la fiabilité de la détection.

## 3.4 Évaluation

L'évaluation a été séparée selon les modèles et les usages. `eval.py` et `eval_leger.py` traitent le U-Net, tandis que `eval_segformer.py` est dédié au SegFormer. Cette séparation permet de garder des scripts courts et spécialisés, tout en partageant une logique métrique commune. Les métriques retenues et leur rôle sont résumés ci-dessous.

| Métrique | Ce qu'elle mesure |
| --- | --- |
| IoU par classe | Recouvrement réel entre prédiction et vérité terrain, classe par classe. |
| Precision / recall | Tendance aux faux positifs (precision) et aux faux négatifs (recall). |
| F1 | Moyenne harmonique précision-rappel, robuste au déséquilibre des classes. |
| mIoU et mIoU foreground | Vue d'ensemble sur les 6 classes, puis sur les seules classes d'intérêt. |
| Accuracy globale | Part de pixels correctement classés sur l'ensemble de l'image. |
| Support | Nombre de pixels par classe, pour pondérer la lecture des autres scores. |

Les résultats sont exportés au format JSON pour faciliter les comparaisons entre runs. Au-delà des scores finaux, ils servent à comparer les runs entre eux, à repérer des dérives et à documenter les choix d'optimisation.

## 3.5 Reproductibilité et artefacts de suivi

En plus des hyperparamètres, j'ai essayé de rendre l'entraînement reproductible et facile à revérifier après coup. Le tirage aléatoire est fixé par une graine (seed 42) et le découpage entraînement/validation est déterministe, donc si on relance le même run on retombe sur les mêmes lots et le même partage des tuiles. Les checkpoints sont sauvegardés par run dans un dossier dédié, en gardant à part le meilleur epoch et le dernier.

Chaque run génère aussi plusieurs fichiers de suivi, ce qui m'a permis de comparer les expériences sans tout relancer: un historique epoch par epoch (perte, mIoU, F1, accuracy, learning rate, norme du gradient), les courbes d'entraînement, un aperçu de prédictions de validation, et un fichier de diagnostic qui note le meilleur epoch, l'écart train/val et le nombre d'overflows AMP. Les métriques finales sont exportées en JSON, que j'ai ensuite réutilisé tel quel pour faire les tableaux et figures de la section 4.

C'est grâce à ce suivi que j'ai pu rattacher les gains à des causes précises (fonction de perte, rééquilibrage, durée d'entraînement) plutôt qu'à de la chance, et garder une trace de l'évolution du pipeline d'un run à l'autre. Le passage de la weighted CE seule (run 6) à la combinaison CE + Dice avec focus bâtiment (run 7) a ainsi pu être isolé et mesuré à architecture constante.

# 4. Résultats

## 4.1 Métriques principales

Les métriques ont été consolidées à partir des fichiers JSON produits par les évaluations. Les chiffres montrent une progression nette entre les premiers runs et les versions stabilisées du pipeline.

Le tableau ci-dessous détaille les IoU par classe pour les deux runs principaux (SegFormer-B0):

| Classe | IoU run 6 | IoU run 7 | Écart | Recall run 7 | F1 run 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fond | 0,5129 | **0,6130** | +0,1001 | 0,6580 | 0,7600 |
| **Bâtiment** | 0,6806 | **0,7352** | +0,0546 | **0,9017** | **0,8474** |
| Route | 0,0196 | 0,0269 | +0,0073 | 0,8006 | 0,0523 |
| Végétation | 0,5518 | **0,5773** | +0,0255 | 0,7903 | 0,7320 |
| **Eau** | 0,6232 | **0,7754** | +0,1522 | **0,9209** | **0,8735** |
| Sport | 0,5464 | **0,6579** | +0,1115 | 0,8596 | 0,7937 |
| **mIoU (avg)** | 0,4891 | **0,5643** | +0,0752 | n/a | n/a |
| **mIoU fg** | 0,4843 | **0,5545** | +0,0702 | n/a | n/a |
| **Acc. globale** | 0,6699 | **0,7408** | +0,0709 | n/a | n/a |

| Run | Perte | Epochs | Best epoch | Lecture |
| --- | --- | ---: | ---: | --- |
| `models/6` | Weighted CE | 19 | 9 | Premier saut de qualité avec CE + Dice et stabilité accrue. |
| `models/7` | CE + Dice | 50 | 50 | Gain supplémentaire grâce au focus bâtiment et à un entraînement plus long. |

Les classes les mieux segmentées sont **l'eau** (IoU 0,775, recall 0,921) et **le bâtiment** (IoU 0,735, recall 0,902). La classe **route** reste très difficile (IoU 0,027) malgré un recall élevé (0,801): le modèle détecte bien les pixels de route mais produit beaucoup de faux positifs. Cela tient à sa faible représentation (0,33 % des pixels, poids median-frequency de 18,83) et à la nature linéaire de ses labels évoquée en section 2.3. Le gain le plus spectaculaire entre les runs 6 et 7 concerne l'eau (+0,152 d'IoU) et le sport (+0,112), deux classes rares mais mieux traitées par la perte CE+Dice et l'entraînement prolongé.

Le run 6 montre qu'un entraînement plus stable et une perte adaptée au déséquilibre améliorent déjà nettement la segmentation foreground. Le run 7 confirme le rôle décisif de la classe bâtiment, centrale pour l'objectif métier.

Le run 7 est instructif sur ce point: la sur-pondération explicite de la classe bâtiment, associée au `WeightedRandomSampler` sur les tuiles la contenant, a renforcé l'attention du modèle sur les zones bâties. Montrer plus souvent des exemples pertinents au réseau a eu un effet concret sur la qualité finale.

- Sur-pondération de la classe bâtiment dans la loss.
- Sur-échantillonnage des tuiles contenant des bâtiments.
- Combinaison `CE + Dice` conservée.
- Entraînement plus long et mieux stabilisé.
- Suivi plus fin des métriques foreground.

Au-delà des chiffres, le run 7 montre un modèle moins centré sur le fond et plus cohérent dans les zones urbaines. Le gap train/val foreground reste modéré, signe d'un compromis raisonnable entre capacité d'apprentissage et généralisation, et confirme que placer explicitement la classe bâtiment au centre de l'optimisation est la stratégie la plus efficace pour cette tâche.

## 4.2 Analyse visuelle

L'analyse visuelle complète utilement les scores agrégés. Les scripts `colab_test_unet.py` et `colab_test_segformer.py` produisent des planches comparatives où l'on retrouve l'image d'origine, la vérité terrain, la prédiction du modèle et les IoU par classe. Cette mise en regard éclaire les capacités du modèle comme ses erreurs récurrentes.

Les exemples les plus parlants montrent que les contours de bâtiments sont mieux capturés (recall 0,902, IoU 0,735) lorsque les objets sont bien contrastés et entourés d'un contexte urbain clair. Les routes restent très délicates à segmenter de manière stable (IoU 0,027): le modèle détecte bien les pixels de route (recall 0,801) mais génère des faux positifs sur des surfaces minéralisées visuellement proches, ce que renforce l'annotation linéaire des chaussées. La végétation atteint un IoU correct (0,577). L'eau et les terrains de sport, malgré leur rareté (1,44 % et 0,91 % des pixels), obtiennent les meilleurs IoU (0,775 et 0,658): leurs surfaces homogènes tranchent nettement avec le tissu urbain.

![Aperçu de validation](../models/7/validation_preview.png)

![Comparaison des IoU](assets/iou_run6_run7.png)

Ces figures montrent que l'interprétation visuelle nuance parfois la seule mIoU. Un modèle peut perdre quelques points sur une classe peu présente tout en conservant une excellente lecture des bâtiments, ce qui sert mieux l'objectif opérationnel. À l'opposé, un score global élevé peut masquer des faux négatifs localisés sur des objets d'intérêt.

Les erreurs récurrentes sont identifiables: zones bâties partiellement détectées, confusion ponctuelle entre route et fond, sous-segmentation des petites structures et effets de bord liés au découpage en tuiles. Cette lecture qualitative guide les améliorations à prévoir.

La qualité des sorties dépend aussi du contexte local. En zone dense, le modèle profite de la répétition des motifs urbains; en zone rurale, il compose avec des objets plus dispersés et moins fréquents, d'où une généralisation inégale sur le territoire couvert.

## 4.3 Diagnostic

Le script `eval.py` inclut un diagnostic de surapprentissage avec recommandations. Cette composante a été utile pour lire les écarts entre entraînement et validation sans se limiter à une logique de score brut. Le but est de savoir si une amélioration est robuste, ou si elle traduit seulement un ajustement excessif au jeu d'entraînement.

Le suivi du `best_epoch`, des courbes d'apprentissage, des overflows AMP et du gap train/val a permis d'éviter plusieurs pièges classiques. Sur le run 7, le diagnostic révèle un **écart train/val de mIoU foreground de 0,0687**, niveau sain qui indique une bonne généralisation sans surapprentissage marqué. Les **overflow steps AMP** ne représentent que **20 pas sur environ 41 100** (0,05 %), ce qui confirme la stabilité numérique de l'entraînement. On a ainsi pu écarter les runs performants sur le train mais instables en validation au profit de runs plus stables, plus pertinents pour une mise en production.

Le diagnostic a surtout montré que les gains les plus solides viennent de la combinaison d'une loss adaptée, d'un rééquilibrage explicite et d'un entraînement propre, davantage que de l'architecture seule. Le SegFormer apporte un cadre plus moderne, mais ses bénéfices restent limités si la chaîne amont est défaillante. Disposer d'une baseline simple comme le U-Net garde son intérêt comme garde-fou: c'est ce qui a permis de constater rapidement qu'un réseau from scratch plafonnait, et donc de concentrer l'effort sur le SegFormer et la fonction de perte plutôt que sur le seul choix d'architecture.

La matrice de confusion normalisée par classe réelle (figure 11) va dans le même sens au niveau pixel. La diagonale correspond aux recalls par classe: bâtiment (**0,90**), eau (**0,92**) et sport (**0,86**) sont bien retrouvés, alors que le fond n'est bien classé qu'à 0,66, parce qu'il récupère une partie des pixels des classes voisines. La route a un recall de 0,80 sur sa diagonale, donc le modèle repère bien ses pixels; mais son IoU reste faible à cause des nombreux faux positifs (précision 0,03) dont on a déjà parlé, et que cette normalisation par classe réelle ne montre pas directement.

![Matrice de confusion du run 7](assets/confusion_run7.png)

## 4.4 Place de la baseline U-Net

La comparaison chiffrée porte sur deux réglages du SegFormer-B0, mais le U-Net convolutionnel a quand même servi à quelque chose en amont. Entraîné from scratch sur le même jeu, il a vite plafonné: comme il ne partait pas de poids pré-entraînés, il finissait sur une solution dominée par le fond et n'arrivait pas à stabiliser les classes rares. Ce n'est pas vraiment un échec, c'est plutôt une info utile: ça m'a permis de dire que le plafond venait du manque de transfert et pas d'un problème dans la chaîne de données, et donc de me concentrer sur le SegFormer pré-entraîné et la fonction de perte.

Garder une baseline simple sert donc de garde-fou. Quand un run pré-entraîné progresse, on peut dire que le gain vient bien du modèle et des réglages et pas d'un artefact du pipeline, puisque la baseline utilise exactement les mêmes données et la même évaluation. La figure 9 montre cet écart classe par classe: le SegFormer prend surtout l'avantage sur les classes rares (eau, sport), là où un réseau entraîné de zéro souffre le plus du manque de données.

# 5. Détection de constructions illégales

## 5.1 Du masque de segmentation à la détection

La segmentation n'est qu'une étape intermédiaire: l'objectif opérationnel est de repérer des constructions présentes sur l'orthophoto mais absentes du référentiel des bâtiments déclarés. Le principe retenu est volontairement simple et lisible: on confronte, pixel à pixel, la classe **bâtiment** prédite par le modèle au masque **bâtiment** issu de la BDTOPO. Tout pixel prédit comme bâti mais non déclaré dans la BDTOPO devient un candidat « non déclaré ».

Formellement, le masque des candidats est l'intersection entre la prédiction bâtiment et le complément du référentiel: `non_déclaré = (prédiction == bâtiment) ET (BDTOPO != bâtiment)`. Cette opération ne dépend d'aucun seuil arbitraire: elle découle directement de la qualité de segmentation mesurée en section 4. Le recall bâtiment élevé du run 7 (**0,902**) est ici déterminant: pour ne pas manquer une construction non déclarée, le modèle doit d'abord détecter de façon fiable les pixels de bâti.

## 5.2 Démonstrateur et estimation de surface

Un démonstrateur a été développé (application Streamlit, inférence locale sur CPU avec le SegFormer-B0 du run 7, ~13 M de paramètres). Pour chaque tuile, il affiche l'orthophoto, la prédiction, la référence BDTOPO et la carte des candidats « non déclarés » surlignés en magenta. À 15 cm/pixel, chaque pixel couvre **0,0225 m²**, ce qui permet de convertir directement le nombre de pixels d'écart en surface estimée et de hiérarchiser les alertes.

![Pipeline de détection](assets/detection_pipeline.png)

L'écart mesuré sur une tuile se range en trois régimes: nul ou quasi nul (le modèle et la BDTOPO coïncident), faible (quelques dizaines de pixels, typiquement du bruit de bordure ou un léger décalage de géoréférencement), ou notable (plusieurs centaines de pixels formant une emprise cohérente, à vérifier). Cette gradation évite de traiter chaque pixel isolé comme une alerte et concentre l'attention sur les emprises significatives. Sur la tuile illustrée ci-dessus, l'écart se limite à environ **43 m²** de débordements de toiture: un cas typique de faux positif mineur lié à l'imprécision des contours, et non à une construction réelle non déclarée.

## 5.3 Validation contrôlée par simulation

Mesurer la performance de détection sur données réelles est difficile, faute de vérité terrain sur les constructions effectivement illégales. Une **validation contrôlée** a donc été mise en place: on retire artificiellement le plus grand bâtiment **déclaré** du masque BDTOPO d'une tuile, comme s'il n'avait jamais été déclaré, puis on vérifie que le pipeline le fait bien ressortir comme « non déclaré ». Le taux de récupération (part des pixels du bâtiment retiré effectivement re-signalés) quantifie alors la capacité réelle de détection.

![Validation contrôlée par simulation](assets/detection_simulation.png)

Sur l'exemple présenté, un bâtiment d'environ **1 320 m²** retiré du référentiel est **intégralement re-détecté** par le pipeline (taux de récupération de 100 %). Ça confirme que la chaîne complète (segmentation puis comparaison avec le référentiel) arrive bien à faire ressortir une construction absente de la BDTOPO, du moment qu'elle est correctement segmentée. La vraie limite, c'est la qualité de segmentation: un bâtiment mal capté (petite emprise, faible contraste) ne serait que partiellement récupéré.

## 5.4 Portée et limites de l'approche

Un écart prédiction/BDTOPO n'est pas systématiquement une construction illégale. Plusieurs causes bénignes produisent du « non déclaré » apparent: décalage de géoréférencement, débordement de toiture, ombre portée, ou simple décalage temporel entre l'orthophoto (2021) et la mise à jour du référentiel. L'outil ne tranche donc pas: il **présélectionne des candidats** à vérifier, en réduisant fortement la surface à inspecter manuellement. Croiser ensuite ces candidats avec les dates de l'orthophoto et de la BDTOPO permettrait de cibler les constructions postérieures au référentiel, plus susceptibles d'être non déclarées.

## 5.5 Recette d'inférence et fidélité au train

Pour que les métriques de validation restent valables une fois l'outil utilisé, l'inférence du démonstrateur refait exactement les mêmes étapes que l'entraînement. Chaque tuile est redimensionnée en 256x256 par interpolation bilinéaire, convertie en flottant entre [0,1], puis normalisée avec les statistiques ImageNet (moyennes 0,485 / 0,456 / 0,406 et écarts-types 0,229 / 0,224 / 0,225), c'est-à-dire celles qu'a vues l'encodeur pré-entraîné. Le modèle sort des logits à résolution réduite, qui sont ré-interpolés en 256x256 (bilinéaire) avant un `argmax` par pixel pour obtenir la carte de classes finale.

Le masque BDTOPO de référence, lui, est ré-échantillonné au plus proche voisin (`nearest`) pour garder des identifiants de classe entiers et ne pas créer de valeurs intermédiaires parasites. La carte des candidats « non déclarés » vient ensuite d'une simple opération booléenne entre le bâti prédit et le complément du bâti déclaré, et le nombre de pixels est converti en surface avec le facteur **0,0225 m²/pixel**. Tout tourne sur CPU avec un nombre de threads volontairement limité, et comme une tuile 256x256 ne prend presque pas de mémoire, on peut faire la démo de façon interactive sans GPU.

# 6. Bilan et perspectives

## 6.1 Ce que le projet montre

Résultats chiffrés: **58 974 tuiles** générées à partir de **666 dalles JP2** en résolution **15 cm/pixel**, deux architectures entraînées, évaluées, visualisées. Le meilleur modèle (SegFormer-B0, run 7) atteint une **mIoU foreground de 0,5545** et une **précision de segmentation de 74 %** sur la validation, avec un recall bâtiment de **0,902**.

Le tableau ci-dessous récapitule les indicateurs clés du projet, du jeu de données au modèle final retenu pour le démonstrateur:

| Indicateur | Valeur |
| --- | --- |
| Dalles JP2 traitées | 666 |
| Tuiles générées (256x256) | 58 974 |
| Résolution / surface par pixel | 15 cm/pixel (0,0225 m²) |
| Split entraînement / validation | 47 179 / 11 795 tuiles |
| Modèle retenu | SegFormer-B0 (run 7, CE + Dice) |
| mIoU foreground (validation) | 0,5545 |
| Recall bâtiment | 0,902 |
| IoU eau / bâtiment | 0,775 / 0,735 |
| Gap train/val (mIoU fg) | 0,0687 |

Au-delà des chiffres, le projet démontre surtout la faisabilité d'une chaîne de bout en bout, reproductible et exécutable sur CPU, capable de transformer une orthophoto brute en présélection de candidats à vérifier.

## 6.2 Difficultés rencontrées

- Alignement IGN / BDTOPO parfois imparfait, avec des décalages locaux.
- Fichiers `.jp2` et `.shp` lourds à manipuler dans un environnement Colab.
- Déséquilibre marqué: le fond représente **66 %** des pixels contre **0,33 %** pour les routes (poids median-frequency de 18,83), auquel s'ajoute l'annotation linéaire des routes déjà décrite.
- Sensibilité du résultat final à la qualité des masques et au choix des tuiles conservées.

Sur ce type de tâche, la qualité du prétraitement pèse autant que le choix du modèle.

## 6.3 Suites possibles

Plusieurs pistes peuvent prolonger le travail. La première est d'essayer des architectures plus ambitieuses comme SegFormer-B3/B5, Mask2Former ou SAM, afin de mesurer jusqu'où le gain de capacité peut améliorer la segmentation sur des scènes urbaines complexes. La deuxième consiste à ajouter du post-traitement pour lisser les contours et réduire les petits artefacts de prédiction.

- Tester des modèles plus lourds ou plus récents.
- Introduire un post-traitement type CRF ou morphologie.
- Comparer deux orthophotos à des dates différentes pour la détection de changement.
- Enrichir le dataset avec des données synthétiques.
- Renforcer encore la classe bâtiment par sur-échantillonnage et pondération ciblée.

À court terme, la priorité reste la consolidation de la classe bâtiment, qui porte l'objectif opérationnel. À moyen terme, la détection de changement sur deux dates serait la piste la plus proche d'un usage métier directement actionnable.

## 6.4 Conclusion

Au final, le projet aboutit à une chaîne complète et reproductible, qui part de l'orthophoto IGN brute pour arriver à une présélection de bâti potentiellement non déclaré, le tout exécutable en local sur CPU via un petit démonstrateur. Le modèle retenu, un SegFormer-B0 pré-entraîné affiné avec une perte CE + Dice et un rééquilibrage ciblé sur la classe bâtiment, atteint un recall bâtiment de **0,90** et une mIoU foreground de **0,55** en validation. Ces niveaux sont suffisants pour que la différence avec la BDTOPO ressorte sur des emprises cohérentes, comme l'a montré la validation contrôlée par simulation (bâtiment retiré re-détecté à 100 %).

Ce que je retiens surtout, c'est que le choix d'architecture n'est pas le point le plus important: sur une tâche aussi déséquilibrée, ce sont plutôt la qualité des masques, le fait d'avoir une fonction de perte adaptée au déséquilibre et un entraînement stable qui font la différence, plus que de passer simplement d'un CNN à un Transformer. C'est justement la baseline U-Net qui m'a permis d'arriver à ce constat.

Enfin, il faut garder en tête que l'outil reste une aide à la décision: il ne dit pas si une construction est légale ou non, il réduit surtout la surface à inspecter à la main. La suite la plus utile en pratique serait la détection de changement entre deux dates d'orthophotos, qui viserait les constructions apparues après la mise à jour du référentiel et limiterait du même coup les faux positifs.
