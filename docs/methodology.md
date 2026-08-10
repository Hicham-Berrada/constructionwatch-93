# Méthodologie

## Problème

Le modèle traite une tâche de segmentation sémantique multi-classe. Chaque pixel d'une orthophoto est associé à l'une des classes suivantes : fond, bâtiment, route, végétation, eau ou sport.

L'objectif métier est plus ciblé que la segmentation complète : repérer des zones bâties visibles dans l'orthophoto mais absentes du référentiel BDTOPO. Le système produit des candidats à contrôler, pas un verdict juridique.

## Données

Les orthophotos BD ORTHO IGN 2021 sont en RGB, géoréférencées en Lambert 93 et échantillonnées à 15 cm/pixel. Les masques sont obtenus par rasterisation de cinq couches BDTOPO : bâtiments, tronçons de route, végétation, surfaces hydrographiques et terrains de sport. Le fond correspond aux pixels qui n'appartiennent à aucune de ces classes.

Le pipeline complet part de dalles de 5000 x 5000 pixels, découpe des tuiles de 500 x 500, les redimensionne en 256 x 256 et écarte les tuiles contenant moins de 1 % de pixels annotés. Le dataset final d'entraînement comptait 58 974 tuiles. Le dépôt public ne contient qu'un échantillon de 100 tuiles pour la démonstration.

## Modélisation

Un U-Net entraîné from scratch a servi de baseline. Le modèle retenu est un SegFormer-B0 initialisé avec `nvidia/mit-b0`, puis adapté aux six classes du projet.

Le run 7 utilise :

- une entrée 256 x 256 ;
- un batch de 4 avec accumulation sur 4 mini-batchs ;
- 50 epochs et un split 80/20, avec seed 42 ;
- `OneCycleLR`, un learning rate maximal de `1e-4` et un weight decay de `0.01` ;
- la perte pondérée `CE + Dice` ;
- un sur-échantillonnage des tuiles contenant des bâtiments.

Le *median frequency balancing* compense le déséquilibre des classes. Les poids vont de 0,1166 pour le fond à 18,8280 pour la route. La classe bâtiment reçoit en plus un traitement ciblé car elle porte l'objectif métier.

## Évaluation

La métrique principale est la mIoU foreground, qui exclut le fond dominant. Les métriques par classe, la précision, le recall, le F1 et l'accuracy globale complètent l'analyse.

Le run 7 atteint une mIoU foreground de 0,5545, une accuracy globale de 0,7408 et un recall bâtiment de 0,9017. L'IoU route reste faible à 0,0269 : le recall de 0,8006 s'accompagne d'une précision de 0,0270, ce qui traduit un grand nombre de faux positifs liés en partie à la géométrie des annotations BDTOPO.

## Inférence et détection

La recette d'inférence reprend le prétraitement de l'entraînement : redimensionnement bilinéaire, conversion en `[0, 1]`, normalisation ImageNet, interpolation des logits puis `argmax` par pixel.

Le masque des candidats est calculé ainsi :

```text
candidats = (prédiction == bâtiment) ET (BDTOPO != bâtiment)
```

À 15 cm/pixel, un pixel couvre `0,15 x 0,15 = 0,0225 m²`. La démo convertit le nombre de pixels candidats en surface estimée et affiche le résultat sur l'orthophoto.

Une simulation retire artificiellement le plus grand bâtiment déclaré d'une tuile. Elle vérifie ensuite quelle proportion de cette emprise est retrouvée par la chaîne. Cette expérience valide le mécanisme de comparaison, mais ne remplace pas une vérité terrain sur les constructions réellement illégales.

## Reproductibilité

Les scripts de génération, d'entraînement et d'évaluation sont regroupés dans `scripts/`. Les artefacts JSON du run 7 documentent les hyperparamètres, le split, les métriques et les diagnostics. Le checkpoint `models/7/best_model.pth` permet de lancer la démo sans réentraîner le modèle.
