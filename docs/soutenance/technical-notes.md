# Notes de préparation — questions techniques

Fiche perso pour la soutenance. Objectif : pouvoir répondre clairement sur les
points d'optimisation et de pondération, sans réciter, et sans me faire piéger.
Les chiffres viennent des runs réels (`models/6`, `models/7` et leurs `config.json`).

---

## Tableau récap des runs

Pour situer rapidement de quoi on parle quand je dis « run 6 » et « run 7 ».

| Run | Modèle | Perte | Epochs | Best epoch | Idée testée |
|---|---|---|---|---|---|
| 2 à 5 | SegFormer-B0 | (exploratoire) | 50 | — | premiers essais : LR, stabilité, sanity-check pipeline |
| 6 | SegFormer-B0 | weighted CE | 19 | 9 | rééquilibrage par poids de classes seul |
| 7 | SegFormer-B0 | CE + Dice | 50 | 50 | ajout du Dice + focus bâtiment (sur-échantillonnage) |

Le U-Net from scratch a servi de baseline exploratoire en amont : il a montré
qu'un réseau non pré-entraîné plafonnait sur ce jeu déséquilibré, ce qui a
justifié de partir sur le SegFormer pré-entraîné. La comparaison chiffrée
présentée (6 vs 7) isole donc l'effet de la perte, à architecture identique.

Config du run 7 (la référence) : entrée 256×256, batch 4 × accumulation 4
(= 16 effectif), 50 epochs, `base_lr` 1e-4, weight decay 0,01, OneCycleLR, AMP,
perte `ce_dice` (poids Dice 1.0), seed 42, split 80/20.

---

## Pourquoi un batch size aussi bas (4) ?

C'est une contrainte de mémoire GPU, pas un choix de principe. On entraîne en
256×256 sur un SegFormer, et sur le GPU Colab dispo, un batch beaucoup plus gros
ne passe pas en mémoire (surtout avec les cartes d'attention du Transformer).

Pour ne pas se retrouver avec un gradient trop bruité (un batch de 4, c'est peu
d'exemples pour estimer la direction de descente), on utilise **l'accumulation de
gradient sur 4 pas** : on cumule les gradients de 4 mini-batchs avant de faire un
seul pas d'optimiseur. Résultat, le modèle « voit » 16 tuiles avant chaque mise à
jour, donc un **batch effectif de 16**, tout en ne tenant que 4 images en mémoire
à la fois. On garde le bénéfice d'un batch raisonnable sans exploser la VRAM.

Phrase courte si on me la pose : *batch 4 par contrainte mémoire, mais batch
effectif 16 grâce à l'accumulation de gradient.*

---

## Le median frequency balancing — et pourquoi celui-là

Le problème de départ : le fond représente 66 % des pixels, la route 0,33 %. Si
on ne fait rien, le modèle minimise sa perte en prédisant le fond presque partout
(66 % de bonnes réponses « gratuites »). Il faut donc redonner du poids aux
classes rares dans la fonction de perte.

Le **median frequency balancing** calcule, pour chaque classe, sa fréquence
d'apparition (part de pixels), puis attribue un poids :

```
poids(classe) = fréquence_médiane / fréquence(classe)
```

La fréquence médiane sert de référence. Une classe plus rare que la médiane
reçoit un poids > 1, une classe plus fréquente un poids < 1. Concrètement chez
nous : fond ≈ 0,117 et route ≈ 18,83. La route pèse donc ~160 fois plus que le
fond dans la loss, ce qui force le modèle à ne pas l'ignorer.

**Pourquoi ça plutôt qu'autre chose ?**

- Versus *inverse frequency* pur (1 / fréquence) : l'inverse direct donne des
  poids énormes aux classes ultra-rares et déstabilise l'entraînement. La médiane
  amortit : les poids restent dans une plage gérable.
- Versus pas de pondération : on a vu, le modèle s'effondre sur le fond.
- Versus rééchantillonnage seul : on le fait aussi (cf. WeightedRandomSampler
  plus bas), mais agir sur la loss et sur l'échantillonnage sont complémentaires,
  pas redondants.

C'est une méthode classique et bien documentée pour la segmentation déséquilibrée
(elle vient des travaux sur SegNet), simple à calculer une fois la distribution
connue, et qui se justifie facilement à l'oral.

---

## AMP (précision mixte) et accumulation de gradient

**AMP = Automatic Mixed Precision.** L'idée : faire la plupart des calculs en
float16 au lieu de float32. Deux gains : ça consomme moins de mémoire (donc on
peut garder le batch 4 confortablement) et c'est plus rapide sur GPU récent.

Le piège du float16, c'est sa plage de valeurs limitée : des gradients très
petits peuvent tomber à zéro (underflow) ou très grands déborder (overflow). PyTorch
gère ça avec un *gradient scaler* qui multiplie la loss par un facteur avant
backward, puis le retire avant le pas d'optimiseur. Quand un overflow est détecté,
le pas est sauté et le facteur d'échelle est réduit automatiquement.

On a **suivi explicitement ces overflows** : sur le run 7, seulement 20 pas sur
~41 100 ont été sautés (0,05 %). C'est ce qui me permet de dire que l'entraînement
était numériquement stable malgré le float16.

**L'accumulation de gradient** (déjà évoquée) : on additionne les gradients de
plusieurs mini-batchs avant de mettre à jour les poids. Avec AMP, il faut juste
faire attention à ne faire le `scaler.step()` qu'une fois tous les N mini-batchs.
Les deux combinés = un batch effectif décent sur un petit GPU.

---

## OneCycleLR et le LR finder (et le piège du 1e-2 vs 1e-4)

**Le LR finder** : avant un run, on lance un mini-balayage où le learning rate
augmente progressivement (de 1e-6 à 1e-2) sur quelques itérations, en traçant la
loss. On repère la zone où la loss descend le plus vite. Chez nous, le finder
pointe une zone rapide autour de **1e-2**.

**Attention au piège** (question quasi garantie) : on n'a **pas** entraîné à 1e-2.
Cette valeur s'est révélée trop agressive sur un jeu aussi déséquilibré (loss qui
oscille, premiers overflows AMP). On a retenu un max LR **plus conservateur de
1e-4** pour OneCycleLR. Le finder a donc servi à *borner* la recherche et à ne pas
choisir le LR à l'aveugle, pas à imposer la valeur finale. Si on me demande
« pourquoi pas 1e-2 alors que le finder le recommande ? » → stabilité.

**OneCycleLR** : au lieu d'un learning rate constant, on suit une courbe en
cloche : le LR monte jusqu'à son maximum sur la première partie de l'entraînement
(phase d'exploration), puis redescend doucement jusqu'à très bas (phase de
convergence fine). Ça donne en général une convergence plus rapide et plus propre
qu'un pas fixe, et ça réduit le besoin de régler le LR à la main epoch par epoch.
Le *weight decay* de 0,01 est juste une régularisation L2 classique pour limiter
le surapprentissage.

---

## ce_dice, gradient clipping, gradients non finis, overflows

Cette ligne du rapport regroupe plusieurs mécanismes de fiabilité. À détailler :

**`ce_dice` (CE + Dice) vs weighted CE seule.** La cross-entropy pondérée agit
pixel par pixel : chaque pixel mal classé est pénalisé, les classes rares plus
fort. Son défaut : sur une classe fine ou rare (route), le modèle peut apprendre
des contours « moyens » sans vraiment recouvrir l'objet → bonne précision globale
mais IoU faible. Le **Dice** mesure directement le *recouvrement* entre la zone
prédite et la vérité terrain (overlap), pas pixel à pixel. En additionnant les
deux : la CE apprend à classer, le Dice pousse à bien aligner les surfaces. C'est
pour ça que le passage à CE+Dice (run 7) a surtout fait progresser les classes
minoritaires (eau +0,15 d'IoU, sport +0,11).

**Gradient clipping.** On plafonne la norme du gradient à une valeur max. Si un
batch produit un gradient énorme (typique avec des classes très pondérées, poids
18,83 sur la route), le pas d'optimisation risque de « sauter » et déstabiliser
les poids. Le clipping borne cette excursion et garde l'entraînement lisse.

**Détection des gradients non finis.** On vérifie que les gradients ne contiennent
pas de NaN ou d'inf (ça arrive avec le float16 / des pertes mal conditionnées).
Si c'est le cas, on saute le pas plutôt que de propager des poids corrompus.

**Suivi des overflows AMP.** Voir section AMP : on compte les pas sautés par le
scaler. 20 / 41 100 sur le run 7, donc négligeable.

La logique d'ensemble : individuellement ces garde-fous sont petits, mais
ensemble ils ont rendu les runs reproductibles et évité de perdre des heures
d'entraînement sur une divergence numérique.

---

## Sur-pondération du bâtiment + WeightedRandomSampler

Le bâtiment est la classe qui porte l'objectif métier (c'est elle qu'on compare à
la BDTOPO pour détecter le non-déclaré). On a donc agi sur deux leviers, en plus
du median frequency balancing :

1. **Sur-pondération dans la loss** : on a légèrement augmenté le poids de la
   classe bâtiment au-delà de ce que donnait le median frequency, pour insister
   sur les erreurs commises sur cette classe précise.

2. **WeightedRandomSampler** : au lieu de tirer les tuiles uniformément à chaque
   epoch, on donne une probabilité de tirage plus forte aux tuiles qui contiennent
   du bâtiment. Le modèle voit donc plus souvent des exemples pertinents pour la
   tâche, au lieu de passer du temps sur des tuiles pauvres.

Différence importante entre les deux : la pondération de loss change *combien* on
pénalise une erreur ; le sampler change *à quelle fréquence* on montre la classe.
Les deux ensemble ont contribué au recall bâtiment de 0,90 sur le run 7, qui est
le chiffre clé pour la détection.

---

## Mémo des chiffres à connaître par cœur

- Résolution : 15 cm/pixel → 1 pixel = **0,0225 m²**.
- Dataset : 666 dalles JP2 → 58 974 tuiles ; filtre « < 1 % annoté » écarté.
- Distribution : fond 66 %, bâtiment 18 %, végétation 13 %, eau 1,4 %, sport
  0,9 %, route 0,33 %.
- Poids median frequency : fond 0,117 → route 18,83.
- Run 7 : mIoU fg 0,554, accuracy 0,741, **recall bâtiment 0,90**, F1 bâtiment 0,85.
- Route : IoU 0,027 mais recall 0,80 → beaucoup de faux positifs, parce que la
  BDTOPO annote la route par un trait central, pas par la surface de la chaussée.
- Généralisation : gap train/val mIoU fg = 0,069 (sain), overflows AMP 20/41 100.
- Détection : 1 320 m² retirés du référentiel re-détectés à 100 % en simulation.
