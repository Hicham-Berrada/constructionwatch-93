# Texte de soutenance — 20 minutes

> Détection de constructions illégales par segmentation sémantique sur orthophotos IGN
> (Seine-Saint-Denis, 93)
>
> Ce texte est calé sur l'application Streamlit (`app/app.py`) : les sections suivent l'ordre
> de navigation (Contexte → Données → Métriques → Démo → Bilan) pour pouvoir présenter
> en montrant l'app à l'écran. Les chiffres sont ceux des runs réels (`models/6`, `models/7`).
> Les points techniques pointus (mécanique de pondération, scheduler, AMP) sont volontairement
> survolés ici et listés en fin de document pour les 10 minutes de questions.

---

## Slide 1 — Titre [30 s]

Bonjour à tous. Je vous présente mon projet de fin de formation : la détection de constructions illégales par segmentation sémantique sur orthophotos IGN, sur le département de la Seine-Saint-Denis. L'idée tient en une phrase — repérer des bâtiments non déclarés — mais elle oblige à croiser des images aériennes très détaillées avec un référentiel administratif officiel. Je terminerai par une démonstration en direct de la chaîne de détection.

---

## Slide 2 — Problématique & objectif [1 min 30]

Le point de départ est opérationnel : comment repérer automatiquement des constructions potentiellement illégales à partir d'images aériennes ?

La réponse technique retenue est la segmentation sémantique. Plutôt que de classer une image entière, on classe **chaque pixel** parmi six classes : fond, bâtiment, route, végétation, eau et terrain de sport. Cela donne une lecture fine du territoire et, surtout, une comparaison directe avec les données administratives.

L'objectif n'est donc pas seulement de produire une carte de classes, mais de mettre en place une **chaîne complète** : de l'orthophoto brute jusqu'à l'identification de bâti présent sur l'image mais absent du référentiel. C'est ce que montre la première page de l'application : la chaîne va de l'orthophoto IGN 2021 à 15 cm par pixel, découpée en tuiles 256×256, jusqu'au masque prédit par le modèle, puis à la différence avec la BDTOPO sur la classe bâtiment.

---

## Slide 3 — Pourquoi la segmentation sémantique [1 min]

Le choix de la segmentation au pixel n'est pas neutre. Une classification d'image entière dirait seulement « il y a du bâti ici » ; la segmentation dit **où**, au pixel près. Cela rend la comparaison avec la BDTOPO beaucoup plus précise, et permet de gérer des objets allongés ou discontinus comme les routes et les contours de bâtiments.

Surtout, ça produit des sorties directement visualisables et exploitables : un masque prédit qu'on peut superposer, comparer et mesurer en mètres carrés. C'est ce qui rend la démo finale possible.

---

## Slide 4 — Données : sources et choix du 93 [1 min 30]

Le projet couvre la Seine-Saint-Denis avec des orthophotos IGN de 2021, à **15 cm par pixel**, en 3 bandes RGB, au format JPEG2000, géoréférencées en Lambert 93. C'est un territoire dense, urbain et hétérogène — un bon terrain d'essai pour la détection de bâti.

En complément, les vecteurs **BDTOPO** fournissent les annotations. Cinq couches thématiques sont extraites des shapefiles pour reconstruire les masques : bâtiment, route, végétation, eau et terrain de sport — la sixième classe étant le fond, tout ce qui n'est pas annoté.

L'intérêt de ce couple de sources, c'est de combiner une information **continue** — l'image aérienne — avec une information **structurée** — les shapefiles administratifs. C'est exactement ce qui permet de passer d'une logique d'observation à une logique d'annotation automatique, puis de détection d'écarts.

---

## Slide 5 — Constitution du dataset & distribution [2 min]

La génération du dataset est entièrement automatisée. On part de dalles de 5 000 par 5 000 pixels, qu'on découpe en tuiles de 500 par 500, puis qu'on redimensionne en 256 par 256 — la taille d'entrée standard du modèle. En parallèle, on rasterise les shapefiles pour produire les masques multi-classes.

Un filtre important est appliqué : on supprime les tuiles avec moins de 1 % de pixels annotés. Sans ce filtre, l'immense majorité des exemples serait dominée par le fond et ralentirait l'apprentissage sans rien apporter.

Au total, les **666 dalles** ont produit **58 974 tuiles**. Pour la démo qui tournera tout à l'heure, j'en utilise un sous-ensemble local de 100 tuiles.

Le point critique, c'est la distribution des classes. Le fond représente **66 %** des pixels, le bâtiment **18 %**, la végétation **13 %**. Les trois autres sont sous la barre des 2 % : l'eau à 1,4 %, le sport à 0,9 %, et la route à seulement **0,33 %**. La route est donc 200 fois moins représentée que le fond. Sans rééquilibrage, un modèle naïf prédirait le fond partout et obtiendrait mécaniquement 66 % d'accuracy. Tout l'enjeu de l'entraînement est là.

---

## Slide 6 — Contrôle qualité & alignement [1 min]

Avant d'entraîner, j'ai vérifié visuellement l'alignement entre orthophotos et shapefiles. Trois cas se présentent : des zones parfaitement alignées où les contours coïncident ; des zones avec un léger décalage géométrique, acceptable pour une segmentation large mais gênant pour les objets fins ; et des dalles pauvres en annotations, que le filtrage élimine.

Ces vérifications sont essentielles : la qualité du modèle en aval dépend directement de celle des masques. Si les données sont mal alignées, aucune architecture ne compensera. C'est aussi à ce stade qu'on anticipe le cas particulier de la route — annotée seulement par un trait fin au centre de la chaussée, et non par la surface entière de la voie.

---

## Slide 7 — Modélisation : baseline + Transformer [1 min 30]

Deux architectures ont été explorées, avec des rôles complémentaires. D'abord un **U-Net** entraîné from scratch, comme baseline convolutionnelle simple à interpréter. Il a surtout servi de garde-fou : il a montré rapidement qu'un réseau entraîné de zéro plafonnait sur un jeu aussi déséquilibré, ce qui a justifié de passer à un **SegFormer-B0**, un Transformer pré-entraîné via HuggingFace.

Du coup, la comparaison chiffrée que je présente ensuite ne porte pas tant sur U-Net contre SegFormer que sur deux réglages du SegFormer — runs 6 et 7 — qui isolent l'effet de la fonction de perte à architecture identique. C'est ce SegFormer-B0 qui est embarqué dans la démo, parce qu'il est minuscule — environ 13 millions de paramètres, 43 Mo de poids — et tourne donc en local sur CPU.

---

## Slide 8 — Entraînement [2 min]

L'entraînement est conçu pour être reproductible : split 80/20, soit 47 179 tuiles d'entraînement et 11 795 de validation, entrée en 256×256, augmentations géométriques classiques — flips et rotations.

Le point central, c'est la gestion du déséquilibre. J'utilise le **median frequency balancing** : les classes rares reçoivent un poids plus fort. Concrètement, la route reçoit un poids de **18,83**, contre **0,117** pour le fond. J'ajoute un focus explicite sur la classe bâtiment, via la pondération et un sur-échantillonnage des tuiles qui en contiennent, parce que c'est elle qui porte l'objectif métier.

Côté optimisation : batch 4 avec accumulation sur 4 pas, soit un batch effectif de 16, scheduler OneCycleLR, et précision mixte stabilisée par gradient clipping. Le changement le plus utile a été le passage d'une cross-entropy pondérée seule à une perte **CE + Dice** : la composante Dice favorise le recouvrement global et aide sur les classes peu fréquentes.

Le run de référence — le run 7 — a tourné 50 epochs, environ 3,9 heures, pour 41 100 pas d'optimisation. Les détails fins de l'optimisation, je peux les approfondir en questions.

---

## Slide 9 — Métriques : run 6 vs run 7 [2 min]

*(Page Métriques de l'application.)*

Voici les deux runs SegFormer-B0. Le run 6, en cross-entropy pondérée seule, s'arrête à sa meilleure epoch dès la 9ᵉ. Le run 7, avec CE + Dice et focus bâtiment, va jusqu'à 50 epochs.

La progression est nette sur toutes les classes :
- **mIoU foreground : 0,484 → 0,554** ;
- **Accuracy globale : 0,670 → 0,741**.

Et sur les classes clés :
- **Bâtiment : IoU 0,68 → 0,735**, avec un **recall de 0,90** et un F1 de 0,85 — c'est le cœur de l'objectif métier, et c'est le chiffre le plus important ;
- **Eau : IoU 0,62 → 0,775**, la classe la mieux segmentée, grâce à son apparence très distinctive ;
- **Sport : 0,55 → 0,658**, le deuxième plus gros gain.

Les gains les plus spectaculaires sont sur les classes rares — eau (+0,15) et sport (+0,11) — ce qui valide directement l'effet du Dice.

---

## Slide 10 — Lecture des résultats : le cas de la route [1 min 30]

Un résultat mérite explication : la **route reste à 0,027 d'IoU**, et ce malgré un recall de 0,80. Cette contradiction apparente est instructive. Le modèle détecte bien les pixels de route — recall élevé — mais il produit énormément de faux positifs : précision de seulement 0,027.

La raison est dans les données. Dans la BDTOPO, la route n'est annotée que par un **trait fin au centre de la chaussée**, le tronçon. Le modèle, lui, doit prédire la surface entière de la voie. Il généralise donc à partir d'une annotation quasi linéaire, et déborde naturellement sur les parkings, les cours, toutes les surfaces minéralisées visuellement proches.

C'est un bon exemple du fait qu'une métrique basse ne traduit pas toujours un mauvais modèle, mais parfois une vérité terrain inadaptée à la tâche.

---

## Slide 11 — Diagnostic de généralisation [1 min]

Le diagnostic donne des signaux sains. L'écart entre entraînement et validation sur la mIoU foreground n'est que de **0,069** : pas de surapprentissage marqué. Sur le plan numérique, les overflows de précision mixte ne représentent que 20 pas sur 41 100, soit 0,05 % — l'entraînement est stable.

L'enseignement principal : les gains les plus solides viennent de la **combinaison** d'une perte adaptée au déséquilibre, d'un rééquilibrage explicite et d'un pipeline propre — pas seulement du choix de l'architecture. Le SegFormer apporte un cadre moderne, mais il ne fait pas de miracles si la chaîne amont est bancale.

---

## Slide 12 — Démonstration en direct [2 min 30]

*(Page Démo détection de l'application — c'est le cœur de la présentation.)*

Je passe maintenant à la démonstration. Tout tourne **en local, sur CPU**, en inférence live.

Je choisis une tuile, je lance l'inférence avec le modèle du run 7. L'application affiche quatre vues : l'orthophoto d'origine, la prédiction du modèle, le masque BDTOPO de référence, et — la vue clé — le **bâti non déclaré surligné en magenta**.

Le principe : on isole les pixels que le modèle classe « bâtiment » mais qui sont **absents** du référentiel BDTOPO. Ce sont les candidats « non déclarés ». L'app les quantifie en pixels, puis convertit en surface réelle : à 15 cm par pixel, un pixel vaut 0,0225 m². On obtient une estimation en mètres carrés et en ares.

L'application gère trois niveaux : aucun écart, écart mineur — probablement du bruit de bordure — et écart notable à vérifier sur le terrain.

Je veux être honnête sur ce point : un écart entre prédiction et BDTOPO **n'est pas toujours** une construction illégale. Ça peut être un faux positif du modèle, une ombre, un bâtiment déclaré mais pas encore référencé, ou un décalage de géoréférencement. La démo identifie des **candidats à vérifier**, pas un verdict.

*(Variante recommandée si le mode simulation est implémenté : « Pour illustrer un cas net, je retire volontairement un bâtiment du masque de référence — comme s'il n'avait pas été déclaré — et on voit que le pipeline le fait ressortir immédiatement en magenta. »)*

---

## Slide 13 — Bilan & limites [1 min]

*(Page Bilan de l'application.)*

Ce que montre la démo : un SegFormer-B0 léger tourne en local sur CPU et produit une segmentation exploitable à 15 cm par pixel, dont la différence avec la BDTOPO isole des zones potentiellement non déclarées.

Les limites, je les assume :
- la classe route reste peu fiable, pour les raisons d'annotation déjà expliquées ;
- le périmètre de démo est réduit — à étendre pour une analyse départementale ;
- un écart prédiction/BDTOPO demande une vérification humaine ou un cadastre récent.

La leçon principale : un bon pré-traitement des données fait souvent plus de différence qu'un changement d'architecture.

---

## Slide 14 — Perspectives [1 min]

À court terme, la priorité est de consolider la classe bâtiment, puisque c'est elle qui porte l'usage. On peut aussi ajouter du post-traitement — morphologie ou CRF — pour lisser les contours.

À moyen terme, deux pistes. Tester des architectures plus lourdes — SegFormer-B5, Mask2Former. Et surtout la **détection de changement** : comparer deux orthophotos à des dates différentes pour repérer automatiquement les constructions apparues entre-temps. C'est la piste la plus directement actionnable pour le métier, et elle réglerait en partie le problème des faux positifs en se concentrant sur les nouveautés.

---

## Slide 15 — Conclusion [30 s]

Pour conclure : la chaîne complète est en place, de la donnée brute jusqu'à la visualisation interactive de la détection. Les performances sur les bâtiments sont encourageantes — 90 % de recall — et plusieurs pistes concrètes sont déjà identifiées. Je suis disponible pour vos questions.

---

## Timing récapitulatif

| Slide | Durée | Cumul |
|---|---|---|
| 1. Titre | 0:30 | 0:30 |
| 2. Problématique & objectif | 1:30 | 2:00 |
| 3. Pourquoi la segmentation | 1:00 | 3:00 |
| 4. Données : sources & choix 93 | 1:30 | 4:30 |
| 5. Dataset & distribution | 2:00 | 6:30 |
| 6. Contrôle qualité | 1:00 | 7:30 |
| 7. Modélisation | 1:30 | 9:00 |
| 8. Entraînement | 2:00 | 11:00 |
| 9. Métriques run 6 vs 7 | 2:00 | 13:00 |
| 10. Cas de la route | 1:30 | 14:30 |
| 11. Diagnostic | 1:00 | 15:30 |
| 12. Démonstration live | 2:30 | 18:00 |
| 13. Bilan & limites | 1:00 | 19:00 |
| 14. Perspectives | 1:00 | 20:00 |
| 15. Conclusion | 0:30 | 20:30 |

**Prévoir ~19-20 minutes effectives à rythme normal.** Garder une marge pour la démo,
qui est la partie la plus sensible (inférence CPU live : lancer l'inférence pendant qu'on parle).

---

## Sécurité de la démo (avant de présenter)

- Lancer `streamlit run app/app.py` **une fois à froid** avant la soutenance :
  le premier chargement télécharge la config `nvidia/mit-b0` et charge le modèle en cache.
- Pré-charger le modèle (page Démo → « Lancer l'inférence ») pour que `@st.cache_resource`
  soit chaud : la 2ᵉ inférence est instantanée.
- Repérer à l'avance **2-3 tuiles** : une avec un écart net (slide impact), une « propre »
  (modèle = BDTOPO), une avec un écart mineur (pour illustrer le garde-fou « bruit de bordure »).
- RAM : l'inférence sur une tuile 256×256 tient largement dans le budget disponible ;
  ne jamais charger les 100 tuiles d'un coup (l'app charge à la demande, c'est déjà le cas).

---

## Sujets potentiels pour les 10 minutes de questions

Points volontairement survolés à l'oral, à approfondir si le jury le demande :

- **Median frequency balancing** : calcul des poids (0,117 pour le fond → 18,83 pour la route).
- **Composition de la perte CE + Dice** et son effet mesuré sur les classes rares (eau +0,15, sport +0,11).
- **U-Net vs SegFormer-B0** : pourquoi le SegFormer (encodeur pré-entraîné décisif sur données déséquilibrées, taille réduite, exécutable sur CPU) ; le U-Net est resté une baseline exploratoire.
- **OneCycleLR, LR finder** : le finder pointe ~1×10⁻², mais le max LR retenu est 1×10⁻⁴ (plus conservateur, plus stable) ; stratégie d'accumulation de gradient (batch effectif 16).
- **Précision mixte / AMP** : stabilité numérique, suivi des overflows (20 pas sur 41 100).
- **Sur-échantillonnage ciblé** des tuiles contenant des bâtiments (WeightedRandomSampler).
- **Le cas de la route** : faux positifs liés à l'annotation linéaire (tronçon central) vs surface réelle.
- **Faux positifs de la détection « non déclaré »** : pourquoi un écart pred/BDTOPO n'est pas un verdict,
  et comment la détection de changement multi-dates réduirait ce bruit.
- **Recette d'inférence** : normalisation ImageNet, resize bilinéaire, interpolation des logits, argmax —
  fidélité par rapport à l'entraînement.
- **Calcul de surface** : 1 px = 0,0225 m² à 15 cm/px ; limites de l'estimation en m².
