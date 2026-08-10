# ConstructionWatch 93

Détection de bâti potentiellement non déclaré par segmentation sémantique sur des orthophotos IGN de Seine-Saint-Denis.

Le projet compare le bâti prédit par un modèle de segmentation avec les emprises bâtiment de la BDTOPO. Le résultat est une présélection de zones à vérifier, pas une décision automatique sur la légalité d'une construction.

![Exemple de données et de masque](docs/assets/hero.png)

## Résultats

| Indicateur | Résultat |
| --- | ---: |
| Dalles IGN traitées | 666 |
| Tuiles générées | 58 974 |
| Résolution | 15 cm/pixel |
| Classes | 6 |
| Modèle retenu | SegFormer-B0, run 7 |
| mIoU foreground | 0,5545 |
| IoU bâtiment | 0,7352 |
| Recall bâtiment | 0,9017 |

Le modèle final utilise une perte `CE + Dice`, un rééquilibrage par *median frequency balancing* et un sur-échantillonnage des tuiles contenant du bâti. La classe route reste difficile : son IoU est de 0,0269, notamment parce que la BDTOPO représente les routes par des tronçons fins plutôt que par toute la surface de la chaussée.

## Démonstrateur

L'application Streamlit charge le SegFormer-B0 localement sur CPU. Elle permet de :

- choisir une tuile parmi les 100 exemples inclus ;
- afficher l'orthophoto, le masque BDTOPO et la prédiction ;
- comparer le bâti prédit au bâti déclaré ;
- surligner les candidats potentiellement non déclarés ;
- estimer leur surface à partir de la résolution de 15 cm/pixel ;
- simuler le retrait d'un bâtiment déclaré pour tester la chaîne de détection.

![Validation contrôlée](docs/assets/detection_simulation.png)

## Installation

Python 3.12 est recommandé pour les roues PyTorch utilisées par le projet.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
streamlit run app/app.py
```

Le premier chargement peut télécharger la configuration `nvidia/mit-b0` depuis Hugging Face. Les poids fine-tunés du run 7 sont déjà présents dans `models/7/best_model.pth`.

Pour vérifier rapidement la syntaxe sans installer les dépendances :

```bash
python -m compileall app scripts
```

## Organisation

```text
app/                  Application Streamlit et code d'inférence
dataset/              100 tuiles d'exemple et leurs masques
models/6/             Métriques de comparaison du run 6
models/7/             Checkpoint et artefacts du modèle retenu
scripts/              Génération, entraînement et évaluation
docs/report.md        Rapport technique
docs/report.pdf       Version PDF du rapport
docs/soutenance/      Présentation, FAQ et notes techniques
docs/assets/          Figures utilisées dans la documentation
```

Le dataset complet d'entraînement et les données brutes IGN/BDTOPO ne sont pas inclus dans ce dépôt. Les 100 tuiles présentes servent à exécuter la démonstration localement. Les scripts de génération et d'entraînement restent disponibles pour documenter le pipeline, mais nécessitent les sources géographiques originales et un environnement adapté.

## Documentation

- [Rapport technique](docs/report.md)
- [Méthodologie](docs/methodology.md)
- [Version PDF du rapport](docs/report.pdf)
- [Texte de soutenance](docs/soutenance/presentation.md)
- [FAQ de soutenance](docs/soutenance/faq.md)
- [Notes techniques](docs/soutenance/technical-notes.md)

## Sources de données et limites

Les données de travail proviennent de l'IGN : [BD ORTHO](https://geoservices.ign.fr/bdortho) pour les orthophotos et [BD TOPO](https://geoservices.ign.fr/bdtopo) pour les données vectorielles. Les conditions de réutilisation et les obligations d'attribution de ces données s'appliquent aux fichiers dérivés.

Le modèle n'a pas été évalué hors de la Seine-Saint-Denis. Un écart entre une prédiction et la BDTOPO peut venir d'un décalage temporel, d'une erreur d'alignement, d'une ombre ou d'un faux positif. Toute alerte doit être vérifiée par un humain.

## Licence

Le code original de ce dépôt est distribué sous licence MIT. Les données IGN/BDTOPO et les poids pré-entraînés de `nvidia/mit-b0` restent soumis à leurs propres conditions d'utilisation.
