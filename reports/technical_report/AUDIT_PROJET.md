# Audit du projet et cohérence documentaire

**Projet** : mini-projet de Vision artificielle — reconnaissance de gestes de la
main en temps réel  
**Établissement** : ENIAD Berkane, Université Mohammed Premier  
**Rapport associé** : `reports/technical_report/main.pdf` (sources LaTeX dans
`reports/technical_report/`)  
**Audit initial des artefacts** : 21 décembre 2026  
**Document rédigé et contrôles complémentaires** : 23 décembre 2026

## 1. Objet et périmètre

Ce document consigne l'état réellement vérifié du projet et les divergences
relevées entre certains documents historiques et cet état. Il sert de référence
documentaire au rapport technique, qui s'appuie exclusivement sur le code, le
dataset, les matrices de caractéristiques, les modèles, les métriques, les
captures et les tests réellement présents.

L'audit porte sur :

- les modules Python et la configuration (`config.py`, `preprocessing.py`,
  `ui.py`, `features.py`, `collect_data.py`, `train.py`, `evaluate.py`,
  `app.py`) ;
- le dataset `dataset/` et le dossier `results/features/` ;
- les modèles `models/` et leurs métadonnées JSON ;
- les résultats `results/metrics/`, `results/confusion_matrices/` et
  `results/figures/` ;
- les captures `screenshots/` et la suite `tests/` ;
- les documents `README.md`, `dataset/README.md`,
  `dataset/duplicates_report.csv`, `results/metrics/evaluation_summary.md`,
  `models/README.md`, les anciens rapports et le rapport LaTeX.

Les contrôles ont été effectués par lecture directe des fichiers, calculs
SHA-256 sur les images, inspection des JSON et du PDF compilé, et exécution des
commandes de vérification. Les matrices, modèles et métriques n'ont pas été
régénérés : ils ont été confrontés à leurs métadonnées et aux documents du
rapport.

Commandes de contrôle exécutées :

- `python collect_data.py --check` : **750 images / 750**, toutes valides,
  verdict `CONFORME (0 erreur(s), 0 avertissement(s))` ;
- `python -m pytest -q` : **130 passed** (durée observée : 48,35 s lors de la
  ré-exécution de contrôle du 23 décembre 2026 ; 27,67 s lors de la vérification
  du 21 décembre 2026, la durée variant selon la charge de la machine) ;
- contrôle SHA-256 des 750 PNG du dataset et comparaison avec
  `dataset/duplicates_report.csv` ;
- inspection des tailles et empreintes des modèles, des dimensions des matrices,
  des livrables d'évaluation et des pages du PDF compilé.

Aucun fichier existant de code, de configuration, de dataset, de modèle, de
résultat, de capture ou de document historique n'a été modifié ou supprimé pour
produire le rapport. Toutes les créations et modifications de la finalisation
sont confinées à `reports/technical_report/` : ajout des documents `README.md`
et `AUDIT_PROJET.md`, ajustements de mise en forme des sources LaTeX et
recompilation de `main.pdf`.

## 2. État vérifié

### 2.1 Code et architecture

Le projet contient huit modules Python exécutables (`config.py`,
`preprocessing.py`, `ui.py`, `features.py`, `collect_data.py`, `train.py`,
`evaluate.py`, `app.py`), la suite `tests/` (7 fichiers `test_*.py` et
`conftest.py`, 130 tests) et les dépendances épinglées dans `requirements.txt`.
La configuration centrale fixe notamment la ROI `(170, 90, 300, 300)`, le seuil
`30`, le noyau morphologique `3 × 3`, la taille de silhouette `64 × 64`, les
bornes de remplissage `0,03`–`0,90` et les hyperparamètres des modèles M1 à M4.
Aucun réseau de neurones, modèle pré-entraîné ou détecteur externe n'est
utilisé.

### 2.2 Dataset

| Contrôle | Résultat observé |
| --- | --- |
| Nombre d'images | 750 fichiers PNG, 3 participants × 5 gestes × 50 images |
| Répartition par participant | 250 images pour chacun des trois participants |
| Sessions | 2 sessions (`s01`, `s02`) par participant ; 416 images en `s01`, 334 en `s02` ; effectifs par participant et par geste compris entre 18 et 32 selon la session |
| Format | 750 images `64 × 64`, type `uint8`, valeurs uniquement `0` et `255` |
| Intégrité | 750 empreintes SHA-256 distinctes, aucun doublon exact, aucune superposition de contenu entre participants |
| Validation automatique | `CONFORME (0 erreur(s), 0 avertissement(s))` |

Les identifiants `participant_01` à `participant_03` sont anonymes ; aucune
identité réelle n'est stockée dans les sources ou les résultats.

### 2.3 Caractéristiques et modèles

- `results/features/` contient les cinq tableaux alignés : `X_pixels` de forme
  `(750, 4096)`, `X_hog` de forme `(750, 1764)`, `y`, `participants` et
  `image_paths` de longueur 750, en `float64` pour les deux matrices de
  caractéristiques.
- `results/features/feature_metadata.json` porte l'empreinte SHA-256 du dataset
  `5997f79f0978d62eb8871631dcd8e636d7ddffbb37894851aa7c063d9599dbd7` et
  l'horodatage de création `2026-12-21T20:26:54+00:00`.
- Quatre modèles M1 à M4 sont présents dans `models/` avec leurs fichiers JSON,
  ainsi que la copie `final_model.joblib` / `final_model.json`. Les tailles des
  fichiers `.joblib` sont : M1 `267 322` octets, M2 `235 532` octets,
  M3 `593 035` octets, M4 et `final_model` `498 903` octets. Les contenus de
  `M4_hog_svm.joblib` et `final_model.joblib` sont identiques octet pour octet
  (empreinte SHA-256 `5d3e9b4920e78939646d536c59f13f9ffa18e93892b057786c4af7b92b6579f3`).
- Les métadonnées confirment l'entraînement sur `participant_01` et
  `participant_02` uniquement, le test réservé sur `participant_03`, ainsi que
  l'absence d'utilisation du test pour l'entraînement ou le réglage.

### 2.4 Évaluation

Les métriques présentes dans `results/metrics/evaluation_metrics.json`,
`results/metrics/model_comparison.csv` et
`results/metrics/evaluation_summary.md` sont cohérentes entre elles :

| Modèle | Accuracy | F1 macro | Temps moyen (ms/image) | Erreurs / 250 |
| --- | ---: | ---: | ---: | ---: |
| M1 — pixels + k-NN | 0,6920 | 0,6793 | 4,4199 | 77 |
| M2 — pixels + SVM RBF | 0,8480 | 0,8480 | 2,0155 | 38 |
| M3 — HOG + k-NN | 0,7920 | 0,7720 | 5,7176 | 52 |
| M4 — HOG + SVM RBF (final) | 0,8560 | 0,8534 | 3,3054 | 36 |

L'évaluation porte sur 250 images de test et porte l'horodatage
`2026-12-21T20:37:26+00:00`. Les 30 livrables produits par `evaluate.py` se
répartissent en 16 fichiers dans `results/metrics/` (métriques JSON et CSV,
rapports de classification, listes d'erreurs, synthèse), 8 fichiers dans
`results/confusion_matrices/` (un CSV et une figure PNG par modèle) et
6 figures dans `results/figures/`. `features.py` a par ailleurs produit
5 visualisations HOG dans `results/figures/`, qui contient donc 11 fichiers PNG
au total. Les valeurs détaillées, les matrices de confusion, les exemples
d'erreurs et l'analyse de significativité figurent au chapitre 7 du rapport.

### 2.5 Captures et tests

- `screenshots/` contient 6 captures réelles du tableau de bord
  (`app_20261221_204031_159.png` à `app_20261221_204049_545.png`), 5 captures
  réelles du panneau d'étapes (`pipeline_20261221_*.png`) et 5 copies des
  visualisations HOG (`hog_*.png`). Les captures employées dans le rapport sont
  des copies conformes de ces fichiers réels.
- La suite de tests compte 130 tests dans 7 fichiers thématiques et
  `conftest.py` ; tous réussissent. Les tests couvrent le prétraitement, les
  caractéristiques, l'entraînement, l'évaluation, l'application temps réel, la
  collecte et l'interface. Ils ne remplacent pas une campagne de tests physiques
  avec utilisateurs, qui n'a pas été journalisée dans les artefacts.

### 2.6 Rapport compilé

Le rapport LaTeX est constitué de `main.tex`, 10 chapitres, 4 annexes, des
tableaux, des figures et `references.bib`. La version du rapport est datée du
23 décembre 2026 ; les artefacts expérimentaux qu'elle rapporte datent du
21 décembre 2026. La compilation `pdflatex → bibtex → pdflatex → pdflatex`
aboutit à `main.pdf` (99 pages, sans renvoi non résolu ni citation manquante).
Les corrections de mise en forme apportées lors de la finalisation ont supprimé
le débordement du tableau des paramètres de configuration, les avertissements
de chaînes PDF et le chargement de `natbib` après `babel/french` ; il ne reste
que des avertissements `Underfull \hbox` mineurs, sans incidence sur le contenu
ni sur la lisibilité.

## 3. Divergences documentaires constatées

Les fichiers ci-dessous n'ont pas été modifiés : ils sont conservés comme
documents historiques, et le rapport signale explicitement qu'ils ne constituent
pas la source de vérité.

| Document | Constat dans le fichier | État vérifié | Traitement retenu |
| --- | --- | --- | --- |
| `README.md` (racine) | Lignes 14–20 : le dataset, les modèles, les métriques, les captures et les tests physiques « restent à produire » ; le document renvoie aux anciens rapports. Ligne 334 : plafond de remplissage `85 %`. Ligne 190 : « Windows 11 ». Lignes 490–494, 634–669, 752–757 : résultats, captures et tests physiques à compléter. Lignes 805–817 : liens et membres à compléter. | 750 images, 4 modèles + modèle final, 30 livrables d'évaluation, 6 captures de l'application, 5 captures du pipeline, 130 tests réussis ; `config.py` fixe `MAX_SILHOUETTE_FILL = 0.90` ; l'environnement des artefacts est Windows 10 Professionnel 10.0.19045 (Python 3.11.8). | Le README racine est antérieur à la collecte et à l'évaluation. Le rapport s'appuie sur l'état vérifié ; le README n'est pas utilisé comme inventaire. |
| `dataset/README.md` | Lignes 3–5 : « Ce dossier est vide par défaut : aucune image n'est fournie dans le dépôt ». | 750 images PNG sont présentes dans `dataset/participant_01` à `participant_03`, conformes au contrôle automatique. La structure, les noms de fichiers et la séparation des participants décrits dans ce README restent exacts. | Document de dépôt décrivant l'état initial ; non modifié. |
| `dataset/duplicates_report.csv` | 250 lignes et 750 mentions de chemins, présentées comme des groupes de 3 images identiques. Dans les faits, 41 de ces mentions (réparties sur 33 lignes : 25 lignes avec 2 fichiers existants, 8 avec 1 seul) ne correspondent à aucun fichier actuel ; sur les 250 lignes, l'empreinte indiquée correspond toujours au premier fichier, et les 242 lignes comportant au moins deux fichiers existants ont des empreintes toutes distinctes. | Les 750 images actuelles possèdent 750 empreintes SHA-256 distinctes ; aucune image n'est dupliquée, ni dans une classe, ni entre participants. | Rapport de doublons obsolète, produit sur un état antérieur ou erroné du dossier ; non utilisé. |
| `results/metrics/evaluation_summary.md` | Lignes 74–76 : la section « Interprétation qualitative (à compléter à partir des figures réelles) » contient seulement des consignes de rédaction, alors que le reste du fichier contient les métriques réelles et l'analyse automatique des écarts. | Les métriques du fichier sont exactes et cohérentes avec `evaluation_metrics.json` ; l'interprétation qualitative réelle est rédigée au chapitre 7 du rapport. | Fichier généré par `evaluate.py` conservé tel quel ; non utilisé comme rédaction finale. |
| `reports/rapport_technique.md` et `reports/rapport_technique.docx` | Version du 20 décembre 2026 ; 136 occurrences de « à compléter » dans le Markdown et 137 dans le DOCX. La note de lecture indique que les mentions « à compléter » ne pourront être renseignées qu'après la collecte réelle du dataset, les expérimentations et la finalisation du projet, et que seuls les tests unitaires étaient alors établis. De nombreux tableaux et sections (dataset, métriques, captures, tests physiques) restent à compléter. | Dataset complet, modèles entraînés, évaluation réalisée, captures réelles et rapport LaTeX complet disponibles. | Anciens rapports conservés comme historique ; remplacés par `reports/technical_report/main.pdf`. |
| `tools/generer_rapport.py` | Script générant l'ancien DOCX avec des valeurs `à compléter` et des surlignages destinés à une complétion ultérieure. | Le rapport final est produit par `reports/technical_report/tools/generate_figures.py` et LaTeX. | Outil historique non utilisé pour le rapport final. |
| `models/README.md` | Indique que le dossier est vide par défaut et que les modèles ne sont pas versionnés. | 4 modèles, leurs JSON et la copie finale sont effectivement présents localement ; `.gitignore` exclut bien `dataset/**/*.png` et `models/*.joblib`. | Document de dépôt cohérent avec la politique de fichiers non versionnés ; il ne décrit pas l'inventaire local vérifié, qui figure dans l'annexe A du rapport. |

## 4. Informations absentes et décisions de rédaction

Aucune des informations suivantes ne figure dans les sources du projet ; elles
n'ont donc pas été inventées :

- **Identité des membres du groupe** : absente de tous les fichiers. Le nom
  présent dans la configuration Git locale (`user.name`) ne permet pas
  d'attribuer des membres au groupe ; il n'a pas été utilisé.
- **Encadrant(e)** : nom absent des sources.
- **Année universitaire** : non écrite explicitement ; les artefacts portent la
  date du 21 décembre 2026. La page de couverture propose `2026–2027` avec la
  mention explicite `à confirmer`.
- **Liens demandés par l'énoncé** : aucun dossier `.git` n'est présent dans le
  dossier de travail et aucune URL de dépôt Git ni de partage privé du dataset
  ou des modèles ne figure dans les sources. Ces liens sont signalés comme
  absents en annexe D et devront être ajoutés avant le dépôt officiel.
- **Identités des participants** : les identifiants `participant_01` à
  `participant_03` sont anonymes ; aucune identité réelle n'est recherchée ni
  mentionnée.
- **Tests physiques** : aucun journal systématique de tests utilisateurs avec
  plusieurs participants, distances ou éclairages n'a été trouvé. Les seules
  validations rapportées sont les 130 tests unitaires, le contrôle automatique
  du dataset et les captures réelles de l'application.
- **Commandes réelles** : l'application affiche, horodate et historise les
  commandes ; elle ne pilote aucun logiciel externe. Le rapport décrit donc des
  commandes simulées dans l'interface, conformément au code.

La page de couverture et l'annexe D utilisent le mécanisme
`\placeholder{...}` pour rendre ces manques visibles. Les métadonnées PDF
indiquent « Groupe de mini-projet (noms à compléter) » et devront être mises à
jour en même temps que la couverture (`pdfauthor` dans `main.tex`).

## 5. Recommandations avant le dépôt officiel

1. Renseigner les noms des membres, l'encadrant(e) et l'année universitaire
   dans `reports/technical_report/frontmatter/cover.tex`, puis mettre à jour
   `pdfauthor` dans `main.tex`.
2. Ajouter les liens demandés (dépôt Git, dataset privé, modèles sauvegardés)
   dans le rapport, puis mettre à jour l'annexe D et la conclusion en
   conséquence. Ne pas inventer ces URL.
3. Recompiler avec la séquence documentée dans
   `reports/technical_report/README.md` et vérifier `main.pdf` ainsi que
   `main.log`.
4. Si les documents historiques sont mis à jour un jour, actualiser en même
   temps les chapitres 9, l'annexe D et le présent audit, car le rapport
   mentionne explicitement leur caractère obsolète.

## 6. Conclusion

L'état vérifié du projet est cohérent : dataset complet et sans doublon, matrices
alignées et empreinte unique, modèles et métadonnées présents, évaluation réelle
sur un participant réservé, captures authentiques, tests unitaires réussis et
rapport LaTeX compilable. Les divergences relevées concernent uniquement des
documents historiques ou des fichiers de dépôt antérieurs à l'état final ; elles
sont documentées ci-dessus et n'affectent pas les résultats expérimentaux
présentés dans le rapport.
