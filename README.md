# Reconnaissance de gestes de la main en temps réel

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Poetry](https://img.shields.io/badge/Poetry-2.5.3-blue)](https://python-poetry.org/)
[![Ruff](https://img.shields.io/badge/Ruff-0.17.8-orange)](https://docs.astral.sh/ruff/)
[![Tests](https://img.shields.io/badge/pytest-180%20tests-brightgreen)](#qualité-tests-et-ci)
[![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen)](#qualité-tests-et-ci)
[![CI](https://github.com/soukai237/HandVision/actions/workflows/ci.yml/badge.svg)](https://github.com/soukai237/HandVision/actions/workflows/ci.yml)

**Mini-projet de vision artificielle — ENIAD Berkane (Université Mohammed Ier, Oujda)**  
Année universitaire 2026/2027

Réalisé par **Ahmadou Soukairadjou** et **El Moustapha Sidi El Moctar** · Encadré par **Ali El Habchi**

Application de bureau capable de segmenter une main dans un flux webcam, de reconnaître cinq gestes et de déclencher une commande, en utilisant **exclusivement des méthodes classiques de vision artificielle et de Machine Learning** : seuillage sur différence à un arrière-plan calibré, morphologie mathématique, descripteurs d'image (pixels bruts et HOG) et classifieurs scikit-learn (k-NN et SVM). Aucun réseau de neurones, aucun modèle pré-entraîné, aucun détecteur externe (MediaPipe, YOLO, etc.) n'est utilisé.

> **État du projet — complet et industrialisé**
>
> - **Dataset réel** : 750 silhouettes `64 × 64` (3 participants × 5 gestes × 50 images), validation automatique `CONFORME (0 erreur, 0 avertissement)`.
> - **Modèles entraînés** : M1 à M4 + `final_model` (copie de M4, HOG + SVM RBF), avec métadonnées JSON et protocole strict par participant.
> - **Résultats réels** : 30 livrables d'évaluation (métriques, matrices de confusion, figures, exemples d'erreurs) ; M4 atteint **85,60 % d'accuracy** et **0,8534 de F1 macro** sur les 250 images de test de `participant_03`.
> - **Rapport technique final** : [`reports/technical_report/main.pdf`](reports/technical_report/main.pdf) (99 pages), source de vérité scientifique.
> - **Industrialisation** : Poetry 2.5.3 (Python 3.11), pytest + couverture (180 tests collectés : 179 réussis, 1 test webcam ignoré par défaut ; couverture 88 %), Ruff, Poethepoet, suivi **optionnel** Comet ML / Opik, CI GitHub Actions et documentation dans [`docs/development/`](docs/development/).
> - **Dépôt public** : <https://github.com/soukai237/HandVision> (branche `main`).
>
> Le fichier `requirements.txt` est conservé comme trace historique ; **Poetry est le gestionnaire officiel des dépendances**.

---

## Sommaire

- [Aperçu](#aperçu)
- [Résultats expérimentaux](#résultats-expérimentaux)
- [Architecture](#architecture)
- [Technologies et dépendances](#technologies-et-dépendances)
- [Installation](#installation)
- [Commandes et tâches Poethepoet](#commandes-et-tâches-poethepoet)
- [Guide d'utilisation](#guide-dutilisation)
  - [Webcam et calibration](#webcam-et-calibration)
  - [Collecte du dataset](#collecte-du-dataset)
  - [Extraction des caractéristiques](#extraction-des-caractéristiques)
  - [Entraînement des modèles](#entraînement-des-modèles)
  - [Évaluation comparative](#évaluation-comparative)
  - [Application temps réel](#application-temps-réel)
- [Données, modèles et confidentialité](#données-modèles-et-confidentialité)
- [Qualité, tests et CI](#qualité-tests-et-ci)
- [Suivi optionnel Comet ML et Opik](#suivi-optionnel-comet-ml-et-opik)
- [Rapport, captures et protocole physique](#rapport-captures-et-protocole-physique)
- [Limites et perspectives](#limites-et-perspectives)
- [Dépannage et aide-mémoire](#dépannage-et-aide-mémoire)
- [Documentation et ressources](#documentation-et-ressources)

---

## Aperçu

Le projet transforme une webcam en manette sans contact. À chaque image :

1. une région d'intérêt (ROI) de `300 × 300` pixels est extraite du flux `640 × 480` ;
2. la main y est segmentée par différence avec un arrière-plan vide calibré ;
3. la plus grande composante est recadrée et normalisée en une silhouette binaire `64 × 64` ;
4. un descripteur (pixels bruts ou HOG) est extrait et classé parmi cinq gestes ;
5. après stabilisation sur les cinq dernières prédictions, la commande associée est déclenchée une seule fois.

| Geste (classe) | Commande déclenchée |
| --- | --- |
| `fist` (poing fermé) | **Pause** |
| `one_finger` (index levé) | **Sélectionner** |
| `two_fingers` (index et majeur levés) | **Suivant** |
| `open_hand` (main ouverte, doigts écartés) | **Lecture** |
| `thumbs_up` (pouce levé) | **Valider** |
| *aucune main* | Affichage « Aucune main » — **aucun appel au classificateur** |

L'absence de main est détectée par la segmentation (aucun contour retenu ou silhouette vide) et non par une sixième classe du classifieur.

---

## Résultats expérimentaux

Protocole : entraînement sur `participant_01` et `participant_02` (500 images), test réservé sur `participant_03` (250 images, jamais utilisé pour l'entraînement ni le réglage). Le modèle final **M4** (HOG + SVM RBF) est fixé **a priori**, sans sélection sur le test.

| Modèle | Représentation | Classifieur | Accuracy | F1 macro | Temps moyen (ms/image) | Erreurs / 250 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M1 | Pixels bruts (4 096) | k-NN (`k=5`) | 0,6920 | 0,6793 | 4,42 | 77 |
| M2 | Pixels bruts (4 096) | SVM RBF (`C=10`, `gamma='scale'`) | 0,8480 | 0,8480 | 2,02 | 38 |
| M3 | HOG (1 764) | k-NN (`k=5`) | 0,7920 | 0,7720 | 5,72 | 52 |
| **M4 (final)** | **HOG (1 764)** | **SVM RBF (`C=10`, `gamma='scale'`)** | **0,8560** | **0,8534** | **3,31** | **36** |

Le temps mesuré couvre l'extraction des caractéristiques et la prédiction (images déjà chargées, préchauffage non chronométré). L'analyse complète (matrices de confusion, erreurs, interprétation) figure dans [`results/metrics/evaluation_summary.md`](results/metrics/evaluation_summary.md), [`results/metrics/evaluation_metrics.json`](results/metrics/evaluation_metrics.json) et le rapport technique [`reports/technical_report/main.pdf`](reports/technical_report/main.pdf).

---

## Architecture

```text
visions/
├── config.py                  # Configuration centrale (chemins, ROI, classes, modèles, seuils)
├── preprocessing.py           # Webcam, ROI, calibration, segmentation, morphologie, normalisation
├── ui.py                      # Panneaux texte OpenCV, translittération ASCII, captures PNG
├── features.py                # Descripteurs pixels (4 096) et HOG (1 764), matrices, empreinte, visualisations
├── collect_data.py            # Collecte interactive, anti-doublon, contrôle automatique du dataset
├── train.py                   # Séparation par participant, entraînement M1–M4, modèle final M4, cache vérifié
├── evaluate.py                # Évaluation comparative sur participant_03, métriques, figures, erreurs
├── app.py                     # Application temps réel : stabilisation 5/3, commandes, tableau de bord, FPS
├── tracking/                  # Suivi optionnel isolé (Comet ML, Opik, métadonnées, sanitisation)
├── dataset/                   # 750 silhouettes réelles 64 × 64 (images privées, ignorées par Git)
├── models/                    # M1–M4 + final_model (.joblib + .json)
├── results/
│   ├── features/              # X_pixels.npy, X_hog.npy, y.npy, participants.npy, image_paths.npy, métadonnées
│   ├── figures/               # Visualisations HOG, graphiques comparatifs, planches d'erreurs
│   ├── confusion_matrices/    # Matrices de confusion (CSV + PNG)
│   └── metrics/               # Rapports, métriques JSON, tableaux comparatifs, synthèse
├── screenshots/               # 16 captures réelles (application, pipeline, HOG)
├── reports/
│   ├── technical_report/      # Rapport final LaTeX + main.pdf (source de vérité)
│   └── rapport_technique.*    # Anciens rapports historiques
├── docs/development/          # Documentation de développement et validation
├── tools/                     # Générateur historique du rapport .docx
├── tests/                     # 180 tests organisés par catégories (unit, integration, models, …)
├── .github/workflows/ci.yml   # CI GitHub Actions (sans webcam, sans secrets, sans réentraînement)
├── pyproject.toml             # Poetry, pytest, coverage, Ruff, Poethepoet
├── poetry.lock                # Verrouillage reproductible des dépendances
├── .env.example               # Modèle de configuration locale sans secret (suivi désactivé)
├── .gitignore                 # Secrets, caches, couverture, dataset et modèles binaires exclus
├── requirements.txt           # Trace historique (Poetry officiel)
├── README.md
└── ACCES_PRIVE_DRIVE.md       # Procédure d'accès privé au dataset et aux modèles (Google Drive)
```

### Chaîne de traitement

```text
Webcam (640 × 480)
   │  cv2.VideoCapture
   ▼
ROI 300 × 300 par slicing NumPy : frame[90:390, 170:470]   (avant toute annotation)
   │
   ▼
Niveaux de gris → flou gaussien (5 × 5) → |ROI − arrière-plan calibré|
   │
   ▼
Seuillage binaire (T = 30) → ouverture 3 × 3 → fermeture 3 × 3
   │
   ▼
Contours externes → plus grand contour (aire ≥ 1 000 px) → rectangle englobant
   │
   ▼
Coupe de l'avant-bras (1,4 R) si un seul contact → ré-extraction du plus grand contour
   │
   ▼
Recadrage → redimensionnement proportionnel INTER_NEAREST → centrage sur fond noir 64 × 64
   │
   ├──► Pixels : aplat / 255 → vecteur 4 096
   └──► HOG (9 orientations, 8 × 8, 2 × 2, L2-Hys) → vecteur 1 764
          │
          ▼
   M1/M2 (pixels) ou M3/M4 (HOG) — modèle final M4 : HOG + SVM RBF
          │
          ▼
   Fenêtre glissante de 5 prédictions (deque + Counter) : confirmation si ≥ 3 voix
          │
          ▼
   Commande déclenchée une seule fois, réarmée au retrait de la main
```

### Rôle des modules

| Module | Responsabilité principale |
| --- | --- |
| `config.py` | Chemins portables dérivés de `BASE_DIR`, ROI, paramètres de prétraitement, classes, commandes, participants, spécifications M1–M4, paramètres de collecte et de stabilisation. |
| `preprocessing.py` | Ouverture webcam, extraction ROI, prétraitement, différence, seuillage, morphologie, extraction du contour, normalisation, dessin sur la frame, contrôle qualité, panneau des étapes. |
| `ui.py` | Translittération ASCII pour OpenCV, panneaux texte, sauvegarde de captures PNG aux noms uniques. |
| `features.py` | Extraction pixels/HOG, découverte déterministe du dataset, empreinte SHA-256, sauvegarde/chargement des matrices, visualisations HOG. |
| `collect_data.py` | Sessions de collecte, refus des mauvaises segmentations et quasi-doublons, validation automatique du dataset, résumé de collecte. |
| `train.py` | Séparation stricte par participant, entraînement des quatre modèles, métadonnées, copie du modèle final M4, chargement vérifié, prédiction partagée. |
| `evaluate.py` | Contrôle du protocole, évaluation des quatre modèles dans des conditions identiques, mesure du temps d'inférence, livrables. |
| `app.py` | Stabilisation, gestion des commandes, moteur temps réel, FPS, tableau de bord OpenCV. |
| `tracking/` | Suivi optionnel découplé : Comet ML (entraînement/évaluation) et Opik (opérations de vision, temps réel asynchrone), sans jamais bloquer ni échouer le pipeline. |

---

## Technologies et dépendances

| Bibliothèque / outil | Version épinglée | Usage dans le projet |
| --- | --- | --- |
| Python | 3.11.8 (validé ; `>=3.11,<3.12`) | Langage et environnement d'exécution |
| Poetry | 2.5.3 | Gestion des dépendances et de l'environnement |
| `opencv-python` | 5.1.0.95 | Webcam, ROI, prétraitement, morphologie, contours, affichage |
| `numpy` | 2.4.6 | Tableaux, opérations vectorielles, matrices de caractéristiques |
| `scikit-image` | 0.26.0 | Descripteur `skimage.feature.hog` |
| `scikit-learn` | 1.9.1 | `KNeighborsClassifier`, `SVC`, métriques d'évaluation |
| `matplotlib` | 3.11.2 | Visualisations HOG, matrices de confusion, graphiques comparatifs |
| `joblib` | 1.6.0 | Sauvegarde et chargement des modèles entraînés |
| `pytest` | 9.2.0 | Tests |
| `pytest-cov` | 7.1.0 | Couverture terminal / HTML / XML |
| `pytest-mock` | 3.17.0 | Mocks |
| `ruff` | 0.17.8 | Lint et formatage |
| `poethepoet` | 0.49.0 | Tâches projet |
| `python-dotenv` | 1.2.4 | Lecture optionnelle de `.env` |
| `comet-ml` | 3.59.1 | SDK Comet ML optionnel (import paresseux) |
| `opik` | 2.5.15 | SDK Opik optionnel (import paresseux) |
| `python-docx` | 1.2.0 | Générateur historique du rapport `.docx` |

Les versions exactes et le verrouillage complet sont dans `pyproject.toml` et `poetry.lock`. Aucune bibliothèque de deep learning ni de détection pré-entraînée n'est utilisée.

---

## Installation

Prérequis : **Python 3.11** (validé avec 3.11.8) et **Poetry 2.5.3**. Une webcam et un affichage graphique ne sont nécessaires que pour la collecte, l'application et le test webcam optionnel.

```powershell
git clone https://github.com/soukai237/HandVision.git
cd HandVision
poetry --version
poetry check
poetry check --lock
poetry install --no-interaction
poetry env info
poetry show --top-level
```

Vérification rapide :

```powershell
poetry run python --version
poetry run poe check
```

- Si plusieurs versions de Python sont installées : `poetry env use 3.11` puis `poetry install --no-interaction`.
- Sous Linux, si OpenCV signale `libGL.so.1` manquant, installer les bibliothèques système `libgl1` et `libglib2.0-0` (la CI le fait).
- Les étapes détaillées, le dépannage et la configuration `.env` sont dans [`docs/development/SETUP.md`](docs/development/SETUP.md).
- `requirements.txt` reste présent comme archive historique ; ne pas s'en servir comme source d'installation officielle.

Configuration optionnelle du suivi (aucune clé nécessaire par défaut) :

```powershell
Copy-Item .env.example .env
```

Sous Linux/macOS, utiliser `cp .env.example .env`. Le fichier `.env` est ignoré par Git. Sans clé ou avec `COMET_DISABLED=true` / `OPIK_DISABLED=true`, Comet ML et Opik restent inactifs et le pipeline fonctionne normalement.

---

## Commandes et tâches Poethepoet

```powershell
poetry run poe --help
poetry run poe lint
poetry run poe format
poetry run poe format-check
poetry run poe test
poetry run poe check
```

| Tâche | Action |
| --- | --- |
| `lint`, `format`, `format-check` | `ruff check .`, `ruff format .`, `ruff format --check .` |
| `test` | Suite complète (`pytest`, webcam ignorée par défaut) |
| `test-unit`, `test-integration`, `test-models` | Tests unitaires, d'intégration et des modèles réels |
| `test-functional`, `test-performance`, `test-acceptance` | Tests fonctionnels, benchmarks et acceptation |
| `test-webcam` | Test webcam manuel optionnel (ignoré par défaut) |
| `test-all` | Tous les tests automatisés sans webcam |
| `coverage`, `coverage-html` | Couverture terminal ; terminal + HTML (`htmlcov/`) + XML (`coverage.xml`) |
| `train`, `evaluate`, `app`, `collect` | Points d'entrée réels (`python train.py`, etc.) |
| `check` | `lint` + `format-check` + `test-unit` + `test-integration` + `test-models` |

Les tâches `train`, `evaluate`, `app` et `collect` utilisent les chemins par défaut et écrivent dans les artefacts de production ; pour une vérification non destructive, utiliser les scripts avec des répertoires temporaires explicites.

---

## Guide d'utilisation

### Webcam et calibration

Tous les réglages sont centralisés dans `config.py` :

| Paramètre | Valeur par défaut | Rôle |
| --- | --- | --- |
| `CAMERA_INDEX` | `0` | Indice de la webcam (surchargeable par `--camera`) |
| `FRAME_WIDTH`, `FRAME_HEIGHT` | `640`, `480` | Résolution cible ; toute frame de taille différente est redimensionnée |
| `ROI_X`, `ROI_Y` | `170`, `90` | Coin supérieur gauche de la ROI |
| `ROI_WIDTH`, `ROI_HEIGHT` | `300`, `300` | Taille de la ROI (centrée dans l'image `640 × 480`) |
| `ROI` | `(170, 90, 300, 300)` | Tuple `(x, y, largeur, hauteur)` |

- La ROI est extraite **par slicing NumPy** (`frame[y:y+h, x:x+w]`) avant tout dessin ; le rectangle affiché est ajouté ensuite sur une copie de l'image.
- Sous Windows, `preprocessing.open_camera` essaie d'abord le backend DirectShow (`cv2.CAP_DSHOW`), puis le backend par défaut en cas d'échec.
- Si une image lue n'a pas la taille `640 × 480`, elle est redimensionnée pour garantir la cohérence de la ROI.
- Placez la main **à l'intérieur de la ROI**, paume ou dos de la main face à la caméra, à environ 40–60 cm, sur un fond uni si possible.

#### Calibration de l'arrière-plan

La segmentation repose sur la différence entre la ROI courante et un arrière-plan **vide** mémorisé pendant la session :

1. retirez complètement la main de la ROI (et évitez de bouger le corps ou la chaise dans la ROI) ;
2. appuyez sur **`b`** : la ROI est convertie en niveaux de gris puis floutée (gaussien `5 × 5`) et devient l'arrière-plan de référence ;
3. tant qu'aucune calibration n'a été faite, aucune segmentation n'est exécutée : l'interface affiche la ROI en attente de calibration ;
4. **recalibrez avec `b`** après un changement d'éclairage, de position ou d'arrière-plan.

Dans l'application temps réel, `b` réinitialise aussi l'historique de stabilisation et réarme les commandes. Paramètres par défaut : flou gaussien `5 × 5`, seuil `T = 30`, ouverture et fermeture `3 × 3`, aire minimale de contour `1 000` pixels. La silhouette est recadrée, redimensionnée proportionnellement en `64 × 64` avec `INTER_NEAREST`, puis centrée sur fond noir ; en l'absence de main, `hand_detected = False` et `silhouette = None`.

### Collecte du dataset

Objectif : 3 participants × 5 gestes × 50 images = **750 silhouettes** minimum, avec au moins 2 sessions distinctes par participant (`s01`, `s02`, ...). Variez légèrement la position dans la ROI, la distance et l'orientation du poignet. N'utilisez **jamais** d'images générées artificiellement pour le dataset réel.

```powershell
poetry run python collect_data.py                # mode interactif
poetry run python collect_data.py --participant participant_01 --gesture open_hand --session s01
poetry run python collect_data.py --camera 1
poetry run python collect_data.py --check        # vérification sans webcam
poetry run poe collect                           # tâche Poe (collecte interactive)
```

Touches pendant la collecte : `b` calibrer, `a` activer/désactiver l'auto-capture, `s` ou `Espace` enregistrer une silhouette, `c` capture haute résolution du panneau des étapes dans `screenshots/`, `q`/`Échap` quitter.

Contrôles avant enregistrement : main détectée, silhouette binaire `64 × 64` non vide, aire ≥ `1 000` px, remplissage entre `3 %` et `90 %` (bornes configurées), marge d'au moins 2 px par rapport aux bords de la ROI, pas de quasi-doublon (IoU ≥ `0,96` avec les 20 dernières silhouettes du geste), nommage unique `sXX_NNNN.png`.

`--check` renvoie un code de sortie `0` si le dataset est conforme, `1` sinon ; il vérifie participants, classes, dimensions, binarité, nommage, doublons, volumétrie et sessions. Le dataset réel actuel est conforme (750 images, 0 erreur, 0 avertissement).

### Extraction des caractéristiques

```powershell
poetry run python features.py              # matrices + métadonnées + 5 visualisations HOG
poetry run python features.py --skip-viz   # sans les figures HOG
```

| Représentation | Dimensions | Calcul |
| --- | ---: | --- |
| **Pixels bruts** | **4 096** | Silhouette `64 × 64` aplatie en vecteur de `4 096` valeurs normalisées par `/ 255` (dans `[0, 1]`). |
| **HOG** | **1 764** | `skimage.feature.hog` avec `orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm='L2-Hys'` ; `7 × 7` blocs × `2 × 2` cellules × `9` orientations = `1 764` valeurs. |

Fichiers produits dans `results/features/` : `X_pixels.npy` (`(n, 4096)`, `float64`), `X_hog.npy` (`(n, 1764)`, `float64`), `y.npy` (étiquettes `0` à `4` dans l'ordre `fist`, `one_finger`, `two_fingers`, `open_hand`, `thumbs_up`), `participants.npy`, `image_paths.npy`, `feature_metadata.json` (classes, dimensions, paramètres, empreinte SHA-256 du dataset, date). Les lignes sont alignées et l'ordre de parcours est déterministe. Les visualisations HOG sont écrites dans `results/figures/` et copiées dans `screenshots/`.

### Entraînement des modèles

```powershell
poetry run python train.py                    # recharge le cache si l'empreinte correspond, sinon le reconstruit
poetry run python train.py --rebuild-features # force la reconstruction des matrices
poetry run poe train                          # tâche Poe
```

**Séparation stricte :**

- **Entraînement** : `participant_01` + `participant_02` uniquement (500 images) ;
- **Test réservé** : `participant_03` (250 images), jamais utilisé pour l'entraînement ni pour le réglage des hyperparamètres ;
- les cinq classes doivent être présentes dans les deux sous-ensembles, sinon `train.py` s'arrête avec une erreur ;
- les hyperparamètres et le modèle final sont **fixés à l'avance** dans `config.py`.

| Modèle | Représentation | Classifieur | Hyperparamètres | Fichiers |
| --- | --- | --- | --- | --- |
| **M1** | Pixels bruts (4 096) | k-NN | `n_neighbors=5` | `models/M1_pixels_knn.joblib` + `.json` |
| **M2** | Pixels bruts (4 096) | SVM RBF | `kernel='rbf'`, `C=10`, `gamma='scale'` | `models/M2_pixels_svm.joblib` + `.json` |
| **M3** | HOG (1 764) | k-NN | `n_neighbors=5` | `models/M3_hog_knn.joblib` + `.json` |
| **M4** | HOG (1 764) | SVM RBF | `kernel='rbf'`, `C=10`, `gamma='scale'` | `models/M4_hog_svm.joblib` + `.json` |

**M4 est le modèle final**, choisi a priori. `train.py` le copie vers `models/final_model.joblib` et `models/final_model.json`, chargés par `app.py`. Le cache de caractéristiques est validé par l'empreinte SHA-256 du dataset (chemins relatifs + contenus) ; s'il est obsolète, les matrices sont reconstruites et sauvegardées.

### Évaluation comparative

```powershell
poetry run python evaluate.py
poetry run poe evaluate
```

L'évaluation charge M1–M4 et le modèle final, vérifie le protocole (métadonnées, absence de fuite de `participant_03`, `final_model == M4`, `test_used_for_training_or_tuning == false`), puis évalue chaque modèle sur les 250 images de `participant_03` avec la même fonction d'inférence (`train.predict_gesture`).

Métriques par modèle : accuracy, précision macro, rappel macro, F1 macro, matrice de confusion `5 × 5`, rapport de classification par classe, temps moyen d'inférence par image (extraction + prédiction, avec préchauffage non chronométré), exemples mal classés.

**30 livrables** sont écrits :

| Dossier | Fichiers |
| --- | --- |
| `results/metrics/` | `model_comparison.csv`, `model_comparison.md`, `evaluation_metrics.json`, `evaluation_summary.md`, `classification_report_<M>.txt`, `<M>_metrics.json`, `<M>_misclassified.json` (M1 à M4) |
| `results/confusion_matrices/` | `<M>_confusion_matrix.csv`, `confusion_matrix_<M>.png` (M1 à M4) |
| `results/figures/` | `comparison_metrics.png`, `comparison_inference_time.png`, `misclassified_<M>.png` (M1 à M4) |

Les résultats réels sont résumés en [section Résultats expérimentaux](#résultats-expérimentaux) et détaillés dans [`results/metrics/evaluation_summary.md`](results/metrics/evaluation_summary.md).

### Application temps réel

```powershell
poetry run python app.py                         # modèle final models/final_model.joblib + final_model.json
poetry run python app.py --camera 1
poetry run python app.py --model models/M4_hog_svm.joblib --metadata models/M4_hog_svm.json
poetry run poe app
```

L'application charge le modèle final M4 (HOG + SVM), ouvre la webcam et affiche un tableau de bord `1300 × 660` : image annotée (ROI, contour retenu, rectangle englobant), panneau des étapes, état du système (calibration, geste prédit/confirmé, votes, FPS, messages), commandes déclenchées (dernière commande, geste actif, historique, compteur).

![Tableau de bord de l'application temps réel](screenshots/app_20261221_204031_159.png)

*Capture réelle du tableau de bord — geste `thumbs_up` confirmé, commandes déclenchées et FPS affichés.*

| Touche | Action |
| --- | --- |
| `b` | Calibrer l'arrière-plan (main retirée de la ROI) ; réinitialise la stabilisation et réarme les commandes |
| `s` | Enregistrer une capture réelle du tableau de bord dans `screenshots/app_<horodatage>.png` |
| `q` ou `Échap` | Quitter |

#### Stabilisation et déclenchement des commandes

- Les cinq dernières prédictions sont conservées dans une `collections.deque(maxlen=5)` ; un `collections.Counter` compte les voix.
- **Aucune confirmation avant 5 prédictions.** Ensuite, un geste est confirmé si au moins **3 prédictions sur 5** sont identiques.
- Dès que la main disparaît (`hand_detected = False`), l'application affiche **« Aucune main »**, **n'appelle pas le classifieur**, vide l'historique de stabilisation et réarme la commande.
- Une commande n'est déclenchée qu'**une seule fois par geste confirmé** : un geste différent déclenche sa propre commande ; le même geste peut redéclencher après un retrait de la main ou une recalibration (`b`).
- Le déclenchement est horodaté (`HH:MM:SS`).

---

## Données, modèles et confidentialité

### Structure du dataset

```text
dataset/
├── README.md
├── participant_01/{fist,one_finger,two_fingers,open_hand,thumbs_up}/sXX_NNNN.png
├── participant_02/{...}
└── participant_03/{...}          # réservé au test
```

- Chaque image : matrice `uint8` `64 × 64`, valeurs `{0, 255}`, silhouette blanche centrée sur fond noir, sans couleur ni visage.
- Nommage `sXX_NNNN.png` (`sXX` session, `NNNN` numéro d'ordre).
- Volumétrie cible : 50 images par geste et par participant, soit 750 images.
- Les images et données personnelles sont exclues de Git (`.gitignore`) et doivent être conservées dans un espace privé avec l'accord des participants.

### Modèles sauvegardés

Chaque modèle est sauvegardé par `joblib.dump` (compression niveau 3) avec un fichier JSON de métadonnées de même nom. Exemple de métadonnées (`M4_hog_svm.json` / `final_model.json`) :

```json
{
  "model_id": "M4",
  "name": "HOG + SVM (RBF)",
  "is_final_model": true,
  "feature_type": "hog",
  "feature_params": {
    "orientations": 9,
    "pixels_per_cell": [8, 8],
    "cells_per_block": [2, 2],
    "block_norm": "L2-Hys"
  },
  "feature_dim": 1764,
  "classifier_type": "svm",
  "classifier_params": {"kernel": "rbf", "C": 10.0, "gamma": "scale"},
  "classes": ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"],
  "training_participants": ["participant_01", "participant_02"],
  "split_protocol": {
    "train_participants": ["participant_01", "participant_02"],
    "test_participants_reserved": ["participant_03"],
    "test_used_for_training_or_tuning": false,
    "final_model_fixed_in_advance": "M4"
  }
}
```

Les métadonnées réelles contiennent aussi `training_date`, `dataset_info`, `dataset_fingerprint` et `sklearn_version`. Au chargement, `train.load_model_with_metadata` vérifie l'existence des fichiers, la cohérence des classes, le type et la dimension des caractéristiques avec l'estimateur, et les étiquettes internes. `final_model.joblib` est identique octet pour octet à `M4_hog_svm.joblib`.

Les modèles binaires `.joblib` ne sont pas versionnés ; les métadonnées JSON et `models/README.md` sont suivis dans Git.

---

## Qualité, tests et CI

```powershell
poetry run poe test          # suite complète : 179 réussis, 1 ignoré (webcam)
poetry run poe check         # lint + format + unit + integration + models
poetry run poe coverage-html # terminal + htmlcov/ + coverage.xml
poetry run poe test-unit     # etc.
```

| Catégorie | Dossier | Tests | Rôle |
| --- | --- | ---: | --- |
| Unitaire | `tests/unit/` | 83 | Config, prétraitement, features, UI, tracking (config, sanitisation, Comet, Opik) |
| Intégration | `tests/integration/` | 61 | Entraînement, évaluation, collecte sur données synthétiques en `tmp_path` |
| Modèles | `tests/models/` | 9 | Modèles réels en lecture seule (skip si absents) |
| Fonctionnel | `tests/functional/` | 22 | Gestes → commandes, vote 5/3, confirmation, déclenchement unique, reset, réarmement |
| Performance | `tests/performance/` | 3 | Benchmarks informatifs, aucun seuil bloquant |
| Acceptation | `tests/acceptance/` | 1 | Mini-dataset synthétique → entraînement CLI → évaluation CLI → temps réel |
| Webcam | `tests/webcam/` | 1 | Protocole manuel optionnel, ignoré par défaut |

Validation finale : **180 tests collectés, 179 réussis, 1 ignoré** (`test_manual_webcam_protocol_detects_hand_and_returns_binary_silhouette`, désactivé sans `HAND_GESTURE_RUN_WEBCAM=1`), **0 échec**, couverture **88 %** (2 995 instructions, 355 manquées). `ruff check .` affiche `All checks passed!` et `ruff format --check .` vérifie 41 fichiers sans reformatage (dont 9 fichiers Markdown). `poetry run poe check` valide 153 tests (83 unitaires + 61 intégration + 9 modèles).

- Les tests n'effectuent **aucun appel réseau** et ne modifient jamais `dataset/`, `models/`, `results/` ou `screenshots/`.
- Les 130 tests historiques ont été réorganisés sans duplication ; 50 tests ont été ajoutés.
- Détail complet, protocole webcam et tableau de couverture : [`docs/development/TESTING.md`](docs/development/TESTING.md).
- Configuration Ruff, tâches Poethepoet et résultats : [`docs/development/CODE_QUALITY.md`](docs/development/CODE_QUALITY.md).

### Intégration continue

Le workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (GitHub Actions) s'exécute sur `ubuntu-latest` avec Python 3.11 et Poetry 2.5.3, sur chaque *push* vers `main`/`master`, chaque *pull request* et manuellement (`workflow_dispatch`) :

- `poetry check`, `poetry check --lock` et installation depuis `poetry.lock` ;
- `ruff check .` et `ruff format --check .` ;
- tests `tests/unit`, `tests/integration`, `tests/functional` et `tests/models` avec couverture et export `coverage.xml` (artefact) ;
- **sans webcam**, **sans clé** Comet/Opik, **sans téléchargement du dataset** et **sans réentraînement** ; les tests des modèles réels sont ignorés proprement si les `.joblib` ne sont pas versionnés.

Le dépôt public est disponible sur GitHub : <https://github.com/soukai237/HandVision> (branche `main`). Voir [`docs/development/DEVELOPMENT_WORKFLOW.md`](docs/development/DEVELOPMENT_WORKFLOW.md) pour le cycle de développement, les règles de préservation et la checklist.

---

## Suivi optionnel Comet ML et Opik

Le module `tracking/` découple totalement le suivi du pipeline scientifique :

- **Comet ML** (<https://www.comet.com/docs/v2/>) : journalisation optionnelle des entraînements et évaluations (hyperparamètres HOG/k-NN/SVM, métriques, temps, environnement, artefacts JSON/métadonnées et modèle final ; jamais le dataset complet ni les images) ;
- **Opik** (<https://www.comet.com/docs/opik/>) : traçage optionnel des opérations réelles de vision (prétraitement, caractéristiques, chargement, prédiction, évaluation, reconnaissance complète) avec durées, statut, erreurs, modèle et classes ; **aucune image brute** n'est journalisée ;
- en temps réel, l'envoi Opik passe par une **file bornée + thread daemon** : la boucle webcam n'attend jamais le réseau ;
- sans clé API ou avec `COMET_DISABLED=true` / `OPIK_DISABLED=true`, aucun import SDK et aucun appel réseau ; les erreurs SDK/réseau sont absorbées et n'échouent jamais le pipeline ;
- Comet accepte un mode **hors ligne** local (`COMET_OFFLINE=true`, `COMET_OFFLINE_DIRECTORY=...`).

Variables principales (voir [`.env.example`](.env.example)) :

| Variable | Valeur par défaut | Rôle |
| --- | --- | --- |
| `COMET_API_KEY` | vide | Clé API Comet ML |
| `COMET_PROJECT_NAME` | `hand-gesture-recognition` | Projet Comet ML |
| `COMET_WORKSPACE` | vide | Espace de travail Comet ML |
| `COMET_DISABLED` | `true` | Désactive Comet ML |
| `COMET_OFFLINE` | `false` | Active le mode hors ligne local |
| `COMET_OFFLINE_DIRECTORY` | vide | Dossier de sortie du mode hors ligne |
| `OPIK_API_KEY` | vide | Clé API Opik |
| `OPIK_PROJECT_NAME` | `hand-gesture-recognition` | Projet Opik |
| `OPIK_WORKSPACE` | vide | Espace de travail Opik |
| `OPIK_DISABLED` | `true` | Désactive Opik |

Ne jamais committer `.env` ni de clé. Documentation complète : [`docs/development/EXPERIMENT_TRACKING.md`](docs/development/EXPERIMENT_TRACKING.md).

---

## Rapport, captures et protocole physique

- **Rapport technique final** : [`reports/technical_report/main.pdf`](reports/technical_report/main.pdf) (99 pages), compilé depuis les sources LaTeX de `reports/technical_report/` ; il constitue la source de vérité scientifique. Les anciens `reports/rapport_technique.md` et `reports/rapport_technique.docx` sont des documents historiques antérieurs.
- **Captures réelles** : `screenshots/` contient les 16 captures du pipeline, les visualisations HOG et les captures de l'application ; `results/figures/` contient les graphiques d'évaluation et les planches d'erreurs.
- **Test webcam automatisé optionnel** : `poetry run poe test-webcam` reste ignoré par défaut ; il suit un protocole manuel en deux étapes (ROI vide, puis main ouverte) et vérifie la silhouette binaire `64 × 64` sans écrire de fichier. Voir [`TESTING.md`](docs/development/TESTING.md#5-test-webcam-optionnel-protocole-manuel).
- **Protocole physique de référence** (détails et résultats dans le rapport) : pour chaque geste, calibrer avec `b`, présenter le geste environ 3 secondes, vérifier la commande confirmée une seule fois, retirer la main pour réarmer ; tester aussi absence de main, rotation du poignet, distance, changement d'éclairage/fond et lecture des FPS.

---

## Limites et perspectives

### Limites connues

- **Généralisation limitée** : un seul participant de test (`participant_03`), trois participants au total ; les résultats dépendent des conditions de collecte.
- **Arrière-plan statique obligatoire** : la soustraction de fond suppose une caméra stable et un fond vide ; recalibrer (`b`) en cas de changement.
- **Cinq gestes, une seule main** : le plus grand contour est retenu ; deux mains ne sont pas gérées.
- **Commandes simulées** : Pause, Sélectionner, Suivant, Lecture, Valider sont affichées et historisées dans l'application ; elles ne pilotent pas de lecteur multimédia externe.
- **Suivi distant non validé avec de vrais comptes** : Comet/Opik sont testés en mode désactivé, hors ligne (Comet) et avec faux SDK ; aucune connexion distante réelle n'a été effectuée faute d'identifiants.

### Perspectives

- Connecter les commandes à un lecteur multimédia ou à un diaporama réel.
- Étudier des descripteurs classiques complémentaires (moments de Hu, profils de projection) et une validation croisée par participant.
- Ajouter un lissage temporel du masque et une vérification de cohérence des commandes.
- Étendre la CI sur le dépôt GitHub public (tests de performance et d'acceptation) et, si souhaité, activer Comet/Opik avec des comptes dédiés.

---

## Dépannage et aide-mémoire

### Dépannage

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| `current project's supported Python range` | Interpréteur hors 3.11 | `poetry env use 3.11` puis `poetry install` |
| `poetry check --lock` échoue | `poetry.lock` désynchronisé | `poetry lock` puis `poetry install` |
| `ImportError: libGL.so.1` (Linux) | Bibliothèque système OpenCV absente | Installer `libgl1` et `libglib2.0-0` |
| `Erreur : Aucune image PNG dans : ...` | Dataset vide ou chemin incorrect | Vérifier `--dataset` ou collecter avec `collect_data.py` |
| `Erreur : Modèle introuvable : ...` | Modèles non entraînés | Lancer `poetry run python train.py` après collecte |
| `Erreur : --metadata nécessite aussi --model.` | `--metadata` utilisé seul | Fournir aussi `--model` |
| `Erreur caméra : ...` | Webcam absente ou occupée | Fermer les autres applications, essayer `--camera 1` |
| Fenêtre OpenCV absente / plante | Terminal sans affichage graphique | Exécuter dans une session de bureau locale |
| Accents mal affichés dans la console | Encodage PowerShell | `$env:PYTHONIOENCODING = "utf-8"` |
| `NON CONFORME` dans `--check` | Dataset incomplet ou invalide | Lire les erreurs listées et corriger la collecte |
| Segmentation vide ou bruitée | Arrière-plan non calibré ou modifié | Retirer la main puis appuyer sur `b` |
| Avertissement Comet/Opik | SDK ou réseau indisponible | Sans gravité : pipeline poursuivi ; vérifier `.env` si le suivi était voulu |

### Aide-mémoire

| Étape | Commande (PowerShell / Linux) |
| --- | --- |
| Installer | `poetry install --no-interaction` |
| Vérifier l'environnement | `poetry env info` |
| Console UTF-8 | `$env:PYTHONIOENCODING = "utf-8"` / `export PYTHONIOENCODING=utf-8` |
| Vérifier le dataset | `poetry run python collect_data.py --check` |
| Caractéristiques | `poetry run python features.py` |
| Entraîner | `poetry run poe train` |
| Évaluer | `poetry run poe evaluate` |
| Application | `poetry run poe app` |
| Tests complets | `poetry run poe test` |
| Contrôle rapide | `poetry run poe check` |
| Couverture | `poetry run poe coverage-html` |
| Régénérer le rapport `.docx` historique | `poetry run python tools/generer_rapport.py` |

---

## Documentation et ressources

- **Dépôt Git public** : <https://github.com/soukai237/HandVision> (branche `main`).
- **Dataset réel (privé, 750 silhouettes)** : à stocker dans un espace privé avec accord des participants ; images non versionnées.
- **Modèles entraînés** : les fichiers binaires `models/*.joblib` ne sont pas versionnés ; les métadonnées `models/*.json` sont suivies. Partager les binaires via un lien privé si nécessaire.
- **Accès privé (Google Drive)** : procédure, checklist et intégrité du dataset et des modèles binaires dans [`ACCES_PRIVE_DRIVE.md`](ACCES_PRIVE_DRIVE.md).
- **Rapport technique final** : [`reports/technical_report/main.pdf`](reports/technical_report/main.pdf).
- **Énoncé** : `Mini projet Vision.docx` (document fourni, non modifié).
- **Validation finale** : [`docs/development/FINAL_VALIDATION.md`](docs/development/FINAL_VALIDATION.md).

| Document | Contenu |
| --- | --- |
| [`SETUP.md`](docs/development/SETUP.md) | Installation Poetry, Python 3.11, `.env`, dépannage |
| [`TESTING.md`](docs/development/TESTING.md) | Catégories, isolation, couverture, protocole webcam |
| [`CODE_QUALITY.md`](docs/development/CODE_QUALITY.md) | Ruff, Poethepoet, tâches projet, CI |
| [`EXPERIMENT_TRACKING.md`](docs/development/EXPERIMENT_TRACKING.md) | Comet ML et Opik optionnels, confidentialité, temps réel |
| [`DEVELOPMENT_WORKFLOW.md`](docs/development/DEVELOPMENT_WORKFLOW.md) | Workflow, gouvernance des artefacts, CI |
| [`INITIAL_AUDIT.md`](docs/development/INITIAL_AUDIT.md) | Audit initial avant industrialisation |
| [`FINAL_VALIDATION.md`](docs/development/FINAL_VALIDATION.md) | Validations réelles, chiffres, limites et points résiduels |

---

*Projet académique — ENIAD Berkane, Université Mohammed Ier, Oujda.*
