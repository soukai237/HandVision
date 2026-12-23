# Audit initial — industrialisation du projet

**Projet** : reconnaissance de gestes de la main en temps réel (ENIAD Berkane)  
**Date de l'audit** : 23 décembre 2026  
**Périmètre** : état du dépôt avant toute modification d'industrialisation  
**Statut** : document de référence initial ; il précède la configuration Poetry, Pytest/couverture, Ruff, Poethepoet, le suivi Comet ML/Opik, la CI et la documentation de développement.

> Cet audit a été réalisé par inspection directe des fichiers, analyse AST des modules
> et des tests, lecture des métadonnées JSON, calcul d'empreintes SHA-256 et exécution
> des commandes de contrôle. Aucun dataset, modèle, résultat scientifique, capture ou
> rapport n'a été modifié. Seul le présent document a été créé à ce stade.

---

## 1. Synthèse exécutive

Le projet est **fonctionnel et scientifiquement complet** : 750 silhouettes réelles,
4 modèles entraînés + le modèle final M4, 30 livrables d'évaluation, 16 captures réelles,
un rapport technique compilé (99 pages) et **130 tests réussis**. En revanche, il n'est
pas encore **industrialisé** :

- pas de `pyproject.toml` ni de `poetry.lock` ; l'installation repose sur `requirements.txt` ;
- pas de configuration Pytest centralisée, de couverture (`pytest-cov`) ni d'organisation
  des tests par catégories (`unit`, `integration`, `models`, `functional`, `performance`,
  `acceptance`) ;
- pas de configuration Ruff ni d'outil de tâches Poethepoet ;
- pas de module de suivi d'expériences Comet ML ni de traçage Opik ;
- pas de workflow CI GitHub Actions ni de dossier `docs/development/` ;
- pas de `.env.example` et `.gitignore` à compléter pour les secrets/caches modernes ;
- le `README.md` racine décrit un état ancien (« dataset à produire ») et des commandes
  d'installation qui ne correspondent plus à l'état réel.

Le dépôt local **ne contient pas de dossier `.git`** (`git rev-parse` échoue) : l'état Git
ne peut donc pas être vérifié, mais le workflow CI peut être préparé pour un futur dépôt.

---

## 2. Arborescence et inventaire

### 2.1 Racine du projet

| Entrée | Taille / nature | Observation |
| --- | ---: | --- |
| `app.py` | 24 324 octets, 624 lignes | Application temps réel + CLI |
| `collect_data.py` | 35 755 octets, 850 lignes | Collecte webcam, contrôle qualité, validation dataset |
| `config.py` | 6 977 octets, 196 lignes | Configuration centrale |
| `evaluate.py` | 36 500 octets, 883 lignes | Évaluation comparative M1–M4 |
| `features.py` | 19 464 octets, 491 lignes | Pixels 64×64 et HOG, matrices, visualisations |
| `preprocessing.py` | 28 872 octets, 670 lignes | ROI, segmentation, morphologie, normalisation |
| `train.py` | 21 014 octets, 476 lignes | Entraînement M1–M4 et modèle final M4 |
| `ui.py` | 3 614 octets, 109 lignes | Panneaux texte OpenCV et captures PNG |
| `requirements.txt` | 506 octets | Dépendances épinglées historiques |
| `README.md` | 43 469 octets, 817 lignes | Documentation racine, partiellement obsolète |
| `.gitignore` | 726 octets | Ignore venv, caches, images dataset, modèles `.joblib`/`.pkl` |
| `renome.py` | 3 514 octets, 132 lignes | Script historique de renommage/doublons, non intégré au pipeline |
| `Mini projet Vision.docx` | 431 990 octets | Énoncé fourni, à préserver |
| `reports/` | 81 fichiers, 10,61 Mio | Anciens rapports + `reports/technical_report/` (LaTeX + `main.pdf`) |
| `tools/generer_rapport.py` | 27 282 octets | Générateur historique du rapport `.docx` (obsolète) |
| `dataset/` | 767 fichiers, 0,33 Mio | Données réelles (750 PNG) + README + rapport de doublons obsolète |
| `models/` | 12 fichiers, 2,01 Mio | 5 modèles `.joblib` + 5 JSON + README + `.gitkeep` |
| `results/` | 46 fichiers, 34,42 Mio | Features, métriques, matrices, figures |
| `screenshots/` | 17 fichiers, 4,06 Mio | 16 PNG réels + `.gitkeep` |
| `tests/` | 8 fichiers `.py` + caches | `conftest.py` + 7 fichiers `test_*.py` |
| `docs/` | créé par cet audit | Futur emplacement de la documentation de développement |
| `'` (fichier sans nom) | 0 octet | Fichier vide accidentel à la racine, sans rôle identifié |
| `.pytest_cache/`, `__pycache__/` | caches | Non versionnables |

### 2.2 Absences constatées

Sont absents à la racine : `pyproject.toml`, `poetry.lock`, `pytest.ini`, `setup.cfg`,
`tox.ini`, `ruff.toml`, `.ruff.toml`, `poe_tasks.toml`, `Makefile`, `.env`,
`.env.example`, `.github/` et `.git/`.

### 2.3 Contenu détaillé des artefacts non modifiables

- **Dataset** : 750 PNG (`participant_01` à `participant_03` × 5 gestes × 50 images),
  `dataset/README.md`, `dataset/duplicates_report.csv` (document historique obsolète).
- **Modèles** : `M1_pixels_knn`, `M2_pixels_svm`, `M3_hog_knn`, `M4_hog_svm` et
  `final_model` (copie octet pour octet de M4), chacun avec `.joblib` + `.json`.
- **Résultats** : `results/features/` (5 tableaux `.npy` + `feature_metadata.json`),
  `results/metrics/` (16 fichiers), `results/confusion_matrices/` (8 fichiers),
  `results/figures/` (11 PNG : 6 évaluation + 5 HOG).
- **Captures** : 16 PNG réels dans `screenshots/` (6 application, 5 pipeline, 5 HOG).
- **Rapport technique final** : `reports/technical_report/main.pdf`
  (5 384 765 octets, SHA-256 `af70d998ec08d63c8630a2f570c6fa01798c00eddae11fcfd93e3bbe5e3edd17`),
  document de référence scientifique avec `reports/technical_report/README.md` et
  `reports/technical_report/AUDIT_PROJET.md`.

---

## 3. Modules, rôles et dépendances

### 3.1 Imports par module

Tous les modules utilisent `from __future__ import annotations`. Les imports externes
sont limités aux bibliothèques classiques de vision/ML (aucun réseau de neurones, aucun
modèle pré-entraîné) :

| Module | Imports internes | Imports externes principaux | Rôle |
| --- | --- | --- | --- |
| `config.py` | — | `pathlib` | Chemins, ROI, seuils, classes, commandes, hyperparamètres M1–M4, helpers de chemins de modèles |
| `preprocessing.py` | `config` | `cv2`, `numpy`, `os` | Caméra, ROI 300×300, niveaux de gris, flou, différence de fond, seuillage, morphologie, plus grand contour, coupe avant-bras, silhouette 64×64, contrôle qualité, rendu des étapes |
| `features.py` | `config` | `cv2`, `numpy`, `matplotlib`, `skimage.feature.hog` | Découverte du dataset, validation silhouettes, pixels 4096, HOG 1764, empreinte SHA-256, matrices, cache, visualisations HOG |
| `ui.py` | `config` | `cv2`, `numpy`, `unicodedata` | Translittération ASCII, panneaux texte, sauvegarde PNG unique |
| `collect_data.py` | `config`, `preprocessing`, `features`, `ui` | `cv2`, `numpy`, `argparse`, `hashlib`, `re`, etc. | Sessions de collecte, contrôle qualité/near-duplicates, validation du dataset, CLI interactive et `--check` |
| `train.py` | `config`, `features` | `joblib`, `numpy`, `sklearn` (`KNeighborsClassifier`, `SVC`) | Séparation stricte par participant, entraînement M1–M4, métadonnées, modèle final M4, chargement/prédiction, cache par empreinte, CLI |
| `evaluate.py` | `config`, `features`, `train` | `numpy`, `matplotlib`, `sklearn.metrics`, `csv`, `json` | Évaluation des 4 modèles sur `participant_03`, métriques, matrices, figures, exemples d'erreurs, synthèse, CLI |
| `app.py` | `config`, `preprocessing`, `train`, `ui` | `cv2`, `numpy`, `argparse`, `collections`, `dataclasses` | `GestureStabilizer`, `GestureCommander`, `RealtimeRecognizer`, `FpsMeter`, panneaux, tableau de bord, boucle webcam, CLI |
| `renome.py` | — | `pathlib`, `hashlib`, `csv`, `collections` | Script historique de détection de doublons/renommage (hors pipeline) |

### 3.2 Points d'entrée CLI

| Script | Options principales |
| --- | --- |
| `collect_data.py` | `--dataset`, `--participant`, `--gesture`, `--session`, `--camera`, `--check` |
| `features.py` | `--dataset`, `--output-dir`, `--figures-dir`, `--screenshots-dir`, `--skip-viz` |
| `train.py` | `--dataset`, `--features-dir`, `--models-dir`, `--rebuild-features` |
| `evaluate.py` | `--models-dir`, `--dataset`, `--output-dir` |
| `app.py` | `--camera`, `--model`, `--metadata` |

Les sorties par défaut pointent sur les dossiers réels (`dataset/`, `models/`, `results/`,
`screenshots/`) : les tests et validations non destructives devront utiliser des
répertoires temporaires ou des options explicites.

---

## 4. Environnement et versions

### 4.1 Interpréteur et outils

- `python --version` : **Python 3.11.8** (pyenv-win,
  `C:\Users\ahmad\.pyenv\pyenv-win\versions\3.11.8\python.exe`).
- `py -0p` liste aussi Python 3.10 (installation locale) et un Python 3.11.8 géré par
  `uv` ; le `python` du PATH est bien 3.11.8.
- `poetry --version` : **Poetry 2.5.3** (installé globalement).
- `git` : présent, mais le dossier n'est pas un dépôt Git.
- `pip` : 24.0 dans l'environnement Python 3.11.8.

### 4.2 Bibliothèques principales (environnement courant)

| Bibliothèque | Version installée | `Requires-Python` déclaré |
| --- | --- | --- |
| `opencv-python` | 5.1.0.95 | >=3.6 |
| `numpy` | 2.4.6 | >=3.11 |
| `scikit-image` | 0.26.0 | >=3.11 |
| `scikit-learn` | 1.9.1 | >=3.11 |
| `matplotlib` | 3.11.2 | >=3.11 |
| `joblib` | 1.6.0 | >=3.10 |
| `scipy` | 1.17.1 | >=3.11 |
| `Pillow` | 13.0.0 | >=3.11 |

Ces versions correspondent à celles du rapport et de `requirements.txt`. Les métadonnées
des modèles indiquent `sklearn_version: 1.9.1`.

### 4.3 Outils de développement

Présents dans l'environnement courant : `pytest==9.2.0`, `python-docx==1.2.0`.
Absents (à installer via Poetry) : `pytest-cov`, `pytest-mock`, `ruff`, `poethepoet`,
`python-dotenv`, `comet-ml`, `opik`.

Versions disponibles vérifiées sur PyPI au moment de l'audit (candidates pour le lock) :
`pytest-cov 7.1.0`, `pytest-mock 3.17.0`, `ruff 0.17.8`, `poethepoet 0.49.0`,
`python-dotenv 1.2.4`, `comet-ml 3.59.1`, `opik 2.5.15`.

> Contrainte de compatibilité : les versions principales (`numpy`, `scikit-learn`,
> `scikit-image`, `matplotlib`) exigent Python >= 3.11. Le projet doit donc cibler
> Python 3.11 (validé : 3.11.8) et non « Python 3.10 ou plus récent » comme l'indique
> actuellement le README.

---

## 5. Tests existants

### 5.1 Inventaire et résultats

Commande exécutée : `python -m pytest -q` → **130 passed** (dernière exécution constatée :
28,74 s ; durée variable selon la charge machine).

| Fichier | Tests collectés | Fonctions de test | Thèmes couverts |
| --- | ---: | ---: | --- |
| `tests/conftest.py` | — | — | Fabriques synthétiques ROI/frames/silhouettes + mini-dataset temporaire |
| `tests/test_preprocessing.py` | 27 | 27 | ROI, flou, calibration, différence, seuillage, morphologie, contour, normalisation, pipeline, contrôle qualité, rendu, erreurs caméra |
| `tests/test_features.py` | 16 | 16 | Pixels 4096, HOG 1764, dispatch, validation, découverte dataset, alignement, cache, empreinte, visualisations, CLI |
| `tests/test_train.py` | 10 | 10 | Séparation stricte, specs M1–M4, entraînement, métadonnées, modèle final, indépendance au test, chargement, cache, CLI |
| `tests/test_evaluate.py` | 15 | 11 | Livrables, recalcul indépendant des métriques, protocole, déterminisme, rejets, erreurs/exemples, graphiques, CLI |
| `tests/test_app.py` | 22 | 22 | Stabilisateur 5/3, commandes uniques/réarmement, absence de main, FPS, panneaux, tableau de bord, CLI |
| `tests/test_collect_data.py` | 36 | 17 | Sessions, IoU/quasi-doublons, refus qualité, reprise, validation dataset, prompts, panneaux, CLI |
| `tests/test_ui.py` | 4 | 4 | Translittération ASCII, panneaux texte, captures PNG uniques |
| **Total** | **130** | **107** | |

### 5.2 Caractéristiques de la suite actuelle

- Les tests sont **plats** dans `tests/` et importent les fabriques via
  `from conftest import ...` (nécessite que `tests/` soit importable ou que les imports
  soient adaptés si les fichiers sont déplacés).
- `tests/conftest.py` ajoute déjà la racine du projet à `sys.path` et fournit :
  `make_empty_roi`, `make_hand_roi`, `make_frame_with_roi`, `synthetic_silhouette`,
  `write_synthetic_dataset`, fixtures `empty_roi`, `calibrated_background`,
  `synthetic_dataset`.
- Les tests utilisent `tmp_path` et des données synthétiques ; aucun test n'écrit dans
  `dataset/`, `models/` ou `results/` réels (vérification par recherche des chemins réels).
- Aucune configuration Pytest (`pytest.ini`/`pyproject`) : pas de marqueurs, pas de
  `testpaths`, pas de couverture.
- Aucun test ne charge les **modèles réels de production** pour vérifier leur existence,
  leur compatibilité ou la finitude de leurs sorties (les tests modèles recréent de petits
  modèles temporaires).
- Aucun test de performance/benchmark informatif, aucun test fonctionnel séparé de
  l'application, aucun test d'acceptation, aucun test webcam optionnel.
- Les tests existants couvrent déjà largement la logique métier ; l'industrialisation
  devra les **réorganiser sans les dupliquer** et ajouter uniquement les manques.

---

## 6. Configuration, secrets et gouvernance

### 6.1 `requirements.txt`

Contenu : `opencv-python==5.1.0.95`, `numpy==2.4.6`, `matplotlib==3.11.2`,
`scikit-image==0.26.0`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pytest==9.2.0`,
`python-docx==1.2.0`. Toutes les versions principales sont épinglées. Le commentaire
indique « Projet testé avec Python 3.11.8 (Windows 11, PowerShell) » (la machine d'audit
est Windows 10 10.0.19045).

### 6.2 `.gitignore` actuel

Ignore : `.venv/`, `venv/`, `env/`, `ENV/`, caches Python/outils, `.coverage`, `htmlcov/`,
`*.egg-info/`, images du dataset (`dataset/participant_*/`, `dataset/**/*.png|jpg|jpeg`
avec exceptions README/.gitkeep), modèles `.joblib`/`.pkl` (sauf README/.gitkeep),
`results/features/*.npy|npz`, fichiers temporaires/logs, fichiers système/éditeurs.

Manques à combler : secrets `.env` et variantes (`.env.*` sauf `.env.example`),
`coverage.xml`, `.coverage.*`, répertoires locaux de suivi (ex. `.comet_offline/`,
`.opik/`), éventuels rapports/caches de tests, sans supprimer les règles protégeant
dataset/modèles ni déplacer les artefacts existants.

### 6.3 Secrets

- Aucun fichier `.env` présent à la racine (vérifié).
- Aucune clé API ou secret trouvé dans les fichiers de configuration, scripts ou
  documentation inspectés.
- Les variables Comet/Opik ne sont pas encore utilisées.

### 6.4 CI et versionnement

- Aucun dossier `.github/` ni workflow CI.
- Aucun dossier `.git/` : le projet n'est pas initialisé comme dépôt Git local. Le
  workflow CI pourra être créé et validé syntaxiquement, mais son exécution réelle
  nécessitera un dépôt GitHub.

---

## 7. Documentation existante

- `README.md` racine : très détaillé (architecture, webcam, collecte, features,
  entraînement, évaluation, application, dataset, modèles, tests, dépannage) mais :
  - l'encadré « État du dépôt » affirme que dataset, modèles, métriques, captures et
    tests physiques restent à produire, alors que dataset/modèles/métriques/captures
    existent déjà (rapport final compilé le 23 décembre 2026) ;
  - l'installation utilise `venv` + `pip install -r requirements.txt` et non Poetry ;
  - les prérequis annoncent Python 3.10+ alors que les dépendances exigent >=3.11 ;
  - la section tests mentionne des comptes par fichier inexacts (`test_evaluate.py` 15,
    `test_collect_data.py` 36, etc.) et ne mentionne ni catégories, ni couverture, ni
    outils de qualité ;
  - le rapport de référence pointe encore `reports/rapport_technique.md/.docx` et non
    `reports/technical_report/main.pdf` ;
  - aucune mention de Comet ML, Opik, Ruff, Poethepoet, CI ou `docs/development/`.
- `dataset/README.md` : décrit correctement l'arborescence et la confidentialité, mais
  indique que le dossier est vide par défaut (état historique).
- `models/README.md` et `results/metrics/evaluation_summary.md` : documents historiques
  à ne pas modifier dans le cadre de cette mission (sauf ajout de documentation dédiée).
- `reports/technical_report/AUDIT_PROJET.md` et `reports/technical_report/README.md` :
  audit et mode de compilation du rapport final, cohérents avec les artefacts réels.
- Aucun dossier `docs/development/` avant cet audit.

---

## 8. Écarts par rapport à la cible d'industrialisation

| Domaine | État initial constaté | Cible |
| --- | --- | --- |
| Gestion des dépendances | `requirements.txt` uniquement | `pyproject.toml` complet + `poetry.lock` + environnement Poetry Python 3.11 |
| Tests | 7 fichiers plats, 130 tests, pas de config | Organisation `tests/unit`, `integration`, `models`, `functional`, `performance`, `acceptance`, webcam optionnel, sans duplication |
| Couverture | absente | `pytest-cov` terminal/HTML/XML, exclusions justifiées |
| Qualité de code | aucune config ni outil lint | Ruff (E/F/I/UP/B/SIM) + format, `check` et `format-check` verts |
| Tâches projet | commandes manuelles | Poethepoet : lint, format, tests par catégorie, coverage, train/evaluate/app/collect, check |
| Suivi d'expériences | absent | Module `tracking/` découplé Comet ML + Opik, optionnel, sans clé, robuste aux erreurs réseau, sans bloquer le temps réel |
| Secrets | pas de `.env.example`, `.gitignore` incomplet | `.env.example` sans secret, `.gitignore` durci |
| CI | absente | `.github/workflows/ci.yml` sans webcam/clés/dataset lourd/réentraînement |
| Documentation dev | absente | `docs/development/` (SETUP, TESTING, CODE_QUALITY, EXPERIMENT_TRACKING, DEVELOPMENT_WORKFLOW, FINAL_VALIDATION) + README mis à jour |
| Validation | pytest seul vérifié | Validations réelles Poetry, Ruff, Pytest/couverture, Poe, tracking sans clés, CI |

---

## 9. Contraintes de préservation pour la suite

1. **Ne jamais modifier** `dataset/`, `models/`, `results/`, `screenshots/` ni
   `reports/technical_report/main.pdf` (et sources LaTeX associées) pendant
   l'industrialisation ; toute validation doit utiliser des répertoires temporaires ou
   des lectures seules.
2. **Ne pas réentraîner** les modèles de production ni recalculer les métriques réelles.
3. **Ne pas changer la logique de reconnaissance** (prétraitement, features, modèles,
   stabilisation, commandes, mapping des gestes).
4. Les modifications de code métier doivent rester minimales, additives et testées ; le
   suivi Comet/Opik doit être strictement optionnel et ne jamais faire échouer le pipeline
   en l'absence de clé, de SDK ou de réseau.
5. Aucun secret dans Git ; `.env` ignoré, `.env.example` documentaire uniquement.
6. Les tests doivent rester rapides et non destructifs ; les tests webcam doivent être
   séparés et ignorés par défaut.
7. Le rapport technique `reports/technical_report/main.pdf` demeure la source de vérité
   scientifique ; la documentation de développement ne doit pas contredire ses chiffres.

---

## 10. Commandes de contrôle exécutées lors de l'audit

```powershell
python --version                          # Python 3.11.8
poetry --version                          # Poetry (version 2.5.3)
python -m pytest -q                       # 130 passed
python -m pytest --collect-only -q        # 130 tests collectés (répartition par fichier)
python -m pip list --format=freeze        # versions principales vérifiées
git rev-parse --is-inside-work-tree       # échec : pas de dépôt Git
```

Contrôles complémentaires : inventaire des fichiers et tailles, analyse AST des imports
et fonctions des 9 modules racine et des 8 fichiers de tests, extraction des options CLI,
lecture de `config.py`, `train.py`, `evaluate.py`, `requirements.txt`, `.gitignore`,
`README.md`, `dataset/README.md`, `models/*.json`, `results/features/feature_metadata.json`
et `results/metrics/evaluation_metrics.json`, calcul SHA-256 des fichiers clés.
