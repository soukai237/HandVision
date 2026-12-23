# Installation et environnement de développement

**Projet** : reconnaissance de gestes de la main en temps réel (ENIAD Berkane)  
**Gestionnaire officiel des dépendances** : Poetry (`pyproject.toml` + `poetry.lock`)  
**Python cible** : `>=3.11,<3.12` (version validée : **3.11.8**)

> Ce guide décrit l'installation reproductible de l'environnement de
> développement et de test. Le pipeline scientifique, le dataset, les modèles
> entraînés et le rapport technique ne nécessitent pas Comet ML ni Opik : ces
> services sont strictement optionnels (voir
> [`EXPERIMENT_TRACKING.md`](EXPERIMENT_TRACKING.md)).

---

## 1. Prérequis

| Outil / ressource | Version / rôle |
| --- | --- |
| Python | **3.11** (`>=3.11,<3.12`) ; validé avec 3.11.8 |
| Poetry | **2.5.3** (version utilisée en local et en CI) |
| Git | Optionnel pour l'installation ; nécessaire pour le dépôt et la CI |
| Webcam + affichage | Uniquement pour `collect_data.py`, `app.py` et le test webcam optionnel |
| Clés Comet ML / Opik | **Aucune** pour installer, tester ou exécuter le pipeline |

Le projet n'utilise ni deep learning, ni modèle pré-entraîné, ni détecteur
externe. Les dépendances principales sont épinglées à des versions précises.

---

## 2. Installation avec Poetry

Depuis la racine du projet :

```powershell
poetry --version
poetry check
poetry lock
poetry install --no-interaction
poetry env info
```

Comportement attendu :

- `poetry check` affiche `All set!` ;
- `poetry lock` vérifie ou complète `poetry.lock` sans modifier les versions
  déjà verrouillées (utiliser `poetry lock` seul ; ne pas régénérer le lock sans
  raison) ;
- `poetry install --no-interaction` installe les dépendances principales et le
  groupe `dev` depuis `poetry.lock` dans l'environnement virtuel Poetry ;
- `poetry env info` indique un environnement **Python 3.11.8**, `Valid: True`.

Si plusieurs versions de Python sont installées et que Poetry choisit une
mauvaise version :

```powershell
poetry env use 3.11
poetry install --no-interaction
```

Sous Linux / macOS, remplacer `3.11` par le chemin ou l'alias de l'interpréteur
3.11 souhaité (par exemple `python3.11`).

### Vérifier l'environnement

```powershell
poetry run python --version
poetry show --top-level
poetry run ruff --version
poetry run pytest --version
poetry run poe --help
```

Contrôle rapide non intrusif :

```powershell
poetry run poe check
```

`poe check` enchaîne `ruff check .`, `ruff format --check .`, les tests
unitaires, d'intégration et des modèles réels (ces derniers sont ignorés avec un
message explicite si les artefacts de production sont absents).

---

## 3. Dépendances déclarées

### Dépendances principales (`[project].dependencies`)

| Paquet | Version |
| --- | --- |
| `opencv-python` | `5.1.0.95` |
| `numpy` | `2.4.6` |
| `matplotlib` | `3.11.2` |
| `scikit-image` | `0.26.0` |
| `scikit-learn` | `1.9.1` |
| `joblib` | `1.6.0` |

### Groupe de développement (`[tool.poetry.group.dev.dependencies]`)

| Paquet | Version | Usage |
| --- | --- | --- |
| `pytest` | `9.2.0` | Exécution des tests |
| `pytest-cov` | `7.1.0` | Couverture terminal / HTML / XML |
| `pytest-mock` | `3.17.0` | Mocks (notamment erreurs et SDK externes) |
| `ruff` | `0.17.8` | Lint et formatage |
| `poethepoet` | `0.49.0` | Tâches projet (`poe ...`) |
| `python-dotenv` | `1.2.4` | Lecture optionnelle du fichier `.env` |
| `comet-ml` | `3.59.1` | SDK Comet ML (import paresseux, optionnel) |
| `opik` | `2.5.15` | SDK Opik (import paresseux, optionnel) |
| `python-docx` | `1.2.0` | Générateur historique du rapport `.docx` |

Le fichier `requirements.txt` est conservé comme trace historique ; **Poetry est
la source de vérité** pour l'installation et la reproductibilité. Toute
modification de dépendance doit passer par `pyproject.toml` puis
`poetry lock`, et les deux fichiers doivent être versionnés ensemble.

### Structure de `pyproject.toml`

- `[project]` : métadonnées, contrainte Python `>=3.11,<3.12`, dépendances
  principales épinglées ;
- `[build-system]` : `poetry-core>=2.0.0`, backend
  `poetry.core.masonry.api` ;
- `[tool.poetry]` : `package-mode = false` (application, pas bibliothèque
  publiée) ;
- `[tool.poetry.group.dev.dependencies]` : outils de développement ;
- `[tool.pytest.ini_options]`, `[tool.coverage.*]`, `[tool.ruff*]` et
  `[tool.poe.tasks]` : configuration unifiée des tests, de la couverture, de la
  qualité et des tâches (voir [`TESTING.md`](TESTING.md) et
  [`CODE_QUALITY.md`](CODE_QUALITY.md)).

---

## 4. Configuration locale et secrets

Le fichier `.env` est **ignoré par Git** (`.env`, `.env.*`, avec exception
`.env.example`). Pour configurer un suivi optionnel :

```powershell
Copy-Item .env.example .env
```

Ne jamais écrire de clé API dans un fichier versionné, un test, une capture ou
un rapport. Par défaut, le fichier d'exemple contient :

```dotenv
COMET_PROJECT_NAME=hand-gesture-recognition
COMET_DISABLED=true
OPIK_PROJECT_NAME=hand-gesture-recognition
OPIK_DISABLED=true
```

Avec ces valeurs (ou sans fichier `.env`), Comet ML et Opik sont désactivés,
aucun client réseau n'est initialisé et le pipeline fonctionne normalement. Le
détail des variables et des modes est dans
[`EXPERIMENT_TRACKING.md`](EXPERIMENT_TRACKING.md).

---

## 5. Exécution locale des scripts

Toujours passer par l'environnement Poetry (ou `poe run` / `poe <tâche>`) pour
garantir les bonnes versions :

```powershell
poetry run python collect_data.py --check
poetry run python collect_data.py
poetry run python features.py --skip-viz
poetry run python train.py
poetry run python evaluate.py
poetry run python app.py
```

Les tâches Poethepoet équivalentes sont disponibles pour les commandes
principales :

```powershell
poetry run poe train
poetry run poe evaluate
poetry run poe app
poetry run poe collect
```

> **Attention aux artefacts de production.** Les commandes sans option
> écrasent par défaut `dataset/`, `models/`, `results/` ou `screenshots/`.
> Pour une vérification non destructive, utiliser des répertoires temporaires
> explicites (`--dataset`, `--features-dir`, `--models-dir`, `--output-dir`) ou
> consulter [`DEVELOPMENT_WORKFLOW.md`](DEVELOPMENT_WORKFLOW.md).

---

## 6. Affichage, webcam et environnements sans interface

- `app.py` et `collect_data.py` ouvrent des fenêtres OpenCV : ils nécessitent
  une session de bureau locale et une webcam.
- Les tests et les commandes d'entraînement/évaluation n'ouvrent aucune fenêtre
  et ne nécessitent pas de webcam.
- En environnement sans affichage (CI, serveur), définir :
  `MPLBACKEND=Agg`, `PYTHONUTF8=1`, `HAND_GESTURE_RUN_WEBCAM=0`,
  `COMET_DISABLED=true`, `OPIK_DISABLED=true`.
- Sous Windows, pour des accents corrects dans la console PowerShell :

  ```powershell
  $env:PYTHONIOENCODING = "utf-8"
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  ```

---

## 7. Dépannage

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| `current project's supported Python range` | Interpréteur hors 3.11 | `py --list` puis `poetry env use 3.11` |
| `poetry check --lock` échoue | `poetry.lock` désynchronisé | `poetry lock` puis relancer `poetry install` |
| `poetry run pytest: command not found` | Groupe `dev` non installé | `poetry install --no-interaction` |
| `ImportError: libGL.so.1` sous Linux | Bibliothèque système OpenCV absente | Installer `libgl1` et `libglib2.0-0` (la CI le fait) |
| Fenêtre OpenCV absente / erreur d'affichage | Terminal sans interface graphique | Exécuter dans une session de bureau locale |
| Message d'avertissement Comet/Opik | Réseau ou SDK indisponible | Sans gravité : le pipeline continue ; vérifier `.env` si le suivi était voulu |
| Avertissement `poetry` concernant le virtualenv | Environnement non créé ou désactivé | `poetry env info`, puis `poetry install` |

---

## 8. Références liées

- [`TESTING.md`](TESTING.md) — organisation des 180 tests, couverture, webcam
  optionnelle ;
- [`CODE_QUALITY.md`](CODE_QUALITY.md) — Ruff, Poethepoet et tâches projet ;
- [`EXPERIMENT_TRACKING.md`](EXPERIMENT_TRACKING.md) — Comet ML et Opik ;
- [`DEVELOPMENT_WORKFLOW.md`](DEVELOPMENT_WORKFLOW.md) — workflow Git/CI et
  préservation des artefacts ;
- [`FINAL_VALIDATION.md`](FINAL_VALIDATION.md) — résultats réels des
  validations.
