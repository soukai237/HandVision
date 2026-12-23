# Qualité de code et tâches projet

**Linter et formateur** : Ruff 0.17.8  
**Ordonnanceur de tâches** : Poethepoet 0.49.0  
**Derniers contrôles validés** : `ruff check .` → `All checks passed!` ; `ruff format --check .` → `41 files already formatted` ; `poe check` → code de sortie `0`

---

## 1. Configuration Ruff

La configuration est centralisée dans `pyproject.toml` :

```toml
[tool.ruff]
target-version = "py311"
line-length = 120
extend-exclude = [
    ".venv", "venv", "env", "ENV", "dataset", "models", "results",
    "screenshots", "reports", "htmlcov", ".pytest_cache", ".ruff_cache",
    "__pycache__",
]

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]
```

| Règle | Origine | Objet |
| --- | --- | --- |
| `E` | pycodestyle | Style et erreurs de format (longueur, espaces, etc.) |
| `F` | pyflakes | Imports/variables inutilisés, erreurs logiques |
| `I` | isort | Tri et regroupement des imports |
| `UP` | pyupgrade | Syntaxe Python 3.11 moderne (`collections.abc`, `datetime.UTC`, etc.) |
| `B` | flake8-bugbear | Pièges courants (mutable par défaut, `zip` sans `strict`, etc.) |
| `SIM` | flake8-simplify | Simplifications de code |

Aucune règle n'est désactivée ni ignorée. Les exclusions couvrent uniquement les
environnements virtuels, les caches, les données binaires, les modèles, les
résultats, les captures, les rapports et les sources LaTeX :

- `dataset/`, `models/`, `results/`, `screenshots/`, `reports/` : artefacts de
  données, modèles, résultats et documentation scientifique à ne pas
  reformater ;
- `htmlcov/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/`, `.venv/`,
  `venv/`, `env/`, `ENV/` : sorties d'outils et environnements.

`renome.py` (script historique hors pipeline) et `tools/generer_rapport.py`
restent dans le périmètre Ruff et sont conformes.

Ruff 0.17.8 vérifie et formate aussi les blocs de code Markdown : les
**33 fichiers Python** du périmètre et les **8 fichiers Markdown**
(`README.md` et les 7 documents de `docs/development/`) sont contrôlés, soit
**41 fichiers** au total.

Les corrections automatiques sûres ont été appliquées avec
`ruff check . --fix` (imports modernes, `zip(..., strict=True)`, réécritures
`SIM` comme le sens des comparaisons dans les tests). Toute correction manuelle
a été revérifiée par la suite de tests ; le comportement métier n'a pas été
modifié.

---

## 2. Commandes de qualité

```powershell
poetry run ruff check .              # lint
poetry run ruff check . --fix        # corrections sûres automatiques
poetry run ruff format .             # formatage
poetry run ruff format --check .     # vérification sans écriture (CI)
```

Équivalents Poethepoet :

```powershell
poetry run poe lint
poetry run poe format
poetry run poe format-check
```

### Résultats réels

| Commande | Résultat | Code de sortie |
| --- | --- | ---: |
| `poetry run ruff check .` | `All checks passed!` | 0 |
| `poetry run ruff format --check .` | `41 files already formatted` (33 Python + 8 Markdown) | 0 |
| `poetry run poe lint` | `All checks passed!` | 0 |
| `poetry run poe format-check` (via `poe check`) | `41 files already formatted` | 0 |

---

## 3. Tâches Poethepoet

Toutes les tâches sont définies dans `[tool.poe.tasks]` de `pyproject.toml` et
appellent les vrais points d'entrée du projet (aucune logique dupliquée).

| Tâche | Commande exécutée | Usage |
| --- | --- | --- |
| `lint` | `ruff check .` | Lint |
| `format` | `ruff format .` | Formatage |
| `format-check` | `ruff format --check .` | Contrôle de formatage |
| `test` | `pytest` | Suite complète (webcam ignorée par défaut) |
| `test-unit` | `pytest tests/unit` | Tests unitaires (83) |
| `test-integration` | `pytest tests/integration` | Tests d'intégration (61) |
| `test-models` | `pytest tests/models` | Modèles réels (9, skip propre si absents) |
| `test-functional` | `pytest tests/functional` | Tests fonctionnels (22) |
| `test-performance` | `pytest tests/performance` | Benchmarks informatifs (3) |
| `test-acceptance` | `pytest tests/acceptance` | Test d'acceptation (1) |
| `test-webcam` | `pytest tests/webcam` | Test webcam manuel (ignoré par défaut) |
| `test-all` | `test-unit`, `test-integration`, `test-models`, `test-functional`, `test-performance`, `test-acceptance` | Tous les tests automatisés sans webcam |
| `coverage` | `pytest --cov --cov-report=term-missing` | Couverture terminal |
| `coverage-html` | `pytest --cov --cov-report=term-missing --cov-report=html --cov-report=xml` | Couverture terminal + HTML + XML |
| `train` | `python train.py` | Entraînement M1–M4 + modèle final |
| `evaluate` | `python evaluate.py` | Évaluation comparative |
| `app` | `python app.py` | Application temps réel |
| `collect` | `python collect_data.py` | Collecte webcam |
| `check` | `lint`, `format-check`, `test-unit`, `test-integration`, `test-models` | Contrôle rapide avant commit/CI |

> Les tâches `train`, `evaluate`, `app` et `collect` appellent les scripts avec
> leurs chemins par défaut : elles écrivent dans les artefacts de production.
> Pour une vérification non destructive, utiliser les scripts avec des options
> de répertoires temporaires (voir
> [`DEVELOPMENT_WORKFLOW.md`](DEVELOPMENT_WORKFLOW.md)).

### Vérifications réelles des tâches

| Commande | Résultat observé |
| --- | --- |
| `poetry run poe --help` | Liste les 19 tâches configurées |
| `poetry run poe lint` | `All checks passed!`, code `0` |
| `poetry run poe check` | code `0` : Ruff, format, **83 + 61 + 9 = 153 tests réussis** |
| `poetry run poe test` | code `0` : **179 passed, 1 skipped** |

`poe check` n'exécute ni `tests/performance`, ni `tests/acceptance`, ni
`tests/webcam` afin de rester rapide ; la CI exécute en plus
`tests/functional`, et la validation complète utilise `poe test` ou
`poe test-all`.

---

## 4. Intégration continue

Le workflow `.github/workflows/ci.yml` applique les mêmes outils sur
`ubuntu-latest` avec Python 3.11 et Poetry 2.5.3 :

1. `poetry check` et `poetry check --lock` ;
2. `poetry install --no-interaction` depuis `poetry.lock` ;
3. `ruff check .` et `ruff format --check .` ;
4. `pytest tests/unit tests/integration tests/functional tests/models --cov --cov-report=term-missing --cov-report=xml` ;
5. publication de `coverage.xml` comme artefact.

La CI ne demande ni webcam, ni clé Comet/Opik, ni téléchargement du dataset, ni
réentraînement. Les tests `models` sont ignorés proprement si les modèles réels
ne sont pas présents dans le checkout. Voir
[`DEVELOPMENT_WORKFLOW.md`](DEVELOPMENT_WORKFLOW.md) pour le détail et
[`FINAL_VALIDATION.md`](FINAL_VALIDATION.md) pour l'état de validation.
