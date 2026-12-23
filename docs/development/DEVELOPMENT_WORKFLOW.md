# Workflow de développement, gouvernance et CI

Ce document décrit le cycle de développement attendu, les règles de
préservation des artefacts scientifiques et le fonctionnement de la CI.

---

## 1. État du versionnement

- Le dépôt Git local est initialisé sur la branche `main` avec un commit
  initial. Aucun dépôt distant n'est configuré et la CI n'a pas encore été
  exécutée sur GitHub.
- Le fichier `.gitignore` est durci : secrets `.env`, environnements virtuels,
  caches, `.coverage*`, `coverage.xml`, `htmlcov/`, dossiers locaux de suivi
  (`.cometml-runs/`, `.comet_offline/`, `comet-runs/`, `.opik/`), images du
  dataset, modèles `.joblib`/`.pkl`, sorties de compilation LaTeX et fichiers
  temporaires Office.
- Les règles existantes protégeant `dataset/`, `models/` et les captures n'ont
  pas été supprimées ; aucun fichier n'a été déplacé ou supprimé pour
  « nettoyer » le dépôt.
- Le workflow `.github/workflows/ci.yml` est prêt pour un dépôt GitHub et sa
  syntaxe YAML a été validée localement ; il sera déclenché après ajout d'un
  dépôt distant et `git push`.

---

## 2. Boucle de développement locale

```powershell
# 1. Installer / synchroniser l'environnement
poetry install --no-interaction

# 2. Développer et formater
poetry run poe format

# 3. Contrôles rapides avant commit
poetry run poe check

# 4. Suite complète (inclut performance et acceptation)
poetry run poe test

# 5. Couverture complète (terminal + HTML + XML)
poetry run poe coverage-html
```

Détail des commandes :

| Étape | Commande | Contenu |
| --- | --- | --- |
| Format | `poe format` / `poe format-check` | Ruff formatter |
| Lint | `poe lint` | `ruff check .` |
| Contrôle rapide | `poe check` | lint + format-check + unit + integration + models |
| Tests ciblés | `poe test-unit`, `test-integration`, `test-models`, `test-functional`, `test-performance`, `test-acceptance`, `test-webcam` | catégories séparées |
| Suite complète | `poe test` ou `poe test-all` | `poe test` inclut webcam (ignoré par défaut) et acceptation/performance |
| Couverture | `poe coverage`, `poe coverage-html` | terminal, puis HTML (`htmlcov/`) et XML (`coverage.xml`) |
| Pipeline | `poe collect`, `poe train`, `poe evaluate`, `poe app` | scripts réels (attention aux chemins par défaut) |

Voir [`TESTING.md`](TESTING.md) et [`CODE_QUALITY.md`](CODE_QUALITY.md) pour les
détails.

---

## 3. Règles de préservation des artefacts scientifiques

Les éléments suivants constituent le socle scientifique et documentaire du
projet :

- `dataset/` : 750 silhouettes réelles ;
- `models/` : modèles M1–M4, `final_model` et métadonnées JSON ;
- `results/` : caractéristiques, métriques, matrices de confusion, figures ;
- `screenshots/` : captures réelles ;
- `reports/technical_report/main.pdf` et ses sources LaTeX (rapport technique
  final, **source de vérité scientifique**).

Règles :

1. **Ne pas modifier** ces dossiers lors des développements d'outillage, de tests
   ou de documentation.
2. **Ne pas réentraîner** les modèles de production sans décision explicite ni
   régénérer les métriques réelles par simple commodité.
3. **Ne pas changer la logique de reconnaissance** (prétraitement, features,
   mapping gestes → commandes, stabilisation, modèles) sans demande explicite et
   validation scientifique dédiée.
4. Pour toute vérification d'entraînement, d'évaluation ou de collecte, utiliser
   des **répertoires temporaires** et des options explicites.

Exemple de vérification non destructive de la chaîne CLI (utilisée lors de la
validation finale) :

```powershell
$tmp = "C:\Users\ahmad\AppData\Local\Temp\opencode\hg_validation"
# Créer un mini-dataset synthétique dans $tmp (30 images) via les fabriques de tests
$env:COMET_DISABLED = "true"
$env:OPIK_DISABLED = "true"

poetry run python train.py --dataset "$tmp\dataset" --features-dir "$tmp\features" --models-dir "$tmp\models"
poetry run python evaluate.py --models-dir "$tmp\models" --dataset "$tmp\dataset" --output-dir "$tmp\results"
poetry run python app.py --help
```

Les tests `tests/models` et `tests/performance` (inférence finale) ouvrent les
modèles de production en lecture seule ; `tests/acceptance` travaille
exclusivement dans `tmp_path`.

---

## 4. Gestion des dépendances

Poetry est l'unique gestionnaire officiel :

```powershell
poetry add <paquet>                # dépendance principale
poetry add --group dev <paquet>    # outil de développement
poetry lock
poetry install --no-interaction
poetry run poe check
```

- `pyproject.toml` et `poetry.lock` doivent être versionnés ensemble ;
- ne jamais éditer `poetry.lock` à la main ;
- `python-docx` reste dans le groupe `dev` pour le générateur historique
  `tools/generer_rapport.py` ;
- les versions principales sont épinglées exactement pour reprendre les
  résultats scientifiques ;
- `requirements.txt` est conservé comme trace historique et n'est pas utilisé
  par l'installation Poetry.

---

## 5. Secrets et configuration locale

- Ne jamais committer `.env`, une clé API, un token ou un secret.
- `.env` est ignoré par Git ; `.env.example` documente les variables sans
  secret et désactive Comet/Opik par défaut.
- Les tests suppriment les clés et désactivent les SDK externes
  automatiquement.
- Comet ML et Opik ne sont jamais requis pour installer, tester ou exécuter le
  pipeline. Voir [`EXPERIMENT_TRACKING.md`](EXPERIMENT_TRACKING.md).

---

## 6. Intégration continue GitHub Actions

Fichier : `.github/workflows/ci.yml`  
Déclencheurs : `push` sur `main`/`master`, `pull_request`, `workflow_dispatch`  
Job unique : `quality-and-tests` sur `ubuntu-latest`, Python 3.11, timeout 25
minutes, permissions `contents: read`.

### Étapes

1. `actions/checkout@v4` ;
2. `actions/setup-python@v5` avec Python `3.11` ;
3. installation des bibliothèques système OpenCV (`libgl1`, `libglib2.0-0`) ;
4. installation de Poetry `2.5.3` ;
5. `poetry config virtualenvs.in-project true`, `poetry check`,
   `poetry check --lock` ;
6. `poetry install --no-interaction` depuis `poetry.lock` ;
7. `poetry env info` et `poetry run python --version` ;
8. `poetry run ruff check .` et `poetry run ruff format --check .` ;
9. `poetry run pytest tests/unit tests/integration tests/functional tests/models --cov --cov-report=term-missing --cov-report=xml` ;
10. publication de `coverage.xml` via `actions/upload-artifact@v4` (même en
    cas d'échec, si le fichier existe).

### Variables d'environnement du job

```yaml
COMET_DISABLED: "true"
OPIK_DISABLED: "true"
HAND_GESTURE_RUN_WEBCAM: "0"
MPLBACKEND: "Agg"
PYTHONUTF8: "1"
```

### Garanties

- **Aucune webcam**, aucune fenêtre graphique, aucun protocole manuel ;
- **aucun secret** ni clé Comet/Opik ;
- **aucun téléchargement du dataset complet** ni réentraînement ;
- les modèles réels ne sont pas versionnés (`models/*.joblib` ignorés) : les
  tests `tests/models` sont alors **ignorés proprement** avec un message
  explicite, sans faire échouer la CI ;
- les tests de performance, d'acceptation et webcam ne sont pas exécutés en CI
  (les benchmarks ne doivent pas être bloquants ; l'acceptation complète reste
  disponible localement avec `poe test`).

### Équivalent local de la CI

```powershell
poetry check
poetry check --lock
poetry install --no-interaction
poetry env info
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest tests/unit tests/integration tests/functional tests/models `
  --cov --cov-report=term-missing --cov-report=xml
```

Résultat mesuré le 23 décembre 2026 : **175 passed**, couverture **88 %**,
`All checks passed!`, `41 files already formatted` (33 fichiers Python et
8 fichiers Markdown).

---

## 7. Checklist avant livraison / pull request

- [ ] `poetry check` et `poetry check --lock` réussissent ;
- [ ] `poe lint` et `poe format-check` réussissent ;
- [ ] `poe test` réussit (ou `poe check` + tests ciblés) ;
- [ ] aucun fichier de `dataset/`, `models/`, `results/`, `screenshots/` ou du
      rapport final n'a été modifié sans demande explicite ;
- [ ] aucun secret dans les fichiers modifiés ; `.env` absent du diff ;
- [ ] les nouveaux tests sont isolés (`tmp_path`, aucun réseau) et marqués ;
- [ ] `README.md` et `docs/development/` restent cohérents avec le code ;
- [ ] les chiffres scientifiques cités restent ceux du rapport
      `reports/technical_report/main.pdf` et des artefacts réels.

---

## 8. Documentation

| Document | Contenu |
| --- | --- |
| `docs/development/INITIAL_AUDIT.md` | Audit initial avant industrialisation |
| `docs/development/SETUP.md` | Installation Poetry et environnement |
| `docs/development/TESTING.md` | Tests, couverture, webcam optionnelle |
| `docs/development/CODE_QUALITY.md` | Ruff, Poethepoet, tâches |
| `docs/development/EXPERIMENT_TRACKING.md` | Comet ML et Opik optionnels |
| `docs/development/DEVELOPMENT_WORKFLOW.md` | Ce document |
| `docs/development/FINAL_VALIDATION.md` | Validation finale réelle et problèmes résiduels |
| `README.md` | Documentation utilisateur et vue d'ensemble du projet |
| `reports/technical_report/main.pdf` | Rapport technique final (source de vérité scientifique) |
