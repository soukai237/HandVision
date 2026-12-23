# Stratégie de tests et couverture

**Framework** : Pytest 9.2.0 (`pytest-cov` 7.1.0, `pytest-mock` 3.17.0)  
**Dernière exécution complète validée** : 23 décembre 2026 — **180 tests collectés : 179 réussis, 1 ignoré, 0 échec**  
**Couverture mesurée** : **88 %** (2 989 instructions, 360 manquées)

---

## 1. Organisation des tests

Les 130 tests historiques ont été déplacés par catégorie **sans duplication** et
50 tests ont été ajoutés pour couvrir la configuration, le suivi optionnel, les
modèles réels, les performances, l'acceptation et la webcam.

| Catégorie | Dossier | Marqueur | Tests | Rôle |
| --- | --- | --- | ---: | --- |
| Unitaire | `tests/unit/` | `unit` | 83 | Config, prétraitement, caractéristiques, UI, suivi (config, sanitisation, Comet, Opik) |
| Intégration | `tests/integration/` | `integration` | 61 | Entraînement, évaluation et collecte sur données synthétiques en répertoires temporaires |
| Modèles | `tests/models/` | `models` | 9 | Modèles réels `models/*.joblib` + `.json` en **lecture seule** (ignorés si absents) |
| Fonctionnel | `tests/functional/` | `functional` | 22 | Application : gestes → commandes, vote majoritaire, confirmation, déclenchement unique, reset, réarmement |
| Performance | `tests/performance/` | `performance` | 3 | Benchmarks informatifs (aucun seuil bloquant) |
| Acceptation | `tests/acceptance/` | `acceptance` | 1 | Chaîne complète synthétique : entraînement CLI → évaluation CLI → reconnaissance temps réel |
| Webcam | `tests/webcam/` | `webcam` | 1 | Protocole matériel manuel, **ignoré par défaut** |

### Détail par fichier

| Fichier | Tests | Origine |
| --- | ---: | --- |
| `tests/unit/test_preprocessing.py` | 27 | historique |
| `tests/unit/test_features.py` | 16 | historique |
| `tests/unit/test_ui.py` | 4 | historique |
| `tests/unit/test_config.py` | 5 | ajouté |
| `tests/unit/test_tracking_config.py` | 5 | ajouté |
| `tests/unit/test_tracking_core.py` | 7 | ajouté |
| `tests/unit/test_comet_tracker.py` | 8 | ajouté |
| `tests/unit/test_opik_tracker.py` | 11 | ajouté |
| `tests/integration/test_collect_data.py` | 36 | historique |
| `tests/integration/test_evaluate.py` | 15 | historique |
| `tests/integration/test_train.py` | 10 | historique |
| `tests/functional/test_app.py` | 22 | historique |
| `tests/models/test_trained_models.py` | 9 | ajouté |
| `tests/performance/test_performance.py` | 3 | ajouté |
| `tests/acceptance/test_acceptance.py` | 1 | ajouté |
| `tests/webcam/test_webcam_optional.py` | 1 | ajouté (ignoré par défaut) |
| **Total** | **180** | **130 historiques + 50 ajoutés** |

Le marqueur est déclaré au niveau de chaque module (`pytestmark`), ce qui
garantit la cohérence entre dossier et marqueur avec `--strict-markers`.

---

## 2. Commandes d'exécution

### Via Poethepoet

```powershell
poetry run poe test                # suite complète (webcam ignorée par défaut)
poetry run poe test-unit           # tests/unit
poetry run poe test-integration    # tests/integration
poetry run poe test-models         # tests/models (skip propre si modèles absents)
poetry run poe test-functional     # tests/functional
poetry run poe test-performance    # tests/performance
poetry run poe test-acceptance     # tests/acceptance
poetry run poe test-webcam         # tests/webcam (ignoré sauf variable dédiée)
poetry run poe test-all            # unit + integration + models + functional + performance + acceptance
```

### Via Pytest directement

```powershell
poetry run pytest
poetry run pytest tests/unit -q
poetry run pytest tests/functional -q
poetry run pytest -m "not webcam"
poetry run pytest --collect-only -q
```

Options par défaut (`pyproject.toml`) :

- `testpaths = ["tests"]` ;
- `pythonpath = [".", "tests"]` (conserve `from conftest import ...`) ;
- `addopts = "-ra --strict-markers"` ;
- marqueurs déclarés : `unit`, `integration`, `models`, `functional`,
  `performance`, `acceptance`, `webcam`.

### Derniers résultats réels (23 décembre 2026)

| Commande | Résultat | Durée observée |
| --- | --- | --- |
| `poetry run pytest` (via `poe test`) | **179 passed, 1 skipped** | 25,21 s |
| `poetry run pytest --cov --cov-report=term-missing --cov-report=html --cov-report=xml` | **179 passed, 1 skipped**, couverture **88 %** | 45,81 s |
| `poetry run pytest tests/unit tests/integration tests/functional tests/models --cov --cov-report=term-missing` (équivalent CI) | **175 passed**, couverture **88 %** | 32,49 s |
| `poetry run poe check` | lint + format-check + **83 unit + 61 integration + 9 models = 153 passed** | 25,67 s pour la partie tests |

**Test ignoré** : `tests/webcam/test_webcam_optional.py::test_manual_webcam_protocol_detects_hand_and_returns_binary_silhouette`
— raison exacte : *« Test webcam manuel optionnel désactivé (définir
HAND_GESTURE_RUN_WEBCAM=1). »* Aucune caméra ni interaction manuelle n'est
disponible dans la validation automatisée.

---

## 3. Isolation et non-destructivité

- **Aucun réseau / aucune télémétrie** : la fixture autouse
  `disable_external_tracking` de `tests/conftest.py` force
  `COMET_DISABLED=true`, `OPIK_DISABLED=true`, supprime les clés Comet/Opik et
  réinitialise le tracker Opik avant et après chaque test.
- **Aucun artefact de production modifié** : les tests écrivent uniquement dans
  `tmp_path`. Les tests `models` ouvrent les modèles réels en lecture seule et
  comparent tailles/mtimes avant et après. Les tests `performance` font de même
  pour l'inférence finale.
- **Données synthétiques** : les fabriques (`make_empty_roi`, `make_hand_roi`,
  `make_frame_with_roi`, `synthetic_silhouette`, `write_synthetic_dataset`)
  produisent de petites scènes et un mini-dataset de 30 images (3 participants,
  5 classes, 2 images par classe) **uniquement dans `tmp_path`**. Elles ne
  constituent jamais des données expérimentales et ne sont jamais écrites dans
  `dataset/`, `models/`, `results/` ou `screenshots/`.
- **SDK factices** : `tests/tracking_fakes.py` fournit de faux modules
  `comet_ml` et `opik` (injectés via `sys.modules`) pour tester les succès, les
  pannes réseau et le non-blocage temps réel sans aucun appel externe.

### Ce que couvrent les tests ajoutés

- `tests/unit/test_config.py` : chemins dérivés de `BASE_DIR`, dimensions,
  classes/commandes, protocole de séparation, chemins finaux M4.
- `tests/unit/test_tracking_config.py` : modes Comet (`disabled`, `offline`,
  `online`) et Opik, parsing booléen tolérant, priorité de l'environnement.
- `tests/unit/test_tracking_core.py` : `sanitize` (aucun tableau/image brut),
  métadonnées d'environnement, hyperparamètres HOG/k-NN/SVM, chargement `.env`.
- `tests/unit/test_comet_tracker.py` : absence de clé, offline avec dossier
  local, online avec clé/workspace, erreurs SDK/réseau absorbées, journalisation
  d'entraînement et d'évaluation, artefacts existants uniquement.
- `tests/unit/test_opik_tracker.py` : inactivité sans clé, initialisation
  paresseuse, traces/spans/durées/statuts/erreurs, opérations de vision réelles
  sans image brute, évaluation groupée, reconnaissance temps réel **non
  bloquante** (appel réseau simulé bloqué), erreurs de prédiction propagées et
  tracées, reprise après panne SDK.
- `tests/models/test_trained_models.py` : 9 tests paramétrés sur M1–M4 et le
  modèle final — existence, chargement vérifié, métadonnées cohérentes,
  dimensions (`4096` pixels / `1764` HOG), classes `0..4`, sorties finies
  (`predict`, `decision_function`, `predict_proba`), prédiction déterministe,
  absence de modification des fichiers, `final_model` identique octet pour
  octet à M4.
- `tests/performance/test_performance.py` : impressions informatives des temps
  de prétraitement, d'extraction pixels/HOG et d'inférence finale ; aucune
  assertion de seuil temporel.
- `tests/acceptance/test_acceptance.py` : mini-dataset synthétique → `train.main`
  (10 fichiers modèles + 6 fichiers de caractéristiques) → `evaluate.main`
  (30 livrables) → `RealtimeRecognizer` (confirmation après 5 prédictions,
  commande unique, réarmement après perte de main) → absence de répertoire de
  suivi externe.
- `tests/webcam/test_webcam_optional.py` : protocole manuel décrit ci-dessous.

---

## 4. Couverture (`pytest-cov`)

### Commandes

```powershell
poetry run pytest --cov --cov-report=term-missing
poetry run pytest --cov --cov-report=term-missing --cov-report=html --cov-report=xml
poetry run poe coverage
poetry run poe coverage-html
```

Sorties : rapport terminal, `htmlcov/index.html`, `coverage.xml` (CI). Les
dossiers `htmlcov/` et `coverage.xml` sont ignorés par Git.

### Configuration et exclusions justifiées

```toml
[tool.coverage.run]
source = ["."]
omit = ["tests/*", "tools/*", "docs/*", "reports/*", "renome.py"]
relative_files = true
```

- `tests/*` : le code de test n'est pas la cible de la couverture applicative ;
- `tools/*` : générateur historique de rapport `.docx`, hors pipeline ;
- `docs/*`, `reports/*` : documentation et sources du rapport ;
- `renome.py` : script historique de renommage/doublons, non intégré au
  pipeline ;
- sont également exclus les blocs `if __name__ == "__main__"`, les blocs
  `if TYPE_CHECKING:` et les méthodes abstraites, qui ne sont pas des branches
  métier utiles à mesurer.

### Résultat réel (suite complète)

| Module | Instructions | Manquées | Couverture |
| --- | ---: | ---: | ---: |
| `app.py` | 340 | 73 | 79 % |
| `collect_data.py` | 458 | 111 | 76 % |
| `config.py` | 76 | 0 | 100 % |
| `evaluate.py` | 431 | 12 | 97 % |
| `features.py` | 262 | 10 | 96 % |
| `preprocessing.py` | 375 | 42 | 89 % |
| `tracking/__init__.py` | 2 | 0 | 100 % |
| `tracking/_utils.py` | 35 | 2 | 94 % |
| `tracking/comet_tracker.py` | 175 | 18 | 90 % |
| `tracking/config.py` | 78 | 2 | 97 % |
| `tracking/experiment_metadata.py` | 60 | 15 | 75 % |
| `tracking/opik_tracker.py` | 388 | 54 | 86 % |
| `train.py` | 248 | 16 | 94 % |
| `ui.py` | 61 | 5 | 92 % |
| **Total** | **2 989** | **360** | **88 %** |

L'objectif est une couverture **utile** du comportement testable, pas un 100 %
artificiel. Les parties non couvertes correspondent principalement aux boucles
interactives webcam/GUI (`app.py`, `collect_data.py`), aux branches d'erreur
CLI/affichage et à des protections défensives des SDK (erreurs réseau rares).

---

## 5. Test webcam optionnel (protocole manuel)

Le test `tests/webcam/test_webcam_optional.py` n'est **jamais** exécuté par
défaut (CI, `poe test`, `poe check`). Il est conçu pour une vérification
matérielle locale ponctuelle et **n'écrit aucun fichier** (ni capture, ni
dataset).

### Lancement

```powershell
$env:HAND_GESTURE_RUN_WEBCAM = "1"
# facultatif : $env:HAND_GESTURE_CAMERA_INDEX = "1"
poetry run pytest tests/webcam -m webcam -s
```

Sous Linux / macOS :

```bash
HAND_GESTURE_RUN_WEBCAM=1 poetry run pytest tests/webcam -m webcam -s
```

Valeurs activant le test : `1`, `true`, `yes`, `oui` (insensibles à la casse).
L'indice de caméra par défaut est `config.CAMERA_INDEX` (`0`), surchargeable par
`HAND_GESTURE_CAMERA_INDEX`.

### Protocole manuel

1. Préparer un éclairage stable, un fond uniforme et aucune main dans la ROI
   `300 x 300`.
2. Au prompt **« Étape 1/2 : laissez la ROI vide et le fond uniforme, puis
   appuyez sur Entrée... »**, laisser la ROI vide puis valider : le test capture
   une image et calibre l'arrière-plan.
3. Au prompt **« Étape 2/2 : placez une main ouverte dans la ROI, puis appuyez
   sur Entrée... »**, placer une main ouverte dans la ROI puis valider : le test
   lit jusqu'à 60 images et s'arrête dès qu'une main est segmentée.
4. Vérifications automatiques : main détectée, silhouette `uint8` de forme
   `64 x 64`, valeurs strictement incluses dans `{0, 255}`. La caméra et les
   fenêtres sont libérées dans un bloc `finally`.

Ce test a été **collecté puis ignoré** lors de la validation finale (pas de
caméra ni de protocole manuel dans l'environnement de validation). Voir
[`FINAL_VALIDATION.md`](FINAL_VALIDATION.md).

---

## 6. Bonnes pratiques pour ajouter un test

1. Placer le fichier dans le dossier de catégorie adapté et ajouter le
   `pytestmark` correspondant.
2. Utiliser `tmp_path` pour toute écriture ; ne jamais cibler `dataset/`,
   `models/`, `results/` ou `screenshots/` de production.
3. Ne jamais contacter un service externe : utiliser les fixtures d'isolation
   globales et `tests/tracking_fakes.py` pour les SDK.
4. Ne pas dépendre d'une webcam, d'une fenêtre OpenCV ou d'une durée
   d'exécution ; les mesures de performance restent informatives.
5. Respecter Ruff (`poe lint`, `poe format-check`) et vérifier `poe test`.
