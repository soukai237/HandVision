# Validation finale — industrialisation du projet

**Date de validation** : 23 décembre 2026  
**Machine** : Windows 10 (10.0.19045), console PowerShell  
**Projet** : reconnaissance de gestes de la main en temps réel (ENIAD Berkane)  
**Verdict global** : validations locales **réussies** (Poetry, Ruff, Pytest,
couverture, Poethepoet, CLI non destructive, Comet hors ligne, cohérence CI).
Les seuls points non exécutables dans cet environnement sont signalés en
[section 10](#10-problèmes-résiduels-et-limites).

> Toutes les validations ont été exécutées **sans modifier** `dataset/`,
> `models/`, `results/`, `screenshots/` ni `reports/technical_report/main.pdf`.
> Les vérifications d'entraînement/évaluation ont utilisé un mini-dataset
> synthétique et des répertoires temporaires sous
> `C:\Users\ahmad\AppData\Local\Temp\opencode\`. Aucun fichier `.env` ni clé
> API n'est présent.
>
> **Mise à jour post-validation (23 décembre 2026)** : un dépôt Git local a
> ensuite été initialisé sur la branche `main` avec un commit initial. Aucun
> dépôt distant n'est encore configuré ; la CI n'a donc pas encore été exécutée
> sur GitHub.

---

## 1. Outils et versions

| Outil / paquet | Version constatée |
| --- | --- |
| Python | **3.11.8** (CPython, pyenv-win) |
| Poetry | **2.5.3** |
| Environnement virtuel Poetry | `C:\Users\ahmad\AppData\Local\pypoetry\Cache\virtualenvs\hand-gesture-recognition-dk6QWHOS-py3.11` (`Valid: True`) |
| Paquets installés | **95** (`poetry show`) |
| `opencv-python` | 5.1.0.95 |
| `numpy` | 2.4.6 |
| `matplotlib` | 3.11.2 |
| `scikit-image` | 0.26.0 |
| `scikit-learn` | 1.9.1 |
| `joblib` | 1.6.0 |
| `pytest` | 9.2.0 |
| `pytest-cov` | 7.1.0 |
| `pytest-mock` | 3.17.0 |
| `ruff` | 0.17.8 |
| `poethepoet` | 0.49.0 |
| `python-dotenv` | 1.2.4 |
| `comet-ml` | 3.59.1 |
| `opik` | 2.5.15 |
| `python-docx` | 1.2.0 |

`poetry.lock` : empreinte SHA-256
`438853fd004a268cd2099a1d045d05f09af38a48edb97387d8204bd444abd41f`,
inchangée après `poetry lock`.

---

## 2. Fichiers créés ou modifiés

### Configuration et outillage

| Fichier | Action |
| --- | --- |
| `pyproject.toml` | créé : `[project]`, Poetry (`package-mode = false`), dépendances principales et `dev`, Pytest, couverture, Ruff, 19 tâches Poethepoet |
| `poetry.lock` | créé par Poetry, cohérent avec `pyproject.toml` |
| `.env.example` | créé : variables Comet/Opik documentaires, sans secret, suivi désactivé par défaut |
| `.gitignore` | durci : `.env*` (sauf `.env.example`), `.coverage.*`, `coverage.xml`, dossiers locaux Comet/Opik ; règles existantes dataset/modèles conservées |
| `.github/workflows/ci.yml` | créé : CI GitHub Actions sans webcam, sans secret, sans dataset lourd, sans réentraînement |

### Code applicatif et suivi

| Fichier / dossier | Action |
| --- | --- |
| `tracking/` (`__init__.py`, `config.py`, `_utils.py`, `experiment_metadata.py`, `comet_tracker.py`, `opik_tracker.py`) | créé : Comet ML et Opik optionnels, imports paresseux, sanitisation sans images, file asynchrone temps réel |
| `preprocessing.py` | instrumentation Opik additive (`process_roi`, `process_frame`) ; logique de segmentation inchangée |
| `features.py` | instrumentation Opik additive (`extract_feature_vector`, `build_feature_matrices`) ; calculs inchangés |
| `train.py` | instrumentation Opik (`load_model_with_metadata`, `predict_gesture`), `training_time_s` ajouté aux résultats, appel Comet `log_training_run` après entraînement ; protocole et sorties inchangés |
| `evaluate.py` | instrumentation Opik (`_evaluate_single_model`, `evaluate_models`), appel Comet `log_evaluation_run` après évaluation ; métriques scikit-learn inchangées |
| `app.py` | traçage Opik asynchrone de la reconnaissance complète (file bornée + thread daemon), mesure du temps de prétraitement transmise ; aucune modification de la décision, stabilisation ou commandes |
| `renome.py`, `tools/generer_rapport.py` | formatage/tri d'imports par Ruff (aucune modification fonctionnelle) |
| `tests/` | réorganisation des 130 tests historiques sans duplication dans `unit`, `integration`, `functional` + ajout de `models`, `performance`, `acceptance`, `webcam` et des tests de suivi |
| `tests/conftest.py` | ajout de la fixture autouse `disable_external_tracking` (isolation réseau/SDK) |
| `tests/tracking_fakes.py` | créé : faux modules `comet_ml` et `opik` pour tests sans réseau |

### Documentation

| Fichier | Action |
| --- | --- |
| `docs/development/INITIAL_AUDIT.md` | audit initial de référence (réalisé avant modifications) |
| `docs/development/SETUP.md` | créé : installation Poetry, Python 3.11, `.env`, dépannage |
| `docs/development/TESTING.md` | créé : catégories de tests, isolation, couverture, protocole webcam |
| `docs/development/CODE_QUALITY.md` | créé : Ruff, Poethepoet, tâches, CI |
| `docs/development/EXPERIMENT_TRACKING.md` | créé : Comet ML et Opik optionnels, confidentialité, temps réel |
| `docs/development/DEVELOPMENT_WORKFLOW.md` | créé : workflow, gouvernance des artefacts, CI |
| `docs/development/FINAL_VALIDATION.md` | créé : présent document |
| `README.md` | mis à jour : état réel du projet, Poetry/Python 3.11, résultats, tests/couverture, suivi, CI, documentation |

### Fichiers préservés (non modifiés)

`dataset/` (750 PNG + documents), `models/` (12 fichiers), `results/`
(46 fichiers), `screenshots/` (17 fichiers), `reports/technical_report/`
(sources LaTeX et `main.pdf`), anciens rapports `reports/rapport_technique.*`,
`Mini projet Vision.docx`, `requirements.txt` (trace historique), `renome.py`
(script historique) et fichier vide `'`.

---

## 3. Validations Poetry

| Commande | Résultat réel | Code de sortie |
| --- | --- | ---: |
| `poetry check` | `All set!` | 0 |
| `poetry check --lock` | `All set!` | 0 |
| `poetry lock` | résolution réussie ; `poetry.lock` inchangé (même SHA-256) | 0 |
| `poetry install --no-interaction` | `Installing dependencies from lock file` / `No dependencies to install or update` | 0 |
| `poetry env info` | Poetry Python 3.11.8, CPython, `Valid: True` ; base 3.11.8 | 0 |
| `poetry show --top-level` | versions vérifiées (tableau section 1) ; 95 paquets au total | 0 |

---

## 4. Validations Ruff et Poethepoet

| Commande | Résultat réel | Code de sortie |
| --- | --- | ---: |
| `poetry run ruff check .` | `All checks passed!` | 0 |
| `poetry run ruff format --check .` | `41 files already formatted` (33 fichiers Python + 8 fichiers Markdown, blocs de code inclus) | 0 |
| `poetry run poe --help` | 19 tâches listées (`lint`, `format`, `format-check`, `test`, `test-unit`, `test-integration`, `test-models`, `test-functional`, `test-performance`, `test-acceptance`, `test-webcam`, `test-all`, `coverage`, `coverage-html`, `train`, `evaluate`, `app`, `collect`, `check`) | 0 |
| `poetry run poe lint` | `Poe => ruff check .` / `All checks passed!` | 0 |
| `poetry run poe check` | Ruff + format-check + `83 passed` (unit) + `61 passed` (integration) + `9 passed` (models) = **153 tests réussis** | 0 |
| `poetry run poe test` | **179 passed, 1 skipped** (25,21 s) | 0 |
| `poetry run poe -d coverage` / `coverage-html` / `train` / `evaluate` / `app` / `collect` | commandes réelles affichées : `pytest --cov --cov-report=term-missing`, `pytest --cov --cov-report=term-missing --cov-report=html --cov-report=xml`, `python train.py`, `python evaluate.py`, `python app.py`, `python collect_data.py` | 0 |

---

## 5. Tests exécutés, réussis, échoués, ignorés

### Synthèse

| Indicateur | Valeur réelle |
| --- | ---: |
| Tests collectés | **180** |
| Tests réussis | **179** |
| Tests échoués | **0** |
| Tests ignorés | **1** |

**Test ignoré** :
`tests/webcam/test_webcam_optional.py::test_manual_webcam_protocol_detects_hand_and_returns_binary_silhouette`
— raison : *« Test webcam manuel optionnel désactivé (définir
HAND_GESTURE_RUN_WEBCAM=1). »* Ce test nécessite une caméra réelle et deux
interactions manuelles (protocole décrit dans
[`TESTING.md`](TESTING.md#5-test-webcam-optionnel-protocole-manuel)) ; il n'est
pas exécuté en automatique et aucun remplacement simulé n'a été fait.

### Par catégorie

| Catégorie | Fichiers | Collectés | Réussis | Ignorés | Échecs |
| --- | --- | ---: | ---: | ---: | ---: |
| Unitaire (`unit`) | 8 fichiers (`preprocessing` 27, `features` 16, `ui` 4, `config` 5, `tracking_config` 5, `tracking_core` 7, `comet_tracker` 8, `opik_tracker` 11) | 83 | 83 | 0 | 0 |
| Intégration (`integration`) | 3 fichiers (`collect_data` 36, `evaluate` 15, `train` 10) | 61 | 61 | 0 | 0 |
| Modèles (`models`) | `test_trained_models.py` | 9 | 9 | 0 | 0 |
| Fonctionnel (`functional`) | `test_app.py` | 22 | 22 | 0 | 0 |
| Performance (`performance`) | `test_performance.py` | 3 | 3 | 0 | 0 |
| Acceptation (`acceptance`) | `test_acceptance.py` | 1 | 1 | 0 | 0 |
| Webcam (`webcam`) | `test_webcam_optional.py` | 1 | 0 | 1 | 0 |
| **Total** | | **180** | **179** | **1** | **0** |

### Commandes d'exécution

| Commande | Résultat | Durée observée |
| --- | --- | ---: |
| `poetry run poe test` (équivalent `poetry run pytest`) | **179 passed, 1 skipped** | 25,21 s |
| `poetry run pytest --cov --cov-report=term-missing --cov-report=html --cov-report=xml -q` | **179 passed, 1 skipped**, couverture **88 %** | 45,81 s |
| `poetry run pytest tests/unit tests/integration tests/functional tests/models --cov --cov-report=term-missing -q` (équivalent CI) | **175 passed**, couverture **88 %** | 32,49 s |
| `poetry run poe check` | **153 passed** (unit + integration + models) + Ruff/format | 25,67 s (partie tests) |

Aucun avertissement n'apparaît dans les journaux des exécutions complètes. Les
tests de modèles réels (9) ont été exécutés avec succès sur les artefacts de
production en lecture seule (tailles et mtimes vérifiés inchangés) ; aucun
échec ni erreur de collecte.

### Couverture réelle (`pytest-cov`)

Rapport terminal complet de l'exécution avec `--cov` (HTML dans
`htmlcov/index.html`, XML dans `coverage.xml`) :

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

Exclusions configurées et justifiées : `tests/*`, `tools/*`, `docs/*`,
`reports/*`, `renome.py`, ainsi que les blocs `if __name__ == "__main__"`,
`if TYPE_CHECKING:` et méthodes abstraites. Les 12 % non couverts
correspondent principalement aux boucles interactives webcam/GUI
(`app.py`, `collect_data.py`) et à des branches défensives/erreurs
difficilement accessibles ; aucune couverture artificielle n'a été ajoutée.

---

## 6. Vérifications non destructives `train`, `evaluate`, `app`

Un mini-dataset synthétique de **30 images** (3 participants × 5 classes ×
2 images) a été généré dans
`C:\Users\ahmad\AppData\Local\Temp\opencode\hg_validation\dataset` via les
fabriques de `tests/conftest.py`, avec `COMET_DISABLED=true` et
`OPIK_DISABLED=true`.

| Commande | Résultat réel |
| --- | --- |
| `poetry run python train.py --dataset <tmp>\dataset --features-dir <tmp>\features --models-dir <tmp>\models` | code `0` ; entraînement M1–M4 + copie finale ; **10 fichiers** modèles (`.joblib` + `.json`) ; matrice de caractéristiques et métadonnées créées ; aucun dossier de suivi externe |
| `poetry run python evaluate.py --models-dir <tmp>\models --dataset <tmp>\dataset --output-dir <tmp>\results` | code `0` ; **30 fichiers** d'évaluation ; métriques et protocole relus ; aucun dossier de suivi externe |
| `poetry run python app.py --help` | code `0` ; aide CLI affichée sans ouvrir de webcam ni écrire de fichier |
| Tests `tests/functional` et `tests/acceptance` | reconnaissance temps réel, mapping gestes → commandes, stabilisation 5/3, déclenchement unique, reset/réarmement et absence de main validés sans webcam |

Les dossiers temporaires ne contiennent que `dataset`, `features`, `models`,
`results` (aucun `.cometml-runs`, `.opik`, etc.). Aucun fichier de production
n'a été touché.

---

## 7. État des connexions Comet ML et Opik

| Vérification | État |
| --- | --- |
| Absence de clés / mode désactivé par défaut (`COMET_DISABLED=true`, `OPIK_DISABLED=true`) | **validée** : 31 tests unitaires de suivi réussis ; aucun import SDK réseau, aucun artefact créé |
| Comet ML hors ligne réel (`COMET_DISABLED=false`, `COMET_OFFLINE=true`, `COMET_OFFLINE_DIRECTORY=<tmp>\comet-runs`) | **validé** : `train.py` sur mini-dataset temporaire terminé avec code `0` et création d'une archive `.zip` dans le dossier dédié |
| Journalisation Comet (paramètres HOG/k-NN/SVM, métriques, temps, environnement, artefacts) | **validée avec faux module SDK** (`tests/unit/test_comet_tracker.py`, 8 tests) y compris erreurs réseau/SDK absorbées |
| Traçage Opik (prétraitement, features, modèle, prédiction, évaluation, reconnaissance complète) | **validé avec faux module SDK** (`tests/unit/test_opik_tracker.py`, 11 tests) : spans, durées, statuts, erreurs, aucune image brute, non-blocage temps réel |
| **Connexion réelle aux services distants Comet ML et Opik** | **NON TESTÉE** : aucun identifiant réel (`COMET_API_KEY`, `OPIK_API_KEY`, workspaces) n'est disponible dans cet environnement |

Conséquence : le mode local/désactivé et la robustesse aux pannes sont
démontrés ; l'envoi effectif vers les serveurs Comet/Opik reste à vérifier par
l'utilisateur avec ses propres identifiants (procédure dans
[`EXPERIMENT_TRACKING.md`](EXPERIMENT_TRACKING.md)). En cas de panne ou de
configuration invalide, le pipeline doit continuer sans échec, comportement
couvert par les tests.

---

## 8. Cohérence de la CI GitHub Actions

- Fichier `.github/workflows/ci.yml` relu et **analysé avec PyYAML** : YAML
  valide, un job `quality-and-tests`, **11 étapes** :
  checkout, Python 3.11, bibliothèques système OpenCV (`libgl1`,
  `libglib2.0-0`), Poetry 2.5.3, `poetry check`/`poetry check --lock`,
  `poetry install --no-interaction` depuis le lockfile, vérification
  d'environnement, Ruff check, Ruff format-check, tests
  unit/intégration/fonctionnels/modèles avec couverture XML, publication de
  `coverage.xml`.
- Variables du job : `COMET_DISABLED=true`, `OPIK_DISABLED=true`,
  `HAND_GESTURE_RUN_WEBCAM=0`, `MPLBACKEND=Agg`, `PYTHONUTF8=1`.
- Aucun secret, aucune webcam, aucun téléchargement du dataset complet, aucun
  réentraînement ; les tests `models` se terminent par un skip propre si les
  `.joblib` sont absents d'un checkout.
- Les commandes locales équivalentes ont été exécutées avec succès :
  `poetry check`, `poetry check --lock`, `poe lint`, `poe format-check`,
  sous-ensemble CI `pytest tests/unit tests/integration tests/functional tests/models --cov ...`
  → **175 passed**, couverture **88 %**.
- **Limite** : lors de la validation, aucun dossier `.git` n'était présent ; un
  dépôt local a depuis été initialisé, mais aucun dépôt distant n'est configuré
  et le workflow n'a pas encore été exécuté sur GitHub. L'étape `apt-get`
  spécifique à `ubuntu-latest` n'a donc pas été exécutée localement (validation
  statique).

---

## 9. Intégrité des artefacts de production

Contrôles effectués après toutes les validations :

| Contrôle | Résultat |
| --- | --- |
| `reports/technical_report/main.pdf` | SHA-256 `af70d998ec08d63c8630a2f570c6fa01798c00eddae11fcfd93e3bbe5e3edd17`, **identique à l'audit initial** |
| Dataset | **750 PNG** (inventaire inchangé par rapport à l'audit initial) |
| Modèles | **12 fichiers** dans `models/` (5 `.joblib`, 5 `.json`, `README.md`, `.gitkeep`) |
| Résultats | **46 fichiers** dans `results/` (inventaire initial conservé) |
| Captures | **17 fichiers** dans `screenshots/` (16 PNG + `.gitkeep`) |
| `M4_hog_svm.joblib` vs `final_model.joblib` | empreinte SHA-256 identique : `5d3e9b4920e78939646d536c59f13f9ffa18e93892b057786c4af7b92b6579f3` |
| Empreintes des autres modèles | `M1` `f52af358dd41b374ef961af27ac700fff9c5573db03aebd33b679e6e9b985823` ; `M2` `601ad3fc4b96099c8ee7bc741d323dd040def26bf88a6d1a2bf0963da37354cd` ; `M3` `d29d007bb18420b360ba89ce8b06c9ee388f9278e261158ae3a08dcce47a077a` (relevées après validation ; modèles non modifiés, lecture seule vérifiée) |
| Racine du projet | aucun `.env`, `.cometml-runs`, `.comet_offline`, `comet-runs`, `.opik` créé |
| Tests de modèles réels | lecture seule confirmée par comparaison taille/mtime avant/après |

---

## 10. Problèmes résiduels et limites

1. **Connexions distantes Comet ML / Opik non testées** : pas de clés ni de
   comptes réels dans l'environnement. Modes désactivé, hors ligne Comet et
   erreurs réseau simulées validés ; un essai réel avec identifiants reste à
   faire si le suivi distant est souhaité.
2. **Test webcam ignoré (1 skip)** : nécessite une caméra et un protocole
   manuel interactif ; le test est fourni, documenté et désactivé par défaut
   (`HAND_GESTURE_RUN_WEBCAM=1` pour l'activer localement).
3. **Dépôt distant et CI GitHub non testés** : lors de la validation, aucun
   dossier `.git` n'était présent ; un dépôt Git local a depuis été initialisé
   sur `main`, mais aucun dépôt distant n'est configuré. Le workflow est fourni,
   syntaxiquement valide et ses commandes ont été reproduites localement ; il
   reste à le pousser vers GitHub pour l'exécuter en ligne.
4. **Validation locale sous Windows uniquement** : les commandes Linux de la CI
   (dont l'installation `apt-get` de `libgl1`/`libglib2.0-0`) n'ont pas été
   exécutées dans cet environnement.
5. **Couverture 88 %, pas 100 %** : choix assumé de ne pas ajouter de tests
   artificiels ; les zones non couvertes sont surtout des boucles interactives
   webcam/GUI et des branches défensives rares.
6. **Modèles absents d'un futur checkout Git** : `.gitignore` exclut les
   `.joblib` ; la CI ignorera proprement les 9 tests `models` (skip) tant que
   les modèles ne sont pas fournis via un espace privé. En local, ils sont
   présents et les 9 tests ont réussi.
7. **Fichiers historiques conservés volontairement** : `requirements.txt`,
   `renome.py`, anciens rapports `reports/rapport_technique.*`,
   `dataset/duplicates_report.csv`, `tools/generer_rapport.py` et le fichier
   vide accidentel `'` n'ont pas été supprimés pour ne pas altérer le dépôt
   existant ; ils ne participent pas au nouveau pipeline industriel.
