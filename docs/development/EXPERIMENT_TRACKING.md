# Suivi optionnel des expériences — Comet ML et Opik

**Principe** : le suivi est **strictement optionnel et découplé** du pipeline
scientifique. Sans clé API, avec `COMET_DISABLED=true` / `OPIK_DISABLED=true`,
sans SDK installé ou en cas de panne réseau, le prétraitement, l'entraînement,
l'évaluation et l'application temps réel continuent de fonctionner normalement.
Les métriques scientifiques de référence restent calculées par le pipeline
scikit-learn existant et stockées dans `results/` ; elles ne dépendent jamais
de Comet ML ni d'Opik.

**Documentation officielle** :

- Comet ML : <https://www.comet.com/docs/v2/>
- Opik : <https://www.comet.com/docs/opik/>

---

## 1. Architecture du module `tracking/`

| Fichier | Rôle |
| --- | --- |
| `tracking/config.py` | Lecture des variables d'environnement et chargement paresseux de `.env` via `python-dotenv` ; `CometSettings`, `OpikSettings`, `parse_bool` |
| `tracking/_utils.py` | `sanitize` : conversion en JSON sûr, sans jamais transmettre d'image, de tableau NumPy ni de bloc binaire |
| `tracking/experiment_metadata.py` | Hyperparamètres HOG / k-NN / SVM, spécifications M1–M4, métadonnées d'environnement, `artifact_size_bytes` |
| `tracking/comet_tracker.py` | `CometTracker` défensif + `log_training_run` et `log_evaluation_run` |
| `tracking/opik_tracker.py` | `OpikTracker` paresseux, traces/spans synchrones, décoration `traced`, file asynchrone bornée pour le temps réel |
| `tracking/__init__.py` | Exports publics |

Points clés :

- **Imports paresseux** : `comet_ml` et `opik` ne sont importés qu'au moment
  d'ouvrir une expérience ou un client effectivement configuré. Sans clé ni
  mode offline, aucun import SDK et aucun appel réseau n'ont lieu.
- **Aucun secret journalisé** : les clés ne sont jamais écrites dans les logs,
  les erreurs ou les artefacts. `CometSettings.api_key` et
  `OpikSettings.api_key` sont exclus de `repr`.
- **Robustesse** : toute exception SDK ou réseau est interceptée, résumée sous
  la forme `TypeErreur: message` et journalisée en avertissement ; elle ne
  remonte jamais dans le pipeline scientifique.
- **Fichier `.env`** : ignoré par Git (`.env`, `.env.*` sauf `.env.example`),
  chargé une seule fois s'il existe, sans écraser les variables déjà définies
  dans l'environnement (`override=False`).

---

## 2. Variables d'environnement

Copier `.env.example` vers `.env` pour une configuration locale. Ne jamais
versionner de clé.

| Variable | Défaut si absente | Rôle |
| --- | --- | --- |
| `COMET_API_KEY` | vide | Clé API Comet ML (requise pour le mode `online`) |
| `COMET_PROJECT_NAME` | `hand-gesture-recognition` | Projet Comet |
| `COMET_WORKSPACE` | vide | Workspace Comet (optionnel) |
| `COMET_DISABLED` | `false` | Si vrai (`true`, `1`, `yes`, `on`, `oui`), désactive Comet |
| `COMET_OFFLINE` | `false` | Si vrai et non désactivé, active le mode local hors ligne |
| `COMET_OFFLINE_DIRECTORY` | dossier par défaut du SDK (`.cometml-runs`) | Dossier des archives offline Comet |
| `OPIK_API_KEY` | vide | Clé API Opik (requise pour activer Opik) |
| `OPIK_PROJECT_NAME` | `hand-gesture-recognition` | Projet Opik |
| `OPIK_WORKSPACE` | vide | Workspace Opik (optionnel) |
| `OPIK_DISABLED` | `false` | Si vrai, désactive Opik |

Valeurs booléennes reconnues : `1`, `true`, `yes`, `on`, `oui` / `0`, `false`,
`no`, `off`, `non` (insensibles à la casse et aux espaces). Toute autre valeur
retombe sur la valeur par défaut.

### Modes effectifs

**Comet ML** (`CometSettings.mode`) :

1. `disabled` si `COMET_DISABLED` est vrai ;
2. sinon `offline` si `COMET_OFFLINE` est vrai (aucune clé nécessaire) ;
3. sinon `online` si `COMET_API_KEY` est renseignée ;
4. sinon `disabled`.

**Opik** (`OpikSettings.enabled`) :

- `online` uniquement si `OPIK_DISABLED` est faux **et** `OPIK_API_KEY` est
  renseignée ;
- `disabled` dans tous les autres cas.

Avec les valeurs par défaut de `.env.example` (`COMET_DISABLED=true`,
`OPIK_DISABLED=true`, aucune clé), **aucun fichier ni artefact de suivi n'est
créé** et le pipeline est strictement local.

---

## 3. Comet ML — entraînement et évaluation

Instrumentation minimale : `train.main` appelle `log_training_run(...)` après
l'entraînement et `evaluate.main` appelle `log_evaluation_run(artifacts)` après
l'évaluation. Les fonctions de prédiction et de métriques ne changent pas.

### Ce qui est journalisé

| Élément | Entraînement | Évaluation |
| --- | --- | --- |
| Hyperparamètres HOG (orientations, cellules, blocs, normalisation), pixels | oui | oui |
| Paramètres k-NN (`n_neighbors=5`) et SVM (`kernel='rbf'`, `C=10`, `gamma='scale'`) | oui | oui |
| Spécifications M1–M4, protocole participants train/test, modèle final M4 | oui | oui |
| Commande, origine des caractéristiques (`cache`/`reconstruit`), résumé dataset (tailles, empreinte SHA-256) | oui | non |
| Environnement (Python, OS, versions des paquets suivis, commit Git local si `.git` présent) | oui | oui |
| Métriques | `training_time_s` par modèle (M1–M4) | `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `mean_inference_time_ms`, `total_inference_time_s` par modèle |
| Artefacts téléversés | JSON de métadonnées M1–M4 + `final_model.json` + `final_model.joblib` | uniquement les fichiers existants parmi `evaluation_metrics.json`, `model_comparison.md/.csv`, `comparison_metrics.png`, `comparison_inference_time.png`, matrices de confusion CSV/PNG M1–M4 |

**Ne sont jamais envoyés** : le dataset complet, les images brutes, les
silhouettes, les matrices de caractéristiques, les captures d'écran, les
clés/secrets. Les tableaux NumPy sont remplacés par
`{"type": "ndarray", "shape": [...], "dtype": "..."}` et les chaînes sont
tronquées à 500 caractères.

L'expérience Comet est configurée avec les journalisations automatiques
désactivées (`log_code`, `log_graph`, `parse_args`, métadonnées Git,
environnement CPU/GPU/hôte/réseau/disque, paramètres/métriques automatiques,
CO2) afin de maîtriser précisément ce qui est envoyé. Comet est toujours clôturé
dans un `finally`.

### Modes d'utilisation

**Désactivé (défaut)** : ne rien définir, ou `COMET_DISABLED=true`. Aucun import
de `comet_ml`, aucune écriture.

**En ligne (nécessite un compte et un réseau)** :

```powershell
$env:COMET_API_KEY = "<votre-cle>"
$env:COMET_PROJECT_NAME = "hand-gesture-recognition"
$env:COMET_WORKSPACE = "<votre-workspace>"
$env:COMET_DISABLED = "false"
poetry run poe train
poetry run poe evaluate
```

**Hors ligne (aucune clé, aucun réseau)** :

```powershell
$env:COMET_DISABLED = "false"
$env:COMET_OFFLINE = "true"
$env:COMET_OFFLINE_DIRECTORY = "$PWD\.comet_offline"
poetry run python train.py --dataset <tmp_dataset> --features-dir <tmp_features> --models-dir <tmp_models>
```

Le SDK produit une archive `.zip` dans le dossier indiqué (ou
`.cometml-runs` par défaut), importable ultérieurement dans Comet. Ces dossiers
sont ignorés par `.gitignore`.

---

## 4. Opik — traçage des opérations de vision

Opik trace des **opérations réelles de vision classique** (aucune application
LLM/agents). L'instrumentation utilise un décorateur `@opik_tracker.traced(...)`
et des contextes `track_trace` / `track_span`.

### Opérations tracées

| Trace / span | Fichier | Contenu typique |
| --- | --- | --- |
| `preprocessing.process_roi`, `preprocessing.process_frame` | `preprocessing.py` | `hand_detected`, `silhouette_shape`, `contour_area`, `forearm_removed`, `border_runs`, seuil, taille ROI, durée |
| `features.extract_feature_vector` | `features.py` | type de caractéristiques, forme de silhouette, dimension extraite, durée |
| `features.build_feature_matrices` | `features.py` | nombre d'échantillons, classes, types de caractéristiques, dimensions |
| `model.load` | `train.py` | identifiant/nom du modèle, type de features, classeur, classes, durée |
| `prediction` | `train.py` | modèle, type de features, classe prédite, classe attendue optionnelle (`expected_class`), statut, durée |
| `evaluation.model` | `evaluate.py` | modèle, paramètres, nombre d'échantillons, classes attendues, métriques, erreurs principales, durée |
| `evaluation.evaluate_models` | `evaluate.py` | trace englobante de l'évaluation comparative |
| `complete_recognition` | `app.py` (temps réel) | trace asynchrone avec spans `preprocessing`, `prediction`, `stabilization_command`, modèle, types de features, classe prédite/confirmée, commande, statut, durée |

Chaque trace/span porte un statut (`ok` / `error`), une durée en millisecondes
et, en cas d'exception, un `error_info` sérialisable (`exception_type`,
`message` tronqué, `traceback` limité). L'exception métier est **toujours
propagée** : le traçage n'avale jamais une erreur applicative.

### Confidentialité : aucune image brute

`tracking._utils.sanitize` remplace tout `np.ndarray` par ses seules
métadonnées (`type`, `shape`, `dtype`), convertit les scalaires NumPy, tronque
les chaînes à 500 caractères, limite la profondeur à 5 niveaux et les
collections à 50 éléments, et remplace les octets par `<bytes: N octets>`.
Ainsi :

- aucune image webcam, ROI, silhouette ou matrice de caractéristiques n'est
  envoyée ;
- les métadonnées de prétraitement ne contiennent que des booléens, formes,
  aires et durées ;
- les tests unitaires vérifient explicitement l'absence de `ndarray`, `roi_bgr`,
  `frame_bgr`, `silhouette` et d'images brutes dans les charges utiles Opik.

### Temps réel non bloquant

Dans `app.RealtimeRecognizer.process`, la décision de reconnaissance est
calculée de façon synchrone comme avant. Le traçage complet est ensuite confié à
`opik_tracker.record_recognition_async(metadata, spans, ...)` :

- l'appelant ne fait qu'un `put_nowait` dans une **file bornée de 32
  événements** ; il n'attend jamais le réseau ;
- un **thread daemon** unique consomme la file et crée le trace et ses spans ;
- si la file est saturée, l'événement le plus ancien est abandonné et le
  compteur `dropped_events` est incrémenté ;
- l'application temps réel n'appelle jamais `flush` ni de création de trace
  synchrone dans la boucle de prédiction (les traces unitaires éventuelles sont
  neutralisées par `suppress_sync`) ;
- à l'arrêt, `atexit` ferme le worker et le client sans bloquer durablement.

Les tests vérifient qu'un appel réseau simulé bloqué n'allonge pas
`RealtimeRecognizer.process` (temps mesuré très inférieur à 0,5 s) et que la
trace est bien complétée en arrière-plan.

### Modes d'utilisation

**Désactivé (défaut)** : aucune clé, ou `OPIK_DISABLED=true`. Tous les contextes
retournent des handles inertes (`_NoopHandle`).

**En ligne (nécessite un compte et un réseau)** :

```powershell
$env:OPIK_API_KEY = "<votre-cle>"
$env:OPIK_PROJECT_NAME = "hand-gesture-recognition"
$env:OPIK_WORKSPACE = "<votre-workspace>"
$env:OPIK_DISABLED = "false"
poetry run poe train
poetry run poe evaluate
poetry run poe app
```

Les métriques affichées ou enregistrées dans `results/` restent calculées par
scikit-learn ; Opik ne fait que tracer les opérations.

---

## 5. Ce qui a été vérifié (et ce qui ne l'a pas été)

| Vérification | Statut |
| --- | --- |
| Pipeline sans clé ni configuration (`COMET_DISABLED=true`, `OPIK_DISABLED=true`) : aucun import réseau, aucun fichier de suivi | **vérifié** (tests + exécution CLI temporaire) |
| Mode désactivé/absence de clé : handles inertes, aucune erreur | **vérifié** (tests unitaires) |
| Comet hors ligne avec le vrai SDK (dossier temporaire) : archive `.zip` créée, paramètres/métriques/artefacts journalisés | **vérifié** (smoke test réel hors ligne) |
| Comet en ligne et Opik en ligne : succès, journalisation, pannes réseau simulées | **vérifié avec faux modules SDK** (`tests/tracking_fakes.py`) |
| Connexion réelle aux services distants Comet ML et Opik (compte, clé, workspace) | **non testée** : aucun identifiant réel n'est disponible dans l'environnement de validation |

En cas de configuration distante invalide, le comportement attendu est un
avertissement journalisé et la poursuite du pipeline sans échec ; les tests
simulent notamment une `ConnectionError` à l'initialisation, des erreurs de
création de trace/span, de journalisation et de clôture.

---

## 6. Tests associés

```powershell
poetry run pytest tests/unit/test_tracking_config.py tests/unit/test_tracking_core.py \
  tests/unit/test_comet_tracker.py tests/unit/test_opik_tracker.py -q
```

- `tests/unit/test_tracking_config.py` : modes, parsing booléen, lecture
  d'environnement ;
- `tests/unit/test_tracking_core.py` : `sanitize`, métadonnées, `.env` ;
- `tests/unit/test_comet_tracker.py` : désactivé, offline, online, erreurs
  absorbées, hooks d'entraînement et d'évaluation ;
- `tests/unit/test_opik_tracker.py` : inactivité, client paresseux, traces et
  spans, opérations de vision réelles, évaluation groupée, temps réel non
  bloquant, propagation des erreurs métier, reprise après panne.

La fixture autouse `disable_external_tracking` de `tests/conftest.py` garantit
que la suite complète n'effectue aucun appel externe.
