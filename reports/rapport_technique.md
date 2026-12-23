# Reconnaissance de gestes de la main en temps réel — Rapport technique

**ENIAD Berkane — Université Mohammed Ier, Oujda**

**Mini-projet de Vision artificielle**

| Information | Valeur |
| --- | --- |
| Réalisé par | à compléter |
| Encadrant(e) | à compléter |
| Filière / niveau | à compléter |
| Module | Vision artificielle |
| Année universitaire | à compléter |
| Version du document | 20/12/2026 |
| Dépôt Git | à compléter |

> **Note de lecture.** Ce rapport est éditable : les mentions « à compléter »
> (surlignées en jaune dans la version Word) signalent les informations qui
> ne peuvent être renseignées qu'après la collecte réelle du dataset, les
> expérimentations et la finalisation du projet. Aucune valeur
> expérimentale, aucune capture et aucun résultat de test physique n'a été
> inventé. Les seuls résultats chiffrés déjà établis concernent les tests
> unitaires du code, exécutés réellement.

## Résumé

Ce projet consiste à concevoir une application de reconnaissance de gestes de
la main en temps réel à partir d'un flux webcam, en n'utilisant que des
méthodes classiques de vision artificielle et de Machine Learning. La main
est segmentée dans une région d'intérêt (ROI) de 300 x 300 pixels par
soustraction d'un arrière-plan vide calibré, seuillage binaire et opérations
morphologiques, puis la plus grande composante est normalisée en une
silhouette binaire de 64 x 64 pixels. Deux représentations sont comparées :
les pixels bruts (4 096 dimensions) et le descripteur HOG (1 764 dimensions).
Quatre modèles sont entraînés selon un protocole strict — participants 01 et
02 pour l'entraînement, participant 03 réservé au test — : pixels + k-NN (M1),
pixels + SVM RBF (M2), HOG + k-NN (M3) et HOG + SVM RBF (M4). Le modèle final
M4, fixé à l'avance, est intégré à une application temps réel qui stabilise
les prédictions sur une fenêtre de cinq images, détecte l'absence de main sans
appel au classifieur et déclenche chaque commande une seule fois. Le code
complet, les tests unitaires (130 tests réussis) et les outils de production
des livrables sont opérationnels. La collecte du dataset réel, l'évaluation
comparative sur données réelles, les captures d'écran et les tests physiques
en temps réel restent à réaliser : les sections correspondantes sont marquées
« à compléter ».

**Mots-clés** : vision artificielle classique, reconnaissance de gestes,
soustraction de fond, morphologie mathématique, HOG, k-NN, SVM, temps réel,
OpenCV, scikit-learn.

## Sommaire

1. Introduction
2. Architecture et méthodologie
3. Dataset
4. Extraction des caractéristiques
5. Entraînement des modèles
6. Évaluation comparative
7. Application temps réel
8. Tests expérimentaux
9. Limites et perspectives
10. Conclusion
11. Liens et ressources
12. Membres de l'équipe
- Annexe A — Commandes d'exécution
- Annexe B — Arborescence des livrables

## 1. Introduction

### 1.1 Contexte et problématique

Les interfaces homme-machine sans contact suscitent un intérêt croissant pour
les présentations, les bornes interactives ou le pilotage de lecteurs
multimédia. La reconnaissance de gestes à partir d'une webcam ordinaire est un
problème classique de vision artificielle : il faut extraire la main d'une
image bruitée, la représenter de manière compacte et discriminante, puis
associer cette représentation à une classe de geste malgré les variations de
position, de distance, d'orientation, de morphologie et d'éclairage.

L'objectif de ce mini-projet est de traiter ce problème de bout en bout avec
des méthodes classiques, interprétables et reproductibles, sans recourir à
l'apprentissage profond ni à un détecteur pré-entraîné.

### 1.2 Objectifs

- **Segmenter** la main dans un flux webcam 640 x 480 à l'aide d'une ROI fixe,
  d'une calibration d'arrière-plan, d'un seuillage binaire, d'un nettoyage
  morphologique et d'une extraction de contour.
- **Normaliser** la silhouette obtenue en 64 x 64 pixels en conservant les
  proportions.
- **Reconnaître cinq gestes** : poing fermé (`fist` → Pause), index levé
  (`one_finger` → Sélectionner), index et majeur levés (`two_fingers` →
  Suivant), main ouverte (`open_hand` → Lecture) et pouce levé (`thumbs_up` →
  Valider). L'absence de main est traitée par la segmentation, pas par une
  classe supplémentaire.
- **Comparer** deux représentations (pixels bruts et HOG) et deux classifieurs
  (k-NN et SVM RBF) selon un protocole sans fuite de données.
- **Évaluer** les quatre modèles avec des métriques de classification et de
  temps d'inférence, produire matrices de confusion, graphiques et exemples
  d'erreurs.
- **Exécuter l'application** en temps réel avec stabilisation des prédictions,
  gestion de l'absence de main et déclenchement unique des commandes.

### 1.3 Contraintes

- Bibliothèques classiques uniquement : OpenCV, NumPy, Matplotlib,
  scikit-image, scikit-learn et Joblib.
- Aucun réseau de neurones, aucun modèle pré-entraîné, aucun détecteur externe
  (MediaPipe, YOLO, etc.).
- Aucune image artificielle dans le dataset du projet : uniquement des
  silhouettes collectées avec une webcam auprès de participants réels.
- Séparation stricte par participant : `participant_01` et `participant_02`
  pour l'entraînement, `participant_03` réservé au test.
- Modèle final et hyperparamètres fixés à l'avance : M4 (HOG + SVM RBF).

### 1.4 Organisation du rapport

La section 2 décrit l'architecture et la méthodologie. La section 3 présente
le dataset et son protocole de collecte. Les sections 4 et 5 détaillent les
caractéristiques et l'entraînement des quatre modèles. La section 6 décrit le
protocole d'évaluation comparative et les emplacements des résultats réels à
reporter. La section 7 présente l'application temps réel, la section 8 les
tests expérimentaux, la section 9 les limites et perspectives, et les
sections 10 à 12 les conclusions, ressources et membres de l'équipe.

## 2. Architecture et méthodologie

### 2.1 Vue d'ensemble

Le projet est organisé en modules indépendants et testables, reliés par une
configuration centrale (`config.py`) qui regroupe les chemins, les paramètres
de prétraitement, les classes, les commandes, les participants et les
spécifications des modèles.

| Module | Rôle |
| --- | --- |
| `config.py` | Configuration centrale et chemins portables dérivés du dossier du projet |
| `preprocessing.py` | Webcam, extraction de la ROI, calibration, segmentation, morphologie, normalisation, contrôle qualité, panneau d'étapes |
| `ui.py` | Panneaux texte OpenCV avec translittération ASCII et captures PNG aux noms uniques |
| `features.py` | Descripteurs pixels et HOG, matrices alignées, empreinte SHA-256, visualisations HOG |
| `collect_data.py` | Collecte webcam interactive, anti-doublon, validation automatique du dataset, résumés |
| `train.py` | Séparation par participant, entraînement de M1 à M4, métadonnées, modèle final M4, cache vérifié |
| `evaluate.py` | Contrôle du protocole, évaluation comparative, métriques, figures et exemples d'erreurs |
| `app.py` | Stabilisation, gestion des commandes, moteur temps réel, FPS, tableau de bord |

### 2.2 Chaîne de traitement

```text
Webcam (640 x 480)
  -> extraction de la ROI 300 x 300 par slicing NumPy (avant toute annotation)
  -> niveaux de gris -> flou gaussien 5 x 5 -> |ROI - arriere-plan calibre|
  -> seuillage binaire (T = 30) -> ouverture 3 x 3 -> fermeture 3 x 3
  -> contours externes -> plus grand contour (aire >= 1 000 px) -> rectangle englobant
  -> recadrage -> redimensionnement proportionnel INTER_NEAREST -> centrage 64 x 64 (copyMakeBorder)
  -> pixels bruts (4 096) ou HOG (1 764)
  -> modele M1, M2, M3 ou M4 (modele final : M4)
  -> stabilisation sur 5 predictions (confirmation si >= 3 voix)
  -> commande declenchee une seule fois, rearmee au retrait de la main
```

### 2.3 Choix de conception

- **ROI extraite avant annotation** : la ROI est découpée par slicing NumPy
  (`frame[90:390, 170:470]`) sur l'image brute ; le rectangle et le contour
  sont dessinés ensuite sur une copie de l'image complète. La ROI n'est donc
  jamais polluée par les annotations.
- **Calibration explicite** : aucune segmentation n'est effectuée tant que
  l'arrière-plan n'a pas été mémorisé par la touche `b`. L'utilisateur retire
  la main de la ROI, calibré sur niveaux de gris + flou gaussien, puis
  recalibre après retrait de la main ou changement des conditions.
- **Nettoyage morphologique** : l'ouverture supprime les petits bruits isolés,
  la fermeture rebouche les trous à l'intérieur de la main ; les images
  intermédiaires avant et après morphologie sont affichées.
- **Sélection du plus grand contour externe** : le contour de plus grande aire
  est retenu à condition de dépasser un seuil minimal (`MIN_CONTOUR_AREA =
  1000`), ce qui élimine les petites composantes résiduelles et définit
  l'absence de main lorsque aucun contour ne qualifie.
- **Prédiction partagée** : `train.predict_gesture` est l'unique fonction
  d'inférence utilisée par l'évaluation et par l'application ; elle enchaîne
  extraction du descripteur et prédiction, garantissant des conditions
  identiques.
- **Séparation stricte et choix a priori** : la séparation est faite par
  participant ; M4 est désigné modèle final dans la configuration avant toute
  évaluation, ce qui interdit tout réglage fondé sur le participant de test.
- **Tests unitaires avec fixtures temporaires** : les tests utilisent de
  minuscules images synthétiques créées dans le dossier temporaire de pytest
  pour vérifier le code sans webcam ni dataset réel ; ces fixtures ne sont
  jamais écrites dans les dossiers du projet.

## 3. Dataset

### 3.1 Classes et commandes

| Classe | Geste | Commande déclenchée |
| --- | --- | --- |
| `fist` | Poing fermé | Pause |
| `one_finger` | Index levé | Sélectionner |
| `two_fingers` | Index et majeur levés | Suivant |
| `open_hand` | Main ouverte, doigts écartés | Lecture |
| `thumbs_up` | Pouce levé | Valider |

L'absence de main n'est pas une classe : elle est détectée lorsque la
segmentation ne retient aucune main valide.

### 3.2 Participants et séparation

| Participant | Rôle | Images attendues |
| --- | --- | --- |
| `participant_01` | Entraînement | 5 gestes x 50 = 250 |
| `participant_02` | Entraînement | 5 gestes x 50 = 250 |
| `participant_03` | Test réservé (jamais utilisé pour l'entraînement ou le réglage) | 5 gestes x 50 = 250 |
| **Total** | | **750** |

Chaque participant doit fournir au moins deux sessions distinctes (`s01`,
`s02`, ...) pour limiter la corrélation entre images d'une même séance.

### 3.3 Protocole de collecte

La collecte est réalisée avec `collect_data.py` :

- choix interactif du participant, du geste et de la session (ou passage par
  options en ligne de commande) ;
- affichage de la webcam annotée, du panneau des étapes de la chaîne et de la
  progression ;
- calibration de l'arrière-plan avec `b` (main retirée de la ROI) ;
- capture automatique toutes les 0,6 s (activée par défaut, bascule avec `a`)
  ou capture manuelle avec `s` / `Espace` ;
- capture du panneau des étapes avec `c` dans `screenshots/` ;
- variation demandée de la position dans la ROI, de la distance à la caméra
  et de l'orientation du poignet entre les images.

### 3.4 Contrôles qualité

Une silhouette n'est enregistrée que si elle satisfait les conditions
suivantes :

- main détectée et silhouette binaire 64 x 64 non vide ;
- aire du contour supérieure ou égale à 1 000 pixels ;
- taux de remplissage compris entre 3 % et 85 % ;
- rectangle englobant à au moins 2 pixels des bords de la ROI (main non
  coupée) ;
- absence de quasi-doublon : IoU inférieur à 0,96 avec les 20 dernières
  silhouettes enregistrées pour le même geste (historique rechargé à la
  reprise d'une session) ;
- nom de fichier unique au format `sXX_NNNN.png`.

En cas de refus, aucun fichier n'est écrit et l'interface affiche le motif.

### 3.5 Validation automatique du dataset

`python collect_data.py --check` parcourt le dataset sans ouvrir la webcam et
produit un résumé par participant, par geste et par session. Le dataset est
déclaré conforme si aucune erreur bloquante n'est détectée :

- participants ou classes manquants, entrées hors protocole ;
- classes ou participants incomplets (cible : 50 images par geste, tolérance
  d'équilibre de 10 images entre classes d'un même participant, au moins deux
  sessions par participant) ;
- images illisibles, dimensions autres que 64 x 64, images non binaires
  (valeurs autres que 0 et 255), silhouettes vides ;
- noms de fichiers non conformes, doublons exacts dans une classe.

Les quasi-doublons successifs (IoU supérieur ou égal à 0,98 entre deux images
consécutives d'une même classe) sont signalés comme avertissements non
bloquants.

### 3.6 Structure des fichiers

```text
dataset/
  participant_01/
    fist/        s01_0001.png ... s02_0050.png
    one_finger/  ...
    two_fingers/ ...
    open_hand/   ...
    thumbs_up/   ...
  participant_02/ ...
  participant_03/ ...   (test reserve)
```

Chaque image est une matrice `uint8` 64 x 64 à valeurs {0, 255}, sans donnée
de couleur ni visage. Les images et les modèles entraînés sont exclus du
dépôt Git et conservés dans un espace privé avec l'accord des participants.

### 3.7 État réel de la collecte

**À la date de rédaction, aucune image n'a encore été collectée** : le dossier
`dataset/` ne contient que la structure de dossiers et des fichiers
`.gitkeep`. La commande `python collect_data.py --check` affiche donc
réellement `0 / 750` images et `NON CONFORME (21 erreur(s))`, ce qui est le
comportement attendu avant collecte.

| Indicateur | Valeur réelle |
| --- | --- |
| Nombre total d'images collectées | à compléter |
| Images valides / 750 | à compléter |
| Images par participant (01 / 02 / 03) | à compléter |
| Images par geste et par participant | à compléter |
| Nombre de sessions par participant | à compléter |
| Nombre de rejets (mauvaise segmentation, quasi-doublon) | à compléter |
| Date de la collecte | à compléter |
| Conformité `collect_data.py --check` | à compléter |

### 3.8 Considérations éthiques

Les silhouettes sont des données personnelles simplifiées. Les participants
doivent être informés de l'objectif académique du projet et donner leur accord
avant la collecte. Aucune image de visage ni de couleur n'est conservée, et
les données ne sont diffusées que sous forme d'un accès privé.

## 4. Extraction des caractéristiques

### 4.1 Pixels bruts (4 096 dimensions)

La silhouette binaire 64 x 64 est aplatie en un vecteur de 64 x 64 = 4 096
valeurs, normalisées par division par 255 afin de se trouver dans l'intervalle
[0, 1]. Cette représentation conserve la position exacte de chaque pixel de
la main normalisée ; elle est simple mais sensible aux décalages résiduels et
de dimension élevée.

### 4.2 Descripteur HOG (1 764 dimensions)

Le descripteur HOG (*Histogram of Oriented Gradients*) est calculé avec
`skimage.feature.hog` et les paramètres suivants, fixés dans `config.py` :

| Paramètre | Valeur |
| --- | --- |
| `orientations` | 9 |
| `pixels_per_cell` | (8, 8) |
| `cells_per_block` | (2, 2) |
| `block_norm` | `L2-Hys` |
| `visualize` | `True` pour les figures, `False` pour les matrices |

Une image 64 x 64 pixels divisée en cellules de 8 x 8 donne 8 x 8 cellules,
soit 7 x 7 blocs de 2 x 2 cellules. Chaque bloc contient 4 cellules x 9
orientations = 36 valeurs, d'où 7 x 7 x 36 = 1 764 valeurs par silhouette. Le
HOG décrit la distribution locale des orientations de contours, ce qui le rend
moins sensible aux petites translations et à la luminosité que les pixels
bruts.

### 4.3 Matrices alignées et empreinte du dataset

`python features.py` parcourt le dataset dans un ordre déterministe et produit :

| Fichier | Contenu |
| --- | --- |
| `results/features/X_pixels.npy` | Matrice (n, 4096), `float64` |
| `results/features/X_hog.npy` | Matrice (n, 1764), `float64` |
| `results/features/y.npy` | Étiquettes entières 0 à 4 |
| `results/features/participants.npy` | Participant de chaque ligne |
| `results/features/image_paths.npy` | Chemins relatifs des images |
| `results/features/feature_metadata.json` | Classes, dimensions, paramètres, empreinte SHA-256, date |

L'empreinte SHA-256 est calculée sur les chemins relatifs et le contenu de
toutes les images : elle permet à `train.py` de vérifier que le cache de
caractéristiques correspond bien au dataset courant et de le reconstruire
sinon.

### 4.4 Visualisations HOG

Pour chacun des cinq gestes, `features.py` génère une figure juxtaposant une
silhouette réelle du dataset (première image trouvée pour le geste) et son
image HOG : `results/figures/hog_<geste>.png`, copiée dans
`screenshots/hog_<geste>.png`. **Ces figures ne peuvent être produites
qu'après la collecte réelle ; elles sont à insérer dans le rapport (section
8.4) une fois générées.**

## 5. Entraînement des modèles

### 5.1 Protocole de séparation

- Les images de `participant_01` et `participant_02` constituent l'ensemble
  d'entraînement.
- Les images de `participant_03` constituent l'ensemble de test, réservé et
  jamais utilisé pour l'entraînement ni pour le réglage des hyperparamètres.
- `train.py` vérifie que les cinq classes sont présentes dans chacun des deux
  ensembles ; il s'arrête avec une erreur sinon.
- Les métadonnées enregistrent explicitement
  `test_used_for_training_or_tuning: false` et
  `final_model_fixed_in_advance: "M4"`.

### 5.2 Modèles et hyperparamètres fixés à l'avance

| Modèle | Représentation | Classifieur | Hyperparamètres | Fichiers produits |
| --- | --- | --- | --- | --- |
| M1 | Pixels bruts (4 096) | k-NN | `n_neighbors=5` | `M1_pixels_knn.joblib` / `.json` |
| M2 | Pixels bruts (4 096) | SVM RBF | `kernel='rbf'`, `C=10`, `gamma='scale'` | `M2_pixels_svm.joblib` / `.json` |
| M3 | HOG (1 764) | k-NN | `n_neighbors=5` | `M3_hog_knn.joblib` / `.json` |
| M4 | HOG (1 764) | SVM RBF | `kernel='rbf'`, `C=10`, `gamma='scale'` | `M4_hog_svm.joblib` / `.json` |
| Final | HOG (1 764) | SVM RBF | Copie de M4 | `final_model.joblib` / `.json` |

M4 est le modèle final retenu **a priori** : ce choix ne dépend d'aucune
mesure sur le participant de test. `train.py` copie le modèle M4 entraîné et
ses métadonnées vers `final_model.joblib` et `final_model.json` (avec
`is_final_model: true`).

### 5.3 Sauvegarde, métadonnées et chargement

Chaque estimateur scikit-learn est sauvegardé avec `joblib.dump` (compression
de niveau 3) et accompagné d'un fichier JSON contenant : identifiant et nom du
modèle, type de caractéristiques, paramètres du descripteur, dimension,
classifieur et hyperparamètres, liste ordonnée des classes, date
d'entraînement (UTC), participants d'entraînement, protocole de séparation,
informations sur le dataset (nombre total d'images, d'images d'entraînement,
d'images de test réservées, décomptes par classe), empreinte du dataset et
version de scikit-learn.

Au chargement, `train.load_model_with_metadata` vérifie l'existence des deux
fichiers, la cohérence des classes avec `config.CLASSES`, la validité du type
de caractéristiques, la dimension attendue par le modèle et l'ordre des
étiquettes internes. Toute incohérence déclenche une erreur explicite.

### 5.4 Cache de caractéristiques et exécution

`python train.py` recalcule l'empreinte du dataset. Si les matrices
sauvegardées correspondent à cette empreinte et sont cohérentes, elles sont
rechargées (origine « cache ») ; sinon elles sont reconstruites et
sauvegardées (origine « reconstruit »). L'option `--rebuild-features` force la
reconstruction.

### 5.5 Résultats d'entraînement

| Élément | Valeur réelle |
| --- | --- |
| Date d'entraînement | à compléter |
| Nombre d'images d'entraînement (participants 01 + 02) | à compléter |
| Répartition par geste (entraînement) | à compléter |
| Nombre d'images réservées au test (participant 03) | à compléter |
| Taille des fichiers modèles | à compléter |
| Modèle final | M4 — HOG + SVM (RBF), fixé à l'avance |

## 6. Évaluation comparative

### 6.1 Protocole

`python evaluate.py` charge les quatre modèles et le modèle final, contrôle
leur cohérence et le respect du protocole, puis évalue M1 à M4 sur les images
de `participant_03` uniquement, dans le même ordre et avec la même fonction
d'inférence (`train.predict_gesture`). Les protections vérifient notamment :

- la cohérence entre identifiant du modèle, type de caractéristiques et
  classifieur attendus ;
- l'absence de `participant_03` dans les participants d'entraînement
  (détection de fuite) ;
- la présence de `test_used_for_training_or_tuning: false` ;
- la correspondance du fichier `final_model` avec M4 et
  `is_final_model: true` ;
- la présence des images de test et des cinq classes pour le participant de
  test.

Toute violation déclenche une erreur de protocole explicite (`EvaluationError`).

### 6.2 Métriques

Pour chaque modèle, l'évaluation calcule l'accuracy, la précision macro, le
rappel macro et le F1-score macro (moyenne non pondérée sur les cinq classes),
la matrice de confusion 5 x 5, le rapport de classification par classe, et le
temps moyen d'inférence par image en millisecondes.

Le temps d'inférence couvre l'extraction des caractéristiques et la
prédiction, mesurées avec `time.perf_counter` sur les silhouettes de test
chargées en mémoire. Un appel de préchauffage non chronométré est effectué
pour chaque modèle avant la boucle ; les images sont chargées au préalable afin
que la mesure ne soit pas polluée par les entrées/sorties disque.

### 6.3 Résultats réels sur le participant de test

> **Section à compléter après la collecte réelle et l'exécution de
> `python evaluate.py`.** Le tableau ci-dessous reprend la structure exacte du
> tableau comparatif généré dans `results/metrics/model_comparison.md` ; chaque
> cellule doit être recopiée depuis les fichiers produits, sans arrondi
> arbitraire.

| Modèle | Représentation | Classifieur | Accuracy | Précision macro | Rappel macro | F1 macro | Temps moyen (ms/image) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | Pixels bruts (4 096) | k-NN (k=5) | à compléter | à compléter | à compléter | à compléter | à compléter |
| M2 | Pixels bruts (4 096) | SVM RBF (C=10, gamma='scale') | à compléter | à compléter | à compléter | à compléter | à compléter |
| M3 | HOG (1 764) | k-NN (k=5) | à compléter | à compléter | à compléter | à compléter | à compléter |
| M4 (final) | HOG (1 764) | SVM RBF (C=10, gamma='scale') | à compléter | à compléter | à compléter | à compléter | à compléter |

| Élément | Valeur réelle |
| --- | --- |
| Nombre d'images de test (participant 03) | à compléter |
| Répartition des images de test par geste | à compléter |
| Date d'évaluation | à compléter |
| Fichiers générés | 30 fichiers dans `results/` (structure vérifiée par tests unitaires) |

### 6.4 Matrices de confusion et rapports par classe

Les matrices de confusion (effectifs, lignes = vrai geste, colonnes = geste
prédit) sont générées dans `results/confusion_matrices/` en CSV et en PNG
pour chaque modèle. Les rapports détaillés par classe sont dans
`results/metrics/classification_report_<M>.txt`.

- Matrice de confusion M1 : à compléter (insérer `confusion_matrix_M1.png`).
- Matrice de confusion M2 : à compléter (insérer `confusion_matrix_M2.png`).
- Matrice de confusion M3 : à compléter (insérer `confusion_matrix_M3.png`).
- Matrice de confusion M4 : à compléter (insérer `confusion_matrix_M4.png`).

### 6.5 Analyse pixels contre HOG

À compléter à partir des résultats réels : comparer M1 vs M3 (même classifieur
k-NN) et M2 vs M4 (même classifieur SVM) en accuracy, F1 macro et temps
d'inférence. Les valeurs chiffrées et leur interprétation doivent être
calculées à partir de `results/metrics/evaluation_metrics.json` et de
`results/metrics/evaluation_summary.md` (qui fournit déjà les écarts
automatiques).

### 6.6 Analyse k-NN contre SVM

À compléter à partir des résultats réels : comparer M1 vs M2 (pixels) et M3
vs M4 (HOG) en accuracy, F1 macro et temps d'inférence. Justifier les écarts
observés à l'aide des matrices de confusion et des exemples d'erreurs.

### 6.7 Confusions observées

À compléter à partir des matrices de confusion et des fichiers
`<M>_misclassified.json` : lister les principales paires (vrai geste → geste
prédit) et leur effectif pour chaque modèle. Les gestes proches par leur
contour (par exemple `one_finger` et `two_fingers`, ou `fist` et `thumbs_up`)
sont des candidats plausibles, mais seules les données réelles permettent de
conclure.

### 6.8 Exemples d'erreurs et interprétation qualitative

- Planches d'erreurs M1 à M4 : à compléter (insérer `misclassified_M1.png` à
  `misclassified_M4.png`).
- Graphique comparatif des métriques : à compléter (insérer
  `results/figures/comparison_metrics.png`).
- Graphique comparatif des temps d'inférence : à compléter (insérer
  `results/figures/comparison_inference_time.png`).
- Interprétation qualitative : à compléter après observation visuelle des
  silhouettes mal classées (orientation, doigts repliés, segmentation
  incomplète, etc.).

## 7. Application temps réel

### 7.1 Fonctionnement

`python app.py` charge le modèle final (`models/final_model.joblib` et
`models/final_model.json`), ouvre la webcam et exécute en boucle : lecture
d'une frame, extraction de la ROI, segmentation, contrôle de la présence de la
main, extraction des caractéristiques HOG et prédiction, stabilisation,
gestion des commandes, mise à jour du tableau de bord.

### 7.2 Interface

Le tableau de bord mesure 1300 x 660 pixels et regroupe :

- l'image webcam annotée (ROI, contour retenu, rectangle englobant) en haut à
  gauche ;
- le panneau des étapes de la chaîne (ROI, différence, masque avant/après
  morphologie, contour retenu, silhouette normalisée 64 x 64) en haut à
  droite ;
- le panneau d'état en bas à gauche : calibration, geste prédit, geste
  confirmé, votes dans la fenêtre, FPS et messages ;
- le panneau des commandes en bas à droite : dernière commande, geste actif,
  historique et compteur total.

### 7.3 Touches

| Touche | Action |
| --- | --- |
| `b` | Calibrer l'arrière-plan (main retirée de la ROI) ; réinitialise la stabilisation et réarme les commandes |
| `s` | Enregistrer une capture réelle du tableau de bord dans `screenshots/app_<horodatage>.png` |
| `q` ou `Échap` | Quitter |

### 7.4 Stabilisation par fenêtre glissante

Les cinq dernières prédictions sont conservées dans un
`collections.deque(maxlen=5)` et comptées par un `collections.Counter` :

- avant la cinquième prédiction, aucun geste n'est confirmé ;
- un geste est confirmé si au moins trois des cinq dernières prédictions sont
  identiques ; sinon aucune commande n'est déclenchée ;
- la fenêtre glisse d'une prédiction à chaque nouvelle image.

### 7.5 Absence de main

Lorsque la segmentation ne détecte aucune main, l'application affiche
« Aucune main », **n'appelle pas le classifieur**, vide l'historique de
stabilisation et réarme la commande courante. Au retour de la main, il faut
donc de nouveau cinq prédictions pour confirmer un geste.

### 7.6 Déclenchement des commandes

- Une commande n'est déclenchée qu'une seule fois par geste confirmé : tant
  que le même geste reste confirmé, aucun nouvel événement n'est émis.
- Un geste différent déclenche sa propre commande.
- Après disparition de la main (ou recalibration avec `b`), la commande est
  réarmée : le même geste peut à nouveau être déclenché après une nouvelle
  confirmation.
- Chaque déclenchement est horodaté (`HH:MM:SS`) et conservé dans
  l'historique du panneau des commandes.

### 7.7 Mesure des FPS

Un indicateur `FpsMeter` calcule une moyenne glissante sur les 30 dernières
instants de traitement. **Valeur réelle mesurée sur la machine de test : à
compléter** (indiquer processeur, résolution, modèle, FPS moyen et plage
observée).

### 7.8 Captures réelles d'application

- Application — geste `fist` (Pause) : à compléter.
- Application — geste `one_finger` (Sélectionner) : à compléter.
- Application — geste `two_fingers` (Suivant) : à compléter.
- Application — geste `open_hand` (Lecture) : à compléter.
- Application — geste `thumbs_up` (Valider) : à compléter.
- Application — absence de main (« Aucune main ») : à compléter.

## 8. Tests expérimentaux

### 8.1 Tests unitaires (résultats réels)

Les tests unitaires sont exécutés avec `python -m pytest -q`. Exécutions
réelles du 20/12/2026 sous Windows 11 avec Python 3.11.8 : **130 tests
réussis, 0 échec** (durée observée : 26 à 32 secondes selon l'exécution).

| Fichier de test | Nombre de tests | Objet |
| --- | --- | --- |
| `tests/test_preprocessing.py` | 27 | Extraction ROI par slicing, prétraitement, seuillage, morphologie, plus grand contour, normalisation 64 x 64, contrôle qualité, panneau d'étapes, erreurs caméra |
| `tests/test_features.py` | 16 | Pixels (4 096), HOG (1 764) et paramètres, découverte du dataset, empreinte, matrices alignées, sauvegarde/rechargement, visualisations HOG, CLI |
| `tests/test_train.py` | 10 | Séparation par participant, M1 à M4 et paramètres, métadonnées, modèle final M4, rejet des fuites, chargement et erreurs, prédiction, cache par empreinte, CLI |
| `tests/test_evaluate.py` | 15 | 30 livrables, métriques recalculées indépendamment, protocole et rejets, déterminisme, exemples d'erreurs, CLI |
| `tests/test_app.py` | 22 | Stabilisation 5/3, commandes uniques et réarmement, absence de main sans appel au classifieur, FPS, panneaux, tableau de bord, CLI sans modèle |
| `tests/test_collect_data.py` | 36 | Sessions et nommage, IoU et quasi-doublons, refus des mauvaises segmentations, reprise de session, validation du dataset, aides interactives, CLI |
| `tests/test_ui.py` | 4 | Translittération ASCII, panneaux texte, captures PNG uniques |
| **Total** | **130** | **130 réussis, 0 échec** |

Les tests d'intégration de l'évaluation et de l'entraînement utilisent un
mini-dataset synthétique créé dans le répertoire temporaire de pytest
(`tmp_path`). Ils valident le code (structure des fichiers, calcul des
métriques, protections du protocole) mais **ne constituent pas des résultats
expérimentaux** : les métriques obtenues sur ces fixtures ne sont pas
reportées dans ce rapport.

### 8.2 Tests physiques et fonctionnels en temps réel

Protocole à exécuter avec la webcam et les participants réels. Ne renseigner
les colonnes « Observation réelle » et « Statut » qu'après exécution.

| # | Scénario | Participant | Mode opératoire | Résultat attendu | Observation réelle | Statut |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Geste `fist` | à compléter | Calibrer avec `b`, présenter le poing fermé environ 3 s, retirer la main | « Pause » confirmée et déclenchée une seule fois | à compléter | à compléter |
| 2 | Geste `one_finger` | à compléter | Idem avec l'index levé | « Sélectionner » | à compléter | à compléter |
| 3 | Geste `two_fingers` | à compléter | Idem avec index et majeur levés | « Suivant » | à compléter | à compléter |
| 4 | Geste `open_hand` | à compléter | Idem main ouverte, doigts écartés | « Lecture » | à compléter | à compléter |
| 5 | Geste `thumbs_up` | à compléter | Idem pouce levé | « Valider » | à compléter | à compléter |
| 6 | Participant connu (entraîné) | à compléter | `participant_01` ou `participant_02` devant la caméra | Gestes reconnus et commandes déclenchées | à compléter | à compléter |
| 7 | Participant inconnu (non entraîné) | `participant_03` | Participant de test devant la caméra | Évaluer le taux de réussite et les confusions | à compléter | à compléter |
| 8 | Rotation du poignet | à compléter | Incliner la main d'environ 30 à 45 degrés | Gestes encore reconnus ou limites notées | à compléter | à compléter |
| 9 | Éloignement / rapprochement | à compléter | Varier la distance main-caméra | Silhouette valide, reconnaissance stable | à compléter | à compléter |
| 10 | Changement d'éclairage | à compléter | Allumer ou éteindre une lampe, changer de pièce | Recalibrer avec `b` puis vérifier | à compléter | à compléter |
| 11 | Changement d'arrière-plan après recalibration | à compléter | Modifier le fond, retirer la main, appuyer sur `b` | Segmentation à nouveau correcte | à compléter | à compléter |
| 12 | Absence de main | à compléter | Main hors de la ROI | « Aucune main », aucune commande, historique réinitialisé | à compléter | à compléter |
| 13 | Mesure des FPS | à compléter | Lire le FPS stabilisé sur le panneau d'état | FPS relevé et chiffré | à compléter | à compléter |

### 8.3 Synthèse des tests physiques

| Indicateur | Valeur réelle |
| --- | --- |
| Nombre de scénarios exécutés | à compléter |
| Scénarios réussis | à compléter |
| Scénarios en échec ou limites | à compléter |
| FPS moyen observé | à compléter |
| Date des essais et machine utilisée | à compléter |

### 8.4 Captures d'écran réelles

Toutes les captures doivent provenir d'exécutions réelles du programme, sans
retouche ni fabrication :

| Capture attendue dans `screenshots/` | Origine | Statut |
| --- | --- | --- |
| `pipeline_<horodatage>.png` (étapes de la chaîne) | Touche `c` dans `collect_data.py` après calibration | à compléter |
| `hog_fist.png` | `python features.py` (silhouette réelle) | à compléter |
| `hog_one_finger.png` | `python features.py` (silhouette réelle) | à compléter |
| `hog_two_fingers.png` | `python features.py` (silhouette réelle) | à compléter |
| `hog_open_hand.png` | `python features.py` (silhouette réelle) | à compléter |
| `hog_thumbs_up.png` | `python features.py` (silhouette réelle) | à compléter |
| `app_<horodatage>.png` pour chacun des cinq gestes | Touche `s` dans `app.py` au moment de la confirmation | à compléter |
| `app_<horodatage>.png` pour l'absence de main | Touche `s` dans `app.py`, main hors de la ROI | à compléter |

Emplacement pour la capture des étapes du pipeline : à compléter.

Emplacement pour les cinq figures HOG : à compléter.

Emplacement pour les captures de l'application (cinq gestes + absence de
main) : à compléter.

## 9. Limites et perspectives

### 9.1 Limites

- **Taille et diversité du dataset** : trois participants seulement, dont un
  seul pour le test ; les résultats dépendront fortement des conditions de
  collecte et ne garantissent pas une généralisation à grande échelle.
- **Arrière-plan statique** : la soustraction de fond suppose une caméra fixe
  et un arrière-plan vide ; un fond mouvant, une ombre ou un changement
  d'éclairage imposent une recalibration.
- **Sensibilité des paramètres** : seuil, flou et noyaux morphologiques sont
  réglés a priori ; un compromis existe entre suppression du bruit et
  conservation des doigts fins.
- **Une seule main et cinq gestes** : le plus grand contour est retenu ; les
  gestes sont limités aux cinq classes du protocole.
- **Commandes simulées** : les commandes sont affichées et historisées dans
  l'application mais ne pilotent pas de logiciel externe.
- **Résultats réels non encore disponibles** : tant que la collecte et les
  expérimentations ne sont pas réalisées, l'évaluation comparative, les
  captures et les tests physiques restent à compléter.

### 9.2 Perspectives

- Réaliser la collecte complète (750 images, au moins deux sessions par
  participant) puis produire les résultats réels et finaliser le rapport.
- Évaluer l'effet des paramètres de prétraitement sur les données
  d'entraînement uniquement (seuils 15, 30, 50 ; flou 3 x 3 et 5 x 5 ; noyaux
  morphologiques 3 x 3 et 5 x 5).
- Comparer d'autres descripteurs classiques (moments de Hu, profils de
  projection, formes) et une validation croisée par participant.
- Connecter les commandes à un lecteur multimédia ou à un diaporama réel.
- Ajouter un lissage temporel du masque pour réduire le scintillement de la
  segmentation.

## 10. Conclusion

Ce mini-projet a permis de concevoir une chaîne complète de reconnaissance de
gestes de la main en temps réel fondée uniquement sur des méthodes classiques
de vision artificielle et de Machine Learning. La démarche couvre la
segmentation par soustraction de fond calibrée, la normalisation des
silhouettes, l'extraction de deux descripteurs complémentaires (pixels bruts
et HOG), l'entraînement de quatre modèles selon une séparation stricte par
participant, l'évaluation comparative et l'application temps réel avec
stabilisation et gestion de l'absence de main. Le code est modulaire, testé
(130 tests unitaires réussis) et reproductible. La prochaine étape est la
collecte du dataset réel auprès des participants, suivie de l'entraînement,
de l'évaluation comparative et des tests physiques : les résultats obtenus
seront alors reportés dans les sections 3, 5, 6, 7 et 8 de ce rapport.

## 11. Liens et ressources

### 11.1 Ressources du projet

| Ressource | Lien ou emplacement |
| --- | --- |
| Dépôt Git du projet | à compléter |
| Dataset réel (privé, 750 silhouettes) | à compléter |
| Modèles entraînés (privés, `final_model.joblib` et M1 à M4) | à compléter |
| Rapport technique (version éditable) | `reports/rapport_technique.md` |
| Rapport technique (version Word) | `reports/rapport_technique.docx` |
| Document de l'énoncé | `Mini projet Vision.docx` |
| Guide d'installation et d'utilisation | `README.md` |

### 11.2 Bibliothèques et documentation

| Bibliothèque | Version | Documentation |
| --- | --- | --- |
| OpenCV (`opencv-python`) | 5.1.0.95 | https://docs.opencv.org/ |
| NumPy | 2.4.6 | https://numpy.org/doc/ |
| scikit-image | 0.26.0 | https://scikit-image.org/docs/ |
| scikit-learn | 1.9.1 | https://scikit-learn.org/stable/documentation.html |
| Matplotlib | 3.11.2 | https://matplotlib.org/stable/ |
| Joblib | 1.6.0 | https://joblib.readthedocs.io/ |
| pytest | 9.2.0 | https://docs.pytest.org/ |

### 11.3 Références

- N. Dalal et B. Triggs, « Histograms of Oriented Gradients for Human
  Detection », *Proceedings of the IEEE Conference on Computer Vision and
  Pattern Recognition (CVPR)*, 2005, p. 886-893.
- R. C. Gonzalez et R. E. Woods, *Digital Image Processing*, 4e édition,
  Pearson, 2018.
- F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal
  of Machine Learning Research*, vol. 12, 2011, p. 2825-2830.

## 12. Membres de l'équipe

| Membre | Nom et prénom | Numéro étudiant / CNE | Filière et niveau | Répartition des tâches | Signature |
| --- | --- | --- | --- | --- | --- |
| Membre 1 | à compléter | à compléter | à compléter | à compléter | à compléter |
| Membre 2 | à compléter | à compléter | à compléter | à compléter | à compléter |
| Membre 3 (si applicable) | à compléter | à compléter | à compléter | à compléter | à compléter |

Encadrant(e) : à compléter.

Date de remise : à compléter.

## Annexe A — Commandes d'exécution

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"

python collect_data.py --check      # verification du dataset
python collect_data.py              # collecte interactive
python features.py                  # matrices X_pixels, X_hog + figures HOG
python train.py                     # entrainement M1 a M4 + modele final M4
python evaluate.py                  # evaluation comparative sur participant_03
python app.py                       # application temps reel
python -m pytest -q                 # tests unitaires
python tools/generer_rapport.py     # regeneration du rapport .docx
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONIOENCODING=utf-8

python collect_data.py --check
python collect_data.py
python features.py
python train.py
python evaluate.py
python app.py
python -m pytest -q
python tools/generer_rapport.py
```

## Annexe B — Arborescence des livrables

```text
models/
  M1_pixels_knn.joblib / .json
  M2_pixels_svm.joblib / .json
  M3_hog_knn.joblib / .json
  M4_hog_svm.joblib / .json
  final_model.joblib / .json
results/
  features/
    X_pixels.npy, X_hog.npy, y.npy, participants.npy, image_paths.npy
    feature_metadata.json
  figures/
    hog_<geste>.png (x5)
    comparison_metrics.png, comparison_inference_time.png
    misclassified_M1.png ... misclassified_M4.png
  confusion_matrices/
    <M>_confusion_matrix.csv, confusion_matrix_<M>.png (M1 a M4)
  metrics/
    model_comparison.md / .csv
    evaluation_metrics.json, evaluation_summary.md
    classification_report_<M>.txt, <M>_metrics.json, <M>_misclassified.json
screenshots/
  pipeline_<horodatage>.png, hog_<geste>.png (x5), app_<horodatage>.png
reports/
  rapport_technique.md, rapport_technique.docx
```
