# Modèles entraînés

Ce dossier est **vide par défaut** : les modèles ne sont pas versionnés dans le
dépôt (fichiers `.joblib` volumineux et liés au dataset collecté). Ils sont
produits localement par `python train.py` après la collecte réelle des images.

## Fichiers générés par `train.py`

| Fichier | Contenu |
| --- | --- |
| `M1_pixels_knn.joblib` + `.json` | Pixels bruts (4 096) + k-NN (`n_neighbors=5`) |
| `M2_pixels_svm.joblib` + `.json` | Pixels bruts (4 096) + SVM RBF (`C=10`, `gamma='scale'`) |
| `M3_hog_knn.joblib` + `.json` | HOG (1 764) + k-NN (`n_neighbors=5`) |
| `M4_hog_svm.joblib` + `.json` | HOG (1 764) + SVM RBF (`C=10`, `gamma='scale'`) |
| `final_model.joblib` + `.json` | Copie de M4, modèle final choisi **a priori** |

Le `.joblib` contient l'estimateur scikit-learn entraîné sur les participants
`participant_01` et `participant_02` uniquement. Le `.json` contient les
métadonnées (type de caractéristiques, paramètres HOG, paramètres du
classifieur, classes, date d'entraînement, informations sur le dataset,
empreinte SHA-256, protocole de séparation). Pour le modèle final,
`is_final_model` vaut `true`.

`participant_03` n'intervient ni dans l'entraînement ni dans le réglage des
hyperparamètres. Voir `README.md` à la racine du projet et `ACCES_PRIVE_DRIVE.md`
pour la procédure d'accès privé aux fichiers `.joblib` via Google Drive.
