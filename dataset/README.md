# Dataset de silhouettes (données personnelles)

Ce dossier est **vide par défaut** : aucune image n'est fournie dans le dépôt.
Les silhouettes sont collectées avec `collect_data.py` auprès de volontaires
réels (webcam), après accord, puis stockées ici. Aucune image artificielle n'est
générée pour le dataset du projet.

## Arborescence attendue

```text
dataset/
├── participant_01/
│   ├── fist/        s01_0001.png, s01_0002.png, ..., s02_0050.png
│   ├── one_finger/
│   ├── two_fingers/
│   ├── open_hand/
│   └── thumbs_up/
├── participant_02/
│   └── ... (même structure)
└── participant_03/   (réservé au test, jamais utilisé pour l'entraînement)
    └── ... (même structure)
```

- Chaque image est une silhouette binaire `64 x 64` (0 ou 255), noir sur fond
  noir, produite par la chaîne de segmentation du projet.
- Nom de fichier : `sXX_NNNN.png` (`sXX` = session, `NNNN` = numéro séquentiel).
- Cible : 3 participants x 5 gestes x 50 images = 750 images, réparties sur au
  moins 2 sessions distinctes par participant.
- `participant_01` et `participant_02` servent à l'entraînement,
  `participant_03` est réservé à l'évaluation finale.

## Vérifier la conformité

```powershell
python collect_data.py --check
```

Les images du dataset et les modèles entraînés sont ignorés par Git
(`.gitignore`) : partagez-les via un dépôt ou un espace privé, avec l'accord
des participants. Voir `README.md` à la racine pour le protocole de collecte et
`ACCES_PRIVE_DRIVE.md` pour la procédure d'accès privé via Google Drive.
