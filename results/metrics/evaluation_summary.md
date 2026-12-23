# Résumé de l'évaluation comparative

- Date de génération (UTC) : 2026-12-21T20:37:26+00:00
- Participants de test (jamais utilisés à l'entraînement) : participant_03
- Nombre d'images de test : 250
- Modèle final fixé à l'avance : M4 (HOG + SVM (RBF))
- Portée du temps mesuré : extraction des caractéristiques + prédiction (images déjà chargées, un appel de préchauffage non chronométré par modèle).

## Tableau comparatif

| Modèle | Représentation | Classificateur | Accuracy | Précision macro | Rappel macro | F1 macro | Temps moyen (ms/image) |
|---|---|---|---:|---:|---:|---:|---:|
| M1 | Pixels bruts (4096) | k-NN (k=5) | 0.6920 | 0.7576 | 0.6920 | 0.6793 | 4.4199 |
| M2 | Pixels bruts (4096) | SVM RBF (C=10, gamma='scale') | 0.8480 | 0.8653 | 0.8480 | 0.8480 | 2.0155 |
| M3 | HOG (1764) | k-NN (k=5) | 0.7920 | 0.8365 | 0.7920 | 0.7720 | 5.7176 |
| M4 (final) | HOG (1764) | SVM RBF (C=10, gamma='scale') | 0.8560 | 0.8755 | 0.8560 | 0.8534 | 3.3054 |

## Analyse automatique des écarts

### Effet de la représentation (pixels bruts vs HOG)
- Avec k-NN : HOG - pixels (M3 - M1) : accuracy +0.1000 pt, F1 macro +0.0926 pt, temps +1.2976 ms (1.29 x).
- Avec SVM : HOG - pixels (M4 - M2) : accuracy +0.0080 pt, F1 macro +0.0054 pt, temps +1.2899 ms (1.64 x).

### Effet du classifieur (k-NN vs SVM)
- Sur pixels bruts : SVM - k-NN (M2 - M1) : accuracy +0.1560 pt, F1 macro +0.1687 pt, temps -2.4044 ms (0.46 x).
- Sur HOG : SVM - k-NN (M4 - M3) : accuracy +0.0640 pt, F1 macro +0.0814 pt, temps -2.4122 ms (0.58 x).

### Meilleures valeurs observées
- Accuracy la plus élevée : M4 (0.8560).
- F1 macro le plus élevé : M4 (0.8534).
- Temps moyen le plus faible : M2 (2.0155 ms/image).

### Principales confusions et erreurs
#### M1 - Pixels bruts + k-NN
- Confusions (vrai -> prédit, effectif) : thumbs_up -> fist (26), open_hand -> two_fingers (22), two_fingers -> one_finger (17), one_finger -> fist (5), thumbs_up -> one_finger (4).
- Erreurs : 77 / 250 images (accuracy = 0.6920).
  - `participant_03/one_finger/s01_0004.png` : vrai = one_finger, prédit = fist.
  - `participant_03/one_finger/s01_0005.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0007.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0008.png` : vrai = one_finger, prédit = fist.
  - `participant_03/one_finger/s01_0029.png` : vrai = one_finger, prédit = fist.
  - ... et 72 autre(s) erreur(s) dans `M1_misclassified.json`.

#### M2 - Pixels bruts + SVM (RBF)
- Confusions (vrai -> prédit, effectif) : thumbs_up -> fist (15), two_fingers -> one_finger (10), one_finger -> fist (4), one_finger -> thumbs_up (2), one_finger -> two_fingers (2).
- Erreurs : 38 / 250 images (accuracy = 0.8480).
  - `participant_03/fist/s01_0015.png` : vrai = fist, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0005.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0007.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0008.png` : vrai = one_finger, prédit = fist.
  - `participant_03/one_finger/s01_0029.png` : vrai = one_finger, prédit = fist.
  - ... et 33 autre(s) erreur(s) dans `M2_misclassified.json`.

#### M3 - HOG + k-NN
- Confusions (vrai -> prédit, effectif) : thumbs_up -> fist (29), two_fingers -> one_finger (8), thumbs_up -> one_finger (7), one_finger -> fist (4), one_finger -> thumbs_up (2).
- Erreurs : 52 / 250 images (accuracy = 0.7920).
  - `participant_03/fist/s02_0022.png` : vrai = fist, prédit = one_finger.
  - `participant_03/one_finger/s01_0005.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0007.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0008.png` : vrai = one_finger, prédit = fist.
  - `participant_03/one_finger/s01_0029.png` : vrai = one_finger, prédit = fist.
  - ... et 47 autre(s) erreur(s) dans `M3_misclassified.json`.

#### M4 - HOG + SVM (RBF)
- Confusions (vrai -> prédit, effectif) : thumbs_up -> fist (20), one_finger -> fist (4), two_fingers -> one_finger (4), one_finger -> thumbs_up (3), one_finger -> two_fingers (3).
- Erreurs : 36 / 250 images (accuracy = 0.8560).
  - `participant_03/fist/s01_0015.png` : vrai = fist, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0005.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0007.png` : vrai = one_finger, prédit = thumbs_up.
  - `participant_03/one_finger/s01_0008.png` : vrai = one_finger, prédit = fist.
  - `participant_03/one_finger/s01_0012.png` : vrai = one_finger, prédit = two_fingers.
  - ... et 31 autre(s) erreur(s) dans `M4_misclassified.json`.

## Interprétation qualitative (à compléter à partir des figures réelles)

Les paragraphes d'interprétation doivent s'appuyer sur les erreurs réelles ci-dessus, les matrices de confusion (`results/confusion_matrices/`) et les planches de silhouettes mal classées (`results/figures/misclassified_*.png`). Les causes avancées doivent être vérifiées visuellement sur ces images ; aucun résultat n'est simulé.
