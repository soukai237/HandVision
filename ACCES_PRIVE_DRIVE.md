# Accès privé — dataset et modèles binaires via Google Drive

Ce document décrit l'organisation, les conditions d'accès et la procédure de récupération du **dataset réel** (750 silhouettes) et des **modèles binaires entraînés** (`.joblib`) du projet **HandVision — Reconnaissance de gestes de la main en temps réel** (ENIAD Berkane, Université Mohammed Ier, Oujda, année universitaire 2026/2027).

Ces ressources sont **volontairement exclues du dépôt Git public** afin de ne pas alourdir le dépôt et de préserver la confidentialité des données personnelles. Elles peuvent être mises à disposition via un espace **Google Drive privé**, en accès restreint et en lecture seule, uniquement après validation par les auteurs ou l'encadrant.

- **Dépôt public** : <https://github.com/soukai237/HandVision>
- **Auteurs** : Ahmadou Soukairadjou et El Moustapha Sidi El Moctar
- **Encadrant** : Ali El Habchi
- **Rapport technique** : [`reports/technical_report/main.pdf`](reports/technical_report/main.pdf) (99 pages)

---

## 1. Ressources concernées

### 1.1 Dataset réel

| Caractéristique | Valeur |
| --- | --- |
| Contenu | 750 silhouettes binaires `64 × 64` (`uint8`, valeurs `{0, 255}`) |
| Organisation | 3 participants × 5 gestes × 50 images |
| Participants | `participant_01`, `participant_02` (entraînement) ; `participant_03` (test réservé) |
| Gestes | `fist`, `one_finger`, `two_fingers`, `open_hand`, `thumbs_up` |
| Nommage | `sXX_NNNN.png` (`sXX` = session, `NNNN` = numéro séquentiel) |
| Taille | 344 131 octets pour les 750 images PNG (environ 0,33 Mo) |
| Empreinte SHA-256 du dataset | `5997f79f0978d62eb8871631dcd8e636d7ddffbb37894851aa7c063d9599dbd7` |

Arborescence attendue après téléchargement :

```text
dataset/
├── README.md
├── duplicates_report.csv
├── participant_01/
│   ├── fist/
│   ├── one_finger/
│   ├── two_fingers/
│   ├── open_hand/
│   └── thumbs_up/
├── participant_02/
│   └── ...
└── participant_03/
    └── ...
```

Les images sont des silhouettes binaires anonymisées : aucune image couleur, aucun visage et aucune donnée nominative ne sont stockés. Chaque participant porte un identifiant anonyme (`participant_01` à `participant_03`).

### 1.2 Modèles binaires entraînés

Les fichiers `.joblib` sont produits par `train.py` à partir du dataset ci-dessus. Les métadonnées JSON correspondantes sont déjà présentes dans le dépôt public (`models/*.json`), de même que `models/README.md`.

| Fichier binaire | Modèle | Taille (octets) | SHA-256 |
| --- | --- | ---: | --- |
| `M1_pixels_knn.joblib` | M1 — pixels bruts + k-NN | 267 322 | `f52af358dd41b374ef961af27ac700fff9c5573db03aebd33b679e6e9b985823` |
| `M2_pixels_svm.joblib` | M2 — pixels bruts + SVM RBF | 235 532 | `601ad3fc4b96099c8ee7bc741d323dd040def26bf88a6d1a2bf0963da37354cd` |
| `M3_hog_knn.joblib` | M3 — HOG + k-NN | 593 035 | `d29d007bb18420b360ba89ce8b06c9ee388f9278e261158ae3a08dcce47a077a` |
| `M4_hog_svm.joblib` | M4 — HOG + SVM RBF | 498 903 | `5d3e9b4920e78939646d536c59f13f9ffa18e93892b057786c4af7b92b6579f3` |
| `final_model.joblib` | Modèle final (copie de M4) | 498 903 | `5d3e9b4920e78939646d536c59f13f9ffa18e93892b057786c4af7b92b6579f3` |

Total des cinq fichiers binaires : **2 093 695 octets** (environ 2,0 Mo). `final_model.joblib` est identique octet pour octet à `M4_hog_svm.joblib`, comme attendu par le protocole du projet.

> Les métadonnées `models/*.json` sont versionnées dans Git ; seuls les fichiers binaires `.joblib` sont à récupérer via le Drive. Il est inutile de les redéposer dans le Drive.

---

## 2. Lien de partage Google Drive

Le dataset réel et les modèles binaires sont regroupés dans un dossier Google Drive unique, à consulter en lecture seule :

| Ressource | Lien Google Drive | Accès recommandé |
| --- | --- | --- |
| Dataset réel (750 silhouettes) et modèles binaires (`.joblib`) | <https://drive.google.com/drive/folders/1bskVTG1Yf-TpL1r-KIEgn3hwl36wTfHp?usp=sharing> | Restreint — lecture seule |

Organisation conseillée dans Google Drive :

```text
HandVision_prive/
├── dataset/
│   ├── participant_01/
│   ├── participant_02/
│   └── participant_03/
└── models/
    ├── M1_pixels_knn.joblib
    ├── M2_pixels_svm.joblib
    ├── M3_hog_knn.joblib
    ├── M4_hog_svm.joblib
    └── final_model.joblib
```

Paramètres de partage recommandés :

- dossier parent unique `HandVision_prive` avec deux sous-dossiers (`dataset`, `models`) ;
- accès **restreint** aux adresses e-mail des personnes concernées (encadrant, jury, évaluation) ;
- rôle **Lecteur** uniquement (pas d'édition ni de commentaire) ;
- désactiver le téléchargement, la copie et l'impression si l'établissement le permet ;
- ne jamais utiliser l'option « Tout utilisateur disposant du lien » pour les données personnelles ;
- ne pas déposer `.env`, de clés API, de captures brutes de la webcam avec visage ou de secrets dans le Drive.

---

## 3. Procédure de demande d'accès

L'accès au dataset et aux modèles binaires est **optionnel et conditionné à une demande motivée** :

1. contacter les auteurs ou l'encadrant par le canal privé convenu (message à l'encadrant, demande via le dépôt GitHub sans détail sensible, ou rendez-vous académique) ;
2. préciser l'identité, l'organisme, le cadre d'utilisation (évaluation académique, jury, reproduction scientifique) et la durée de conservation souhaitée ;
3. après accord des auteurs et de l'encadrant, recevoir le lien Google Drive en lecture seule ;
4. ne transmettre ce lien à aucun tiers et ne republier ni les images ni les modèles sur un espace public.

Les données sont fournies dans un cadre strictement **académique et non commercial**. Les participants ont donné leur accord pour la collecte de silhouettes anonymisées ; toute demande de suppression ou d'information peut être adressée aux auteurs.

---

## 4. Installation locale après téléchargement

Copier le dossier `dataset/` et les cinq fichiers `models/*.joblib` dans le projet en respectant l'arborescence existante :

```text
visions/
├── dataset/
├── models/
│   ├── M1_pixels_knn.joblib
│   ├── M2_pixels_svm.joblib
│   ├── M3_hog_knn.joblib
│   ├── M4_hog_svm.joblib
│   └── final_model.joblib
├── config.py
├── pyproject.toml
└── ...
```

Les fichiers `models/*.json` et `dataset/README.md` sont déjà présents dans le dépôt Git : il n'est pas nécessaire de les télécharger depuis le Drive. La commande suivante vérifie la structure et la validité du dataset sans ouvrir de webcam :

```powershell
poetry run python collect_data.py --check
```

Résultat attendu : `CONFORME (0 erreur(s), 0 avertissement(s))` pour les **750 images**.

Vérifier ensuite le chargement des modèles réels et la cohérence des métadonnées :

```powershell
poetry run poe test-models
```

Résultat attendu : **9 tests réussis** (les tests sont ignorés proprement si les fichiers `.joblib` sont absents).

---

## 5. Vérification d'intégrité

### 5.1 Nombre d'images et empreintes des modèles (PowerShell)

```powershell
(Get-ChildItem dataset -Recurse -Filter *.png).Count          # doit afficher 750
Get-FileHash models\*.joblib -Algorithm SHA256
```

### 5.2 Équivalent Linux / macOS

```bash
find dataset -name '*.png' | wc -l                             # doit afficher 750
sha256sum models/*.joblib
```

Comparer les empreintes des `.joblib` avec le tableau de la section 1.2. Pour le dataset, l'empreinte globale utilisée par la chaîne de caractéristiques est celle de `results/features/feature_metadata.json` ; elle doit rester `5997f79f0978d62eb8871631dcd8e636d7ddffbb37894851aa7c063d9599dbd7` si les images n'ont pas été modifiées.

---

## 6. Vérification avant diffusion (checklist)

- [ ] Dossier `HandVision_prive` créé avec les sous-dossiers `dataset/` et `models/`.
- [ ] 750 images PNG présentes, réparties équitablement (50 par geste et par participant).
- [ ] Cinq fichiers `.joblib` présents ; `final_model.joblib` identique à `M4_hog_svm.joblib`.
- [x] Lien Google Drive inséré dans la section 2.
- [ ] Partage configuré en accès restreint, lecture seule.
- [ ] Aucun fichier `.env`, clé API, capture avec visage ou secret dans le Drive.
- [ ] `poetry run python collect_data.py --check` conforme.
- [ ] `poetry run poe test-models` : 9 tests réussis.
- [ ] Empreintes SHA-256 vérifiées.
- [ ] Destinataires informés des conditions d'utilisation et de non-rediffusion.

---

## 7. Remarques

- Le dataset et les modèles binaires restent disponibles localement dans l'environnement de reproduction du projet ; le dépôt Git ne contient que le code, les tests, les métadonnées JSON, les résultats d'évaluation et les captures du tableau de bord.
- En cas de régénération complète du dataset et des modèles, les empreintes et tailles peuvent évoluer ; mettre à jour ce document et les métadonnées JSON en conséquence.
- Pour toute question sur la confidentialité ou la suppression des données, contacter les auteurs du projet ou l'encadrant.
