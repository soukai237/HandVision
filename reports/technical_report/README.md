# Rapport technique — guide de compilation et de régénération

Ce dossier contient la source et le PDF du rapport technique faisant foi pour le
mini-projet de Vision artificielle : **Reconnaissance de gestes de la main en
temps réel** (ENIAD Berkane, Université Mohammed Premier).

Le document de référence est **`main.pdf`**, compilé à partir de `main.tex`. Les
anciens rapports `reports/rapport_technique.md` et
`reports/rapport_technique.docx` sont des documents historiques antérieurs à
l'état vérifié du projet ; ils ne servent pas de source de vérité (voir
`AUDIT_PROJET.md`).

## Arborescence du dossier

```text
reports/technical_report/
├── main.tex                 # document maître LaTeX (préambule, inclusions, bibliographie)
├── main.pdf                 # rapport compilé
├── README.md                # ce guide
├── AUDIT_PROJET.md          # audit des artefacts et des divergences documentaires
├── references.bib           # références bibliographiques
├── frontmatter/             # couverture, résumés, acronymes et conventions
├── chapters/                # chapitres 1 à 10
├── appendices/              # annexes A à D
├── tables/                  # tableaux réutilisables importés par les chapitres
├── figures/                 # figures du rapport (copies conformes et graphiques générés)
│   ├── application/         # copies des 6 captures réelles du tableau de bord
│   ├── dataset/             # exemples, taux de remplissage, HOG, IoU (générés)
│   ├── pipeline/            # copies des 5 captures réelles du panneau d'étapes
│   └── results/             # métriques, matrices de confusion, erreurs (copies/générés)
└── tools/
    └── generate_figures.py  # génération des figures à partir des artefacts réels
```

## Prérequis

- **Python 3.11** avec les dépendances du projet (`requirements.txt` à la racine)
  pour régénérer les figures : `numpy`, `opencv-python`, `scikit-image`,
  `matplotlib`, ainsi que les données et résultats réels du projet.
- **Distribution LaTeX** fournissant `pdflatex` et `bibtex` (TinyTeX, TeX Live ou
  MiKTeX) avec les paquets chargés dans `main.tex` : `babel` (français),
  `newtxtext`/`newtxmath`, `tcolorbox`, `tikz`, `algorithm2e`, `booktabs`,
  `tabularx`, `longtable`, `caption`, `natbib`, `hyperref`, etc.
- Sur la machine de vérification, TinyTeX est installé dans
  `%APPDATA%\TinyTeX\bin\windows` ; ajouter ce dossier au `PATH` ou appeler
  `pdflatex` et `bibtex` par leur chemin complet si nécessaire.

## Régénérer les figures

Depuis **la racine du projet** :

```powershell
python reports\technical_report\tools\generate_figures.py
```

Le script :

- copie sans les modifier les figures et captures déjà produites par le projet
  (figures comparatives et planches d'erreurs de `results/figures/`, matrices de
  confusion de `results/confusion_matrices/`, captures `app_*` et `pipeline_*`
  de `screenshots/`) ;
- régénère les graphiques d'analyse et les exemples HOG à partir du dataset réel
  et de `results/metrics/evaluation_metrics.json` et
  `results/metrics/*_misclassified.json` ;
- n'invente aucune image, aucun exemple ni aucune métrique.

Il nécessite donc le dataset collecté (750 images) et les résultats d'évaluation
réels (`results/metrics/evaluation_metrics.json` et
`results/metrics/*_misclassified.json`). Les figures sont écrites dans
`reports/technical_report/figures/`.

## Compiler le rapport

Depuis le dossier `reports/technical_report/` :

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

La séquence est volontairement répétée : `bibtex` produit la bibliographie, puis
les deux dernières passes `pdflatex` stabilisent la table des matières, les
listes, les renvois et le compteur `LastPage` du pied de page. Le résultat est
`main.pdf`. En cas d'échec, consulter `main.log`.

Commande équivalente sous Linux/macOS :

```bash
cd reports/technical_report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Contenu du rapport

- **Chapitres 1 à 10** : introduction, fondements théoriques, conception et
  architecture, chaîne de vision, dataset, caractéristiques et modèles,
  apprentissage et évaluation, application temps réel, tests/limites/
  perspectives, conclusion.
- **Annexes A à D** : inventaire des fichiers et artefacts, commandes de
  reproduction, compléments visuels, champs à compléter et note documentaire.
- **Annexe D et `tables/placeholders.tex`** : recensement explicite des
  informations absentes des sources (identité des membres, encadrant, année
  universitaire à confirmer, liens du dépôt Git et des données/modèles privés).
  Conformément à l'exigence de stricte vérité documentaire, aucune de ces
  informations n'est inventée ; elles apparaissent en orange avec le mécanisme
  `\placeholder{...}` ou sont signalées comme absentes.

## Avant le dépôt officiel

1. Renseigner sur la page de couverture (`frontmatter/cover.tex`) les noms des
   membres du groupe, le nom de l'encadrant(e) et l'année universitaire.
2. Mettre à jour les métadonnées PDF dans `main.tex` (`pdfauthor`,
   éventuellement `pdftitle`) pour qu'elles correspondent à la couverture.
3. Ajouter les liens demandés par l'énoncé : dépôt Git, accès privé au dataset
   et aux modèles sauvegardés. Ces liens sont absents du dossier de travail et
   ne doivent pas être inventés ; mettre à jour l'annexe D et la conclusion en
   conséquence.
4. Recompiler avec la séquence ci-dessus et vérifier qu'il ne reste ni renvoi
   non résolu, ni citation manquante, ni avertissement bloquant dans `main.log`.
5. Ne pas utiliser `reports/rapport_technique.md` ni
   `reports/rapport_technique.docx` comme document final : ils contiennent des
   états antérieurs et des champs « à compléter » (voir `AUDIT_PROJET.md`).

## Vérifications associées

Les commandes de contrôle du projet sont décrites dans l'annexe B du rapport :

```powershell
python -m pytest -q
python collect_data.py --check
```

Elles ne modifient pas le rapport ni les artefacts expérimentaux. Les écarts
documentaires relevés entre les anciens fichiers et l'état vérifié sont
consignés dans `AUDIT_PROJET.md`.
