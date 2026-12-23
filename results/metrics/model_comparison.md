| Modèle | Représentation | Classificateur | Accuracy | Précision macro | Rappel macro | F1 macro | Temps moyen (ms/image) |
|---|---|---|---:|---:|---:|---:|---:|
| M1 | Pixels bruts (4096) | k-NN (k=5) | 0.6920 | 0.7576 | 0.6920 | 0.6793 | 4.4199 |
| M2 | Pixels bruts (4096) | SVM RBF (C=10, gamma='scale') | 0.8480 | 0.8653 | 0.8480 | 0.8480 | 2.0155 |
| M3 | HOG (1764) | k-NN (k=5) | 0.7920 | 0.8365 | 0.7920 | 0.7720 | 5.7176 |
| M4 (final) | HOG (1764) | SVM RBF (C=10, gamma='scale') | 0.8560 | 0.8755 | 0.8560 | 0.8534 | 3.3054 |
