# Résultats de la recherche

30 questions, 395 passages, modèle intfloat/multilingual-e5-small

| Mode | Hit@1 | Hit@5 | MRR@10 | Bon document @1 |
|---|---|---|---|---|
| bm25 | 0.67 | 0.97 | 0.77 | 0.90 |
| dense | 0.63 | 0.93 | 0.77 | 0.90 |
| hybrid | 0.80 | 0.97 | 0.86 | 1.00 |

## Seuil hors périmètre (cosinus du meilleur passage)

Dans le périmètre : min 0.809, moyenne 0.868
Hors périmètre : max 0.847, moyenne 0.817

| Seuil | Hors périmètre bloquées | Dans le périmètre bloquées à tort |
|---|---|---|
| 0.78 | 10% | 0% |
| 0.79 | 20% | 0% |
| 0.80 | 30% | 0% |
| 0.81 | 40% | 3% |
| 0.82 | 50% | 3% |
| 0.83 | 60% | 3% |
| 0.84 | 70% | 3% |
| 0.85 | 100% | 10% |
| 0.86 | 100% | 37% |
| 0.87 | 100% | 53% |
