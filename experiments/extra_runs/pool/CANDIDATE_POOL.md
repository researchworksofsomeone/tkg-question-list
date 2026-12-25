# Candidate restriction and a common candidate pool (from the saved dumps; test, time-aware filtered MRR x100)

Ours = 4-seed closure ensemble (z-combination, before the newcomer layer); an answer outside our candidate pool gets RR 0. Pool = union of the 4 seeds' candidates. Baseline full = its own ranking over all entities. Baseline on our pool = its scores ranked only over our pool (filtered, ties half; answers outside the pool get 0, exactly as ours); exact when the answer is in the baseline's dumped top-k (FreqDiff 500, CognTKE 100), otherwise bounded, shown as lo-hi. Hybrid = ours on the pool, then the baseline's order over the remaining entities for excluded answers (a full-entity predictor). FreqDiff: best-valid checkpoint of one reproduction run; CognTKE: ICEWS14 seed 2, ICEWS05-15 seed 0. Script: pool2.py.

## Summary (all test questions)

| dataset | recall of our pool | ours | baseline | baseline full | baseline on excluded answers | baseline on our pool | ours + baseline back-off (hybrid) |
|---|---|---|---|---|---|---|---|
| ICEWS14 | 89.5% | 47.82 | FreqDiff | 44.26 | 1.53 | 44.33-44.34 | 47.83 |
| ICEWS14 | 89.5% | 47.82 | CognTKE | 45.68 | 0.20 | 45.70-46.36 | 47.83 |
| ICEWS18 | 86.8% | 35.61 | FreqDiff | 33.00 | 1.05 | 33.05-33.07 | 35.62 |
| ICEWS05-15 | 93.2% | 53.53 | FreqDiff | 48.29 | 0.90 | 48.64-48.71 | 53.53 |
| ICEWS05-15 | 93.2% | 53.53 | CognTKE | 49.68 | 0.22 | 49.71-49.77 | 53.53 |

## By witness level


### ICEWS14, FreqDiff

| level | share | recall | ours (all) | ours (included) | baseline (all) | baseline (included) | baseline (excluded) | baseline on our pool | hybrid |
|---|---|---|---|---|---|---|---|---|---|
| W3 | 52.4% | 100.0% | 72.74 | 72.74 | 66.69 | 66.69 | - | 66.82 | 72.74 |
| W2 | 22.0% | 99.9% | 35.52 | 35.55 | 33.86 | 33.89 | 0.41 | 34.14-34.16 | 35.52 |
| W1 | 17.5% | 73.5% | 8.73 | 11.88 | 8.83 | 11.59 | 1.19 | 8.95-8.98 | 8.77 |
| W0 | 6.1% | 36.9% | 6.56 | 17.76 | 5.20 | 11.00 | 1.80 | 4.36-4.40 | 6.60 |
| Wn | 2.0% | 0.7% | 0.00 | 0.35 | 1.78 | 0.03 | 1.79 | 0.00 | 0.08 |
| all | 100.0% | 89.5% | 47.82 | 53.45 | 44.26 | 49.29 | 1.53 | 44.33-44.34 | 47.83 |

### ICEWS14, CognTKE

| level | share | recall | ours (all) | ours (included) | baseline (all) | baseline (included) | baseline (excluded) | baseline on our pool | hybrid |
|---|---|---|---|---|---|---|---|---|---|
| W3 | 52.4% | 100.0% | 72.74 | 72.74 | 71.03 | 71.03 | - | 71.03 | 72.74 |
| W2 | 22.0% | 99.9% | 35.52 | 35.55 | 35.02 | 35.05 | 0.43 | 35.01-35.05 | 35.52 |
| W1 | 17.5% | 73.5% | 8.73 | 11.88 | 4.45 | 5.94 | 0.31 | 4.52-5.30 | 8.73 |
| W0 | 6.1% | 36.9% | 6.56 | 17.76 | 0.25 | 0.44 | 0.14 | 0.32-8.84 | 6.56 |
| Wn | 2.0% | 0.7% | 0.00 | 0.35 | 0.03 | 0.03 | 0.03 | 0.00 | 0.00 |
| all | 100.0% | 89.5% | 47.82 | 53.45 | 45.68 | 51.04 | 0.20 | 45.70-46.36 | 47.83 |

### ICEWS18, FreqDiff

| level | share | recall | ours (all) | ours (included) | baseline (all) | baseline (included) | baseline (excluded) | baseline on our pool | hybrid |
|---|---|---|---|---|---|---|---|---|---|
| W3 | 50.4% | 99.8% | 57.43 | 57.52 | 51.29 | 51.37 | 0.41 | 51.43 | 57.43 |
| W2 | 23.4% | 98.6% | 23.12 | 23.44 | 23.54 | 23.86 | 0.53 | 23.77-23.78 | 23.12 |
| W1 | 20.1% | 60.3% | 5.53 | 9.16 | 6.94 | 10.84 | 1.00 | 6.84-6.86 | 5.58 |
| W0 | 4.7% | 27.3% | 2.82 | 10.32 | 4.70 | 14.10 | 1.17 | 4.12-4.15 | 2.87 |
| Wn | 1.4% | 2.1% | 0.01 | 0.32 | 1.17 | 0.95 | 1.18 | 0.03 | 0.09 |
| all | 100.0% | 86.8% | 35.61 | 41.00 | 33.00 | 37.84 | 1.05 | 33.05-33.07 | 35.62 |

### ICEWS05-15, FreqDiff

| level | share | recall | ours (all) | ours (included) | baseline (all) | baseline (included) | baseline (excluded) | baseline on our pool | hybrid |
|---|---|---|---|---|---|---|---|---|---|
| W3 | 68.4% | 99.8% | 69.35 | 69.46 | 62.52 | 62.62 | 1.48 | 62.90-62.96 | 69.35 |
| W2 | 17.9% | 98.6% | 29.96 | 30.37 | 27.25 | 27.61 | 1.08 | 27.73-27.83 | 29.96 |
| W1 | 11.3% | 59.3% | 5.65 | 9.52 | 5.34 | 8.38 | 0.90 | 5.42-5.54 | 5.69 |
| W0 | 2.0% | 30.7% | 5.96 | 19.37 | 3.19 | 8.73 | 0.73 | 3.00-3.07 | 5.99 |
| Wn | 0.5% | 0.6% | 0.01 | 2.37 | 1.12 | 1.33 | 1.12 | 0.01 | 0.08 |
| all | 100.0% | 93.2% | 53.53 | 57.45 | 48.29 | 51.76 | 0.90 | 48.64-48.71 | 53.53 |

### ICEWS05-15, CognTKE

| level | share | recall | ours (all) | ours (included) | baseline (all) | baseline (included) | baseline (excluded) | baseline on our pool | hybrid |
|---|---|---|---|---|---|---|---|---|---|
| W3 | 68.4% | 99.8% | 69.35 | 69.46 | 64.54 | 64.65 | 0.71 | 64.56-64.58 | 69.35 |
| W2 | 17.9% | 98.6% | 29.96 | 30.37 | 29.00 | 29.39 | 0.34 | 29.02-29.11 | 29.96 |
| W1 | 11.3% | 59.3% | 5.65 | 9.52 | 3.20 | 5.20 | 0.27 | 3.21-3.54 | 5.66 |
| W0 | 2.0% | 30.7% | 5.96 | 19.37 | 0.07 | 0.10 | 0.05 | 0.34-0.56 | 5.96 |
| Wn | 0.5% | 0.6% | 0.01 | 2.37 | 0.02 | 0.02 | 0.02 | 0.01 | 0.01 |
| all | 100.0% | 93.2% | 53.53 | 57.45 | 49.68 | 53.30 | 0.22 | 49.71-49.77 | 53.53 |
