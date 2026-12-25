# Numbers from saved per-question outputs (no new training)
Code: not_in_paper/age_regularity/lawr_cond.py (+ wg.py, run_1418.py, run_0515.py, run_g.py); raw JSON: extra_runs/lawr_{ds}.json.
Levels from ALL facts strictly before t (with inverses). Wn = answer entity never seen before t; W0 = seen but not within 2 hops.
Slopes: x100 MRR per doubling of W3 repeat age (time steps; GDELT step = 15 min). 95% CIs: time-step-block bootstrap, 300 resamples.
Joint: log2 age + log2 count + log2(1+subject activity) + relation FE + time-step FE.
Matched (NEW definition, recomputed for every row): slope with relation x count-bin x activity-quartile stratum fixed effects (pooled within-stratum OLS; count bin = floor(log2 count) capped at 8). The earlier matched column used a definition whose script was lost.
CV MSE: 5-fold, folds = blocks of test time steps; linear / piecewise-linear (hinge at the median) / saturating a+b*exp(-c x) in log2 age.
Alignment checks: GDELT ours (positional) vs FreqDiff best-of-K arrays (positional per time step): per-step counts equal on all 348 steps; per-question RR correlation 0.82 vs 0.01 after a within-step shuffle; GDELT shares equal the earlier witness_law run exactly.

### ICEWS14  (n=14742; shares W3/W2/W1/W0/Wn = 52.4 / 22.0 / 17.5 / 6.1 / 2.0)
| model | MRR | W3 / W2 / W1 / W0 / Wn MRR | marginal | joint | matched | CV MSE lin / pw / sat |
|---|---|---|---|---|---|---|
| ours_seed0 | 47.46 | 72.5 / 34.6 / 8.5 / 6.6 / 0.0 | -5.90 [-6.15, -5.64] | -5.16 [-5.54, -4.86] | -5.51 [-6.02, -5.12] | 0.1063 / 0.1062 / 0.1062 |
| freqdiff | 44.26 | 66.7 / 33.9 / 8.8 / 5.2 / 1.8 | -4.98 [-5.27, -4.74] | -3.73 [-4.06, -3.43] | -4.01 [-4.42, -3.60] | 0.1401 / 0.1401 / 0.1401 |
| cogntke_seed2 | 45.68 | 71.0 / 35.0 / 4.5 / 0.3 / 0.0 | -5.48 [-5.77, -5.22] | -4.47 [-4.83, -4.17] | -4.81 [-5.30, -4.45] | 0.1140 / 0.1141 / 0.1140 |

### ICEWS18  (n=99090; shares W3/W2/W1/W0/Wn = 50.4 / 23.4 / 20.1 / 4.7 / 1.4)
| model | MRR | W3 / W2 / W1 / W0 / Wn MRR | marginal | joint | matched | CV MSE lin / pw / sat |
|---|---|---|---|---|---|---|
| ours_seed0 | 35.22 | 57.1 / 22.4 / 5.3 / 2.7 / 0.0 | -6.89 [-7.03, -6.76] | -5.40 [-5.57, -5.23] | -5.69 [-5.92, -5.54] | 0.1258 / 0.1252 / 0.1252 |
| freqdiff | 33.00 | 51.3 / 23.5 / 6.9 / 4.7 / 1.2 | -5.85 [-6.00, -5.67] | -3.98 [-4.19, -3.80] | -4.19 [-4.42, -4.04] | 0.1477 / 0.1474 / 0.1474 |

### ICEWS05-15  (n=92318; shares W3/W2/W1/W0/Wn = 68.4 / 17.9 / 11.3 / 2.0 / 0.5)
| model | MRR | W3 / W2 / W1 / W0 / Wn MRR | marginal | joint | matched | CV MSE lin / pw / sat |
|---|---|---|---|---|---|---|
| ours_seed0 | 53.34 | 69.2 / 29.6 / 5.6 / 5.8 / 0.0 | -5.36 [-5.44, -5.29] | -4.59 [-4.70, -4.51] | -4.92 [-5.04, -4.86] | 0.1046 / 0.1045 / 0.1045 |
| ours_seed1 | 53.31 | 69.1 / 29.7 / 5.6 / 5.7 / 0.0 | -5.42 [-5.50, -5.34] | -4.67 [-4.77, -4.60] | -5.00 [-5.13, -4.95] | 0.1045 / 0.1044 / 0.1044 |
| ours_seed2 | 53.20 | 69.0 / 29.4 / 5.6 / 5.9 / 0.0 | -5.37 [-5.45, -5.29] | -4.62 [-4.73, -4.55] | -4.96 [-5.08, -4.91] | 0.1048 / 0.1048 / 0.1047 |
| ours_seed3 | 53.32 | 69.2 / 29.5 / 5.4 / 5.8 / 0.0 | -5.36 [-5.44, -5.29] | -4.60 [-4.71, -4.51] | -4.92 [-5.05, -4.86] | 0.1043 / 0.1042 / 0.1042 |
| freqdiff | 48.29 | 62.5 / 27.2 / 5.3 / 3.2 / 1.1 | -5.17 [-5.26, -5.09] | -4.15 [-4.26, -4.06] | -4.50 [-4.63, -4.43] | 0.1375 / 0.1373 / 0.1373 |
| cogntke_ep20 | 49.68 | 64.5 / 29.0 / 3.2 / 0.1 / 0.0 | -4.86 [-4.94, -4.77] | -3.76 [-3.88, -3.66] | -4.05 [-4.20, -3.98] | 0.1216 / 0.1216 / 0.1216 |

### GDELT  (n=610482; shares W3/W2/W1/W0/Wn = 64.9 / 26.8 / 8.0 / 0.1 / 0.1)
| model | MRR | W3 / W2 / W1 / W0 / Wn MRR | marginal | joint | matched | CV MSE lin / pw / sat |
|---|---|---|---|---|---|---|
| ours_seed0 | 26.38 | 37.3 / 7.8 / 0.9 / 5.0 / 0.0 | -6.17 [-6.23, -6.12] | -4.47 [-4.53, -4.41] | -4.73 [-4.80, -4.67] | 0.1227 / 0.1227 / 0.1227 |
| ours_mean4 | 26.31 | 37.2 / 7.7 / 0.9 / 5.3 / 0.0 | -6.12 [-6.18, -6.06] | -4.41 [-4.47, -4.35] | -4.68 [-4.74, -4.61] | 0.1159 / 0.1159 / 0.1159 |
| freqdiff_seed1 | 22.86 | 31.7 / 7.9 / 1.5 / 6.0 / 0.0 | -4.98 [-5.04, -4.93] | -2.87 [-2.95, -2.81] | -3.04 [-3.11, -2.98] | 0.1335 / 0.1331 / 0.1332 |
| freqdiff_mean4 | 22.90 | 31.8 / 7.9 / 1.6 / 5.9 / 0.0 | -4.99 [-5.05, -4.94] | -2.89 [-2.96, -2.83] | -3.06 [-3.13, -2.99] | 0.1261 / 0.1257 / 0.1258 |
## GDELT significance on the full test set (replaces the 340/348 mid-run checkpoint)
ours 4-seed mean - FreqDiff 4-seed mean: +3.41 [+3.26, +3.57], p<1e-4, day-block (= time-step-block) bootstrap 10,000 resamples, all 348 test time steps, 610,482 questions.
The earlier +3.47 on "340/348 days" used a partial stream checkpoint of our seed-0 run (gdelt_stream_seed0.pkl, downloaded before the run finished). NOTE: GDELT's "348 test days" are 348 fifteen-minute time steps (about 3.6 days); call them time steps.

## Best-of-K law details
- K values in the law check: 2, 3, 5, 10, 20 (plus K = 1 as the base). K_LIST = (1, 2, 3, 5, 10, 20).
- K < 20: expected value of their rule over random K-subsets of the 20 recorded samples per day (400 joint subset draws); K = 20 uses all samples. Ties in the selection: first maximum in stacking order, like torch.argmax.
- sigma_d 95% UCL: one-sided chi-square(19) normal-theory limit, sd*sqrt(19/chi2_{0.05,19}). A nonparametric bootstrap UCL (2000 resamples of the 20 samples per day, 95th percentile) gives SMALLER A and LARGER K-needed on every checkpoint (FreqDiff I14 245-292 vs 187-228; I18 596-739 vs 462-574; GDELT 303-349 vs 233-265; NADEx I14 3876-4919 vs 2920-3752; I18 24.9k-31.7k vs 18.8k-24.1k). So the chi-square limit is the conservative choice and normality does not drive the bound. Table: not_in_paper/best_of_k_bound/selbound_boot.txt.
- In-sample note: rho_d and sigma_d are estimated from the same 20 draws used to measure the gain, so the 0.06-point agreement is an in-sample distributional check.

