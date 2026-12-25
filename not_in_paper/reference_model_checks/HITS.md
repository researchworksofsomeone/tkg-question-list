# Hits@1/3/10 on test (x100), computed Dec 14 from saved per-question ranks

All numbers use time-aware filtering. Ours: reciprocal ranks with ties counted half; a tied rank of 1.5 does NOT count as a hit at 1, which is conservative.
FreqDiff/NADEx: sample 0 of the best-of-K audit arrays, which is the standard single evaluation of the trained fd_best checkpoint (the authors' integer ranks). The MRR matches the reproduction (43.93 vs 44.00; 38.41 vs 38.39).
CognTKE: seed 0 results JSON, ties-half.

| ICEWS14 | MRR | H@1 | H@3 | H@10 |
|---|---|---|---|---|
| ours, single model (4 seeds) | 47.59 | 37.58 | 52.86 | 66.64 |
| ours, ensemble + newcomer layer | 48.01 | 37.87 | 53.30 | 67.07 |
| FreqDiff reproduced (4 seeds) | 43.93 | 34.68 | 48.37 | 61.67 |
| NADEx reproduced (3 seeds, README flags) | 38.41 | 29.17 | 42.20 | 56.50 |
| CognTKE reproduced (seed 0) | 46.09 | 36.51 | 51.25 | 64.65 |

| ICEWS18 | MRR | H@1 | H@3 | H@10 |
|---|---|---|---|---|
| ours, single model (4 seeds) | 35.22 | 25.09 | 39.78 | 55.05 |
| ours, ensemble + newcomer layer | 35.78 | 25.59 | 40.35 | 55.72 |
| FreqDiff reproduced (4 seeds) | 33.00 | 23.56 | 36.88 | 51.21 |
| NADEx reproduced (3 seeds) | 28.21 | 19.25 | 31.30 | 46.16 |

| ICEWS05-15 | MRR | H@1 | H@3 | H@10 |
|---|---|---|---|---|
| ours, single model (4 seeds) | 53.29 | 42.57 | 59.62 | 73.30 |
| ours, ensemble + newcomer layer | 53.72 | 42.99 | 60.11 | 73.70 |

FreqDiff/NADEx on 05-15 are omitted here: the best-of-K arrays there are invalid (ent2word bug). Their results JSONs from the seed runs hold H@1 and H@10.

**Conclusion.** Ours leads on every Hits cutoff, including H@10, where the limit of about 300 candidates could have cost the most. CognTKE wins more individual questions, but that does not become a deficit at any cutoff.

Also checked in their code:
- FreqDiff (src/main.py:180) and NADEx (src/main_NADEx.py:205) both evaluate with time-aware filtering (load_all_answers_for_time_filter).
- Both select the checkpoint on VALID: FreqDiff main.py:441-454 saves on a dev-MRR improvement.
- Both also evaluate test every epoch and log best_test_mrr at the best-valid epoch.
So static filtering cannot explain the gap if the paper used the released code. Test-epoch selection is not in the released code, but our runner did not log per-epoch test MRR, so "max test over epochs" is not yet measured.
