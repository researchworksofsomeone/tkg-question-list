# TGB 2.0 scope 

## What we run
**tkgl-smallpedia** (Gastinger et al., TGB 2.0, NeurIPS 2024 D&B), our full method, 4 seeds, notebooks
`not_in_paper/notebooks/closure_tgb_smallpedia_seed{0..3}_molab.py` (bucket prefix `closure_tgb_smallpedia/`).

- Data: official TGB zip (fallback: HF mirror of the same edge list). 47,433 entities, 283 relations, 125 yearly steps, 550,376 edges.
- Split: TGB's own rule, quantiles 0.70 / 0.85 of the timestamps (with inverse edges). The notebook asserts the
  exact TGB sizes 387,757 / 81,033 / 81,586 before running (checked here: identical; cut years 1997 and 2007).
- Metric: TGB's TKG protocol is 1-vs-all, time-aware filtered MRR, both directions, which is our protocol.
- Leaderboard numbers to compare against (TGB 2.0 paper / repo): CEN 61.2, RecurrencyBaseline 60.5, TLogic 59.5,
  RE-GCN 59.4; EdgeReMIND 61.36 (its own repo).
- Name cells are inert (Wikidata ids carry no country/role), as on YAGO/WIKI.

## What we do not run, and why
- **tkgl-polecat** (151k entities, 1.8M edges, daily): our per-entity witness streaming and 1-vs-all candidate
  features scale with entities x steps; measured cost on GDELT (7.7k entities) is ~3.5 h per seed, so polecat is
  estimated well past a day per seed. Stated as a limitation.
- **tkgl-icews** (TGB's full ICEWS 1995-2024) and **tkgl-wikidata** (1.2M entities): same reason.
- Our 6 RE-GCN-split benchmarks remain the main comparison; smallpedia is the one TGB 2.0 data set at WIKI scale.

