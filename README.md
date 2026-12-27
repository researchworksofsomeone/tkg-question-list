# Two Information Settings in One Table: Auditing Temporal Knowledge Graph Forecasting

Code, data splits and saved scores for the paper. Everything here is anonymous for review.

**What the paper shows.** Some temporal knowledge graph forecasters answer each question from past facts only. Others (LogCL, Re-Temp, DyHist, DiMNet, TransFIR) also read the other questions asked about the same day, the *question list*. Several published tables rank both kinds together. Averaged over three seeds, the list is worth 5.1 to 11.2 MRR on ICEWS for LogCL, Re-Temp and DyHist. For TransFIR it is worth 6.40 on ICEWS14 and 2.54 on ICEWS18. In the setting of its own authors, which scores new entities, TransFIR is above RE-GCN with the list and below it without the list on both datasets. Over all questions, RE-GCN is ahead in either case. Most of this gain sits in nine relations that ICEWS stores as two mirrored rows, so one row's question places the other row's answer on the list.

**What is here**

- the notebooks that trained and scored every model, one file per run or group of runs
- the libraries, builders and analysis scripts behind them
- ICEWS14, ICEWS18 and ICEWS05-15 with one row per event
- per-question ranks and result files for the question-list runs
- a check that tells whether a forecaster reads the question list

## Contents

1. [Quick start](#1-quick-start)
2. [Folders](#2-folders)
3. [Where each result comes from](#3-where-each-result-comes-from)
4. [Running the experiments](#4-running-the-experiments)
5. [Notebooks and run times](#5-notebooks-and-run-times)
6. [One-row-per-event data](#6-one-row-per-event-data)
7. [Testing your own forecaster](#7-testing-your-own-forecaster)
8. [Other people's code and data](#8-other-peoples-code-and-data)
9. [Evaluation protocol](#9-evaluation-protocol)
10. [What is missing and known limits](#10-what-is-missing-and-known-limits)

## 1. Quick start

Run all commands from the root of this repository. No GPU and no account are needed for this part.

```bash
pip install -r requirements.txt
python setup_workspace.py          # downloads the benchmark data (21 MB) and fills work/
python summarize_results.py        # MRR with and without the list for every saved run, in seconds
python experiments/three_seeds/three_seeds.py   # three-seed means, intervals and one-row results, in seconds
python figures/fig_two.py          # Figure 3, from values written in the script
python figures/fig_order.py        # Figure 2; stops with an error unless 11 and 7 of the 17 orders change
```

`summarize_results.py` should print, among others:

| Data | Model, seed | With the list | Without | Gain from the list | Share in the nine relations |
|---|---|---|---|---|---|
| ICEWS14 | DyHist, 0 | 49.54 | 42.24 | +7.30 | 94% |
| ICEWS14 | LogCL, 0 | 46.47 | 39.02 | +7.45 | 92% |
| ICEWS18 | LogCL, 0 | 35.46 | 29.93 | +5.53 | 82% |
| ICEWS18 | Re-Temp, 0 | 35.62 | 30.61 | +5.00 | 86% |
| ICEWS05-15 | Re-Temp, 0 | 56.20 | 44.92 | +11.29 | 82% |
| GDELT | Re-Temp, 0 | 24.94 | 19.90 | +5.04 | n/a |
| ICEWS18, one row | LogCL, 0 | 32.65 | 30.91 | +1.75 | n/a |
| ICEWS14 | TransFIR, 0 | 42.78 | 36.61 | +6.17 | 104% |
| ICEWS18 | TransFIR, 0 | 32.65 | 30.01 | +2.65 | 104% |
| ICEWS18, one row | TransFIR, 0 | 30.46 | 30.45 | +0.01 | n/a |

A share above 100% means that the list lowers the score a little outside the nine relations.

The intervals can differ from the paper by a few hundredths, because fewer resamples are drawn. On GDELT the paper resamples blocks of 6 hours, and this script resamples single 15-minute steps, so its interval is narrower.

## 2. Folders

| Folder | What it holds |
|---|---|
| `notebooks/` | The notebooks of the runs that the paper reports. `*_molab.py` are [marimo](https://marimo.io) notebooks and also run as plain Python scripts. `*_kaggle.ipynb` are Jupyter notebooks for two T4 GPUs. Each is self-contained: its library is embedded as text. |
| `experiments/` | Libraries, notebook builders and analysis scripts for the same runs |
| `results/` | Saved per-question ranks, result files and training logs of the question-list runs |
| `data/one_row_per_event/` | The one-row-per-event splits |
| `figures/` | Scripts for the three figures |
| `work/` | Not shipped. `setup_workspace.py` creates it, and scripts read and write there |

`FILES.md` lists every code file with a one-line description.

**Folders in `experiments/`**

| Folder | Content |
|---|---|
| `question_list/` | Released and strict variants of LogCL, Re-Temp and DiMNet, the changed lists, the one-row training data, and the analysis of order changes and matched questions |
| `question_list_breadth/` | The untrained rule on nine benchmarks (`rule_all.cpp`), the small network on sparse features (`net.py`, called the instrument model in the paper), and `listcheck.py` |
| `dyhist/` | DyHist with and without the list, the deletion of same-day reverse facts, and their analysis |
| `transfir/` | TransFIR with and without the list: harness (`lib_transfir.py`), worker, and all scores (`compare_list.py`) |
| `regcn/` | RE-GCN in the setting of TransFIR's authors: harness (`lib_regcn.py`), worker, and the comparison with TransFIR (`compare_transfir.py`) |
| `three_seeds/` | Worker of the notebooks `seeds_*`, and the analysis of all results with three seeds (`three_seeds.py`) |
| `one_row_and_small_network/` | How the one-row data is made and released, the first version of the small network, and early question-list tests on validation data |
| `one_row_icews18_cpu/` | CPU rescoring of trained models with changed lists |
| `baselines_and_reference/` | Drivers for FreqDiff, NADEx and CognTKE, and the history-only reference model with its notebook builders |
| `best_of_k/` | Best-of-20 audit of FreqDiff and NADEx |
| `ablation/` | Ablation of the reference model |
| `significance/` | Paired and day-block bootstrap of the reference against the reruns |
| `extra_runs/` | Audit on ICEWS05-15 with one fixed word file, the comparison with native DGL, further CognTKE seeds, and the shared candidate set (`pool/`) |
| `score_fusion/`, `witness_process/` | Extensions of the reference model that brought little (Table 29) |
| `stratified_checks/` | Support thresholds of the mirrored relations, changed lists at test time, splits by question type |
| `covered_questions/` | Checks of which inputs a model's code reads |
| `verification/` | Independent recomputation of the reported numbers from the saved ranks |
| `shims/` | Plain-PyTorch stand-ins for the parts of DGL, torch_scatter and fitlog that the released codes use |

`lib_events.py`, `lib_regcn.py` and `build_events_nb.py` directly under `experiments/` are the core of the reference model.

**Names.** The code uses older names for some things in the paper:

| In the code | In the paper |
|---|---|
| closure learner, "ours" | history-only reference model |
| small network, `indep` / `strict` arm | instrument model with / without the question list |
| `one50`, `del50` | one-row data / control for the instrument model |
| `released`, `strict` | variant with / without the question list |
| `nine`, `placebo` | random entities on the nine relations / on other relations |
| `shuffled`, `empty`, `yesterday` | random, empty and old list |
| `aligned` | the original list, scored through the code path of the controls |
| `norev18`, `norev18ctrl` | one-row ICEWS18 without same-day reverses / control |
| `one`, `one18` | one-row ICEWS14 / one-row ICEWS18 |
| `std`, `own`, `own18` | TransFIR on ICEWS14 in the standard setting, and on ICEWS14 and ICEWS18 in its authors' setting |
| `regcn_ICEWS14`, `regcn_ICEWS18` | RE-GCN in the setting of TransFIR's authors |
| `orig`, `i18`, `i0515`, `cl` | ICEWS14, ICEWS18, ICEWS05-15, and LogCL with its contrastive loss on ICEWS14 |

"Run log #N" in a comment points to the dated log kept during the study. The log is not part of this release, and nothing here needs it.

## 3. Where each result comes from

Table and figure numbers refer to the submitted paper. "Saved" says whether the per-question ranks are in this release.

**Question list (main text and Appendix A)**

| Result | Runs | Analysis | Saved |
|---|---|---|---|
| Tables 1 and 6: gain from the list | `transfir_*_kaggle*` (TransFIR), `logcl_question_list_seed0`, `logcl_part2b`, `listmodels`, `listmodels2`, `listmodels3`, `listcontrols_logcl`, `listcontrols_retemp`, `dyhist_list_kaggle`, `seeds_1` to `seeds_6` | `summarize_results.py`, `three_seeds/three_seeds.py` | yes |
| Table 5: inputs of the two variants | none | `experiments/question_list/lib_logcl.py`, `lib_lists.py`, `experiments/dyhist/lib_dyhist.py` | n/a |
| Figure 1: one event, and gain by question group | same as Table 1 | `figures/fig_leak.py` (the values are written in the script) | partly |
| Figure 2 and Table 13: 17 comparisons | same as Table 1, plus the reruns of Table 4 | `question_list/pairs13.py`, `pairs17.py`, `published_order.py`, `dyhist/order_dy.py`, `order_dy_seeds.py`, `figures/fig_order.py` | intervals in `PAIRS13.txt` and `results/PAIRS17_INTERVALS.txt` |
| Tables 2, 22 and 23: literature search | none, read by hand | `covered_questions/sampler.py` and `perturb.py` support the reading of the code | n/a |
| Figure 3b and Tables 9 and 12: gain on shared questions, before and after | one-row runs in `logcl_part2b`, `listmodels`, `listmodels3`, `listcontrols_*`, `dyhist_onerow_kaggle.ipynb`, `seeds_1` to `seeds_6` | `three_seeds/three_seeds.py`; seeds 0 and 1 also in `question_list/matched_did.py`, `question_list_breadth/why.py` | yes |
| Table 10: observed values | all question-list runs | `three_seeds/three_seeds.py`, `question_list_breadth/gains.py`, `dyhist/analyse_dyhist.py`, `dyhist/analyse_two.py`, `transfir/compare_list.py` | yes |
| Table 3: changed lists | `listcontrols_logcl`, `listcontrols_retemp` | `question_list_breadth/gains.py` | yes |
| Tables 20 and 21: untrained rule | none, CPU only | `question_list_breadth/prep.py`, then `rule_all.cpp` and `an.py`; `question_list/rule_check.py` is a second implementation in Python for the three standard ICEWS sets | output in `question_list_breadth/out/RULE_ALL.txt` |
| Table 7: the nine relations | none | `question_list/relation_shares.py`, `stratified_checks/support.py` | n/a |
| Table 8: size of the one-row data | none | `one_row_and_small_network/release_onecopy.py` | data included |
| Table 11: deletion of same-day reverses | `logcl_reverse_kaggle.ipynb`, `seeds_7`, `seeds_8` | `three_seeds/three_seeds.py`, `dyhist/analyse_two.py`, `dyhist/common_reverse.py`, `question_list/leftover18.py` | yes |
| Table 14: CognTKE on one-row ICEWS14 | `cogntke_onecopy` | `question_list/order3.py`, `dyhist/order_three_seeds.py` | no (CognTKE side) |
| Table 15: inside and outside the nine relations | same as Figure 2 | `question_list/outside_nine.py` (LogCL, Re-Temp), `dyhist/order_three_seeds.py` | no (baseline side) |
| Table 16: changed list with fixed weights | none, uses the LogCL seed 0 weights | `stratified_checks/tt.py` | numbers in `tt.log` |
| Table 10 and Appendix A.8: DyHist | `dyhist_list_kaggle.ipynb` | `dyhist/dy.py`, `dyhist/t1.py` to `t3.py` (authors' checkpoint), `dyhist/analyse_dyhist.py` | yes |
| Figure 3a and Table 17: TransFIR in the standard and its authors' setting (the figure shows the latter) | the seven `transfir_*_kaggle*.ipynb`, `seeds_2`, `seeds_4` to `seeds_6` | `transfir/compare_list.py`, `three_seeds/three_seeds.py` | yes |
| Figure 3a and Table 17: RE-GCN in the setting of TransFIR's authors | `regcn_kaggle.ipynb` | `regcn/compare_transfir.py` | yes, in `results/history_only/regcn/` |
| Table 18: instrument model | CPU only | `question_list_breadth/net.py`, `net50.py`, `one50.py`, `cmp_net.py`; YAGO and WIKI with `one_row_and_small_network/jointds.py` | yes, in `question_list_breadth/out/` (YAGO not included) |
| Table 19: matched settings | same as Tables 1 and 18 | `question_list/one_vs_small.py` | partly |

**Baselines and reference model (main text and Appendices C and D)**

| Result | Runs | Analysis |
|---|---|---|
| Tables 4 and 24: FreqDiff | `closure_experts` (first seed), `freqdiff_seeds`, `gdelt_part1` to `gdelt_part4` | report cell of each notebook |
| Tables 4 and 24: NADEx | `nadex_seed1`, `nadex_seed2`, `nadex_seed3` | report cell |
| Tables 4 and 24: CognTKE | `cogntke_seed0` to `cogntke_seed2`, `cogntke_0515_seed0` to `cogntke_0515_seed2` | report cell |
| Table 25: stand-ins against DGL | `dgl_parity` (GPU), CPU check in `baselines_and_reference/cmp_dgl.py` | `extra_runs/dgl_parity.py` |
| Table 26: best of 20 samples | `bestofk_freqdiff`, `bestofk_nadex`, `bestofk0515_*` | `best_of_k/audit_lib.py` |
| Tables 4 and 27: reference model | `closure_experts` (seed 0), `closure_seeds`, `gdelt_part1` to `gdelt_part4` | report cell |
| Table 27: ablation | `closure_ablation_seed0` to `closure_ablation_seed3` | `ablation/ABLATION_4SEED.md` |
| Table 28: reference against reruns | `closure_ensemble` and the reruns | `significance/sig_block.py` |
| Appendix D: candidate limit | same | `extra_runs/pool/pool2.py` and `CANDIDATE_POOL.md` |
| Table 29: extensions | `closure_experts` (choice per question), `witness_process`, `reciprocal_bayes` | `score_fusion/fuse*.py`, `text_prior.py`, `witness_factor_learned.py` |

Paths in the analysis columns are relative to `experiments/`, except those that start with `figures/` or `results/`.

`logcl_question_list_seed1` is an earlier notebook for LogCL seed 1, which `logcl_part2b` also trains. `nadex_seed10` and `cogntke_seed3` are spare seeds that the paper does not use, and `cogntke_seed2_nodump` is `cogntke_seed2` without the score dump.

## 4. Running the experiments

### Install

```bash
pip install -r requirements.txt
```

The model notebooks need a CUDA build of PyTorch and `git`. DGL, torch_scatter and fitlog are not needed, because the notebooks write their own stand-ins. Only `dgl_parity` installs the real DGL, in an environment of its own.

### Where results are saved

Every notebook writes checkpoints, scores, reports and logs to one place, and continues from there after a stop. Choose one of two:

**A local folder.** No account is needed and nothing is uploaded.

```bash
EV_LOCAL_BUCKET=/path/to/runs python notebooks/logcl_question_list_seed0_molab.py
```

**A Hugging Face storage bucket.** Useful when a machine can disappear in the middle of a run.

```bash
export HF_BUCKET=<owner>/<bucket>      # a bucket you can write to
export HF_TOKEN=<your token>           # needs write access
python notebooks/logcl_question_list_seed0_molab.py
```

No bucket name or token is stored in this repository. On Kaggle, copy both from Kaggle secrets into the environment in a cell above the first one.

The folder variable depends on the notebook family:

| Variable | Notebooks |
|---|---|
| `EV_LOCAL_BUCKET` | most of them |
| `AUD_LOCAL_BUCKET` | `bestofk_*`, `bestofk0515_*`, `dgl_parity` |
| `WP_LOCAL_BUCKET`, `RB_LOCAL_BUCKET` | `witness_process`, `reciprocal_bayes` |

`EV_WORK` (or `AUD_WORK`, `WP_WORK` and so on) sets the folder for downloads and temporary files. The default is a folder below the current one.

`bestofk_*`, `dgl_parity`, `witness_process` and `reciprocal_bayes` read checkpoints or scores of earlier runs from the same place, so run those first.

### Open or run

```bash
marimo edit notebooks/listcontrols_logcl_molab.py     # in the browser
python notebooks/listcontrols_logcl_molab.py          # as a script
```

The notebooks have no buttons. All cells run from top to bottom. Each one checks its inputs before training, for example that the strict variant does not change when the other questions change, and stops with an error if a check fails.

### Small test on a CPU

This trains both LogCL variants for five epochs on real data and scores six test days. It takes about four minutes on one core, and its scores mean nothing.

```bash
EV_SMOKE=1 EV_SMOKE_EPOCHS=5 LCL_TEST_DAYS=6 \
EV_LOCAL_BUCKET=/tmp/runs EV_WORK=/tmp/work \
python notebooks/logcl_question_list_seed0_molab.py
```

### Rebuilding the notebooks

Most notebooks are assembled by a `build_*.py` script from a library and an earlier notebook. For example:

```bash
python experiments/question_list/build_logcl_part2.py
python experiments/question_list/build_controls.py retemp
python experiments/dyhist/build_two_kaggle.py
```

The notebooks in this release are the ones that ran. The library grew during the study, so for some early notebooks the builders give a later version: `logcl_question_list_*`, `dyhist_list_kaggle`, `closure_experts`, `closure_seeds`, `closure_ensemble`, `freqdiff_seeds`, `cogntke_seed*` and `nadex_seed*`. When in doubt, use the shipped notebook.

### Analysis scripts

They read `results/` and `work/`. `setup_workspace.py` fills `work/` with the benchmark data and copies of the saved results.

```bash
python setup_workspace.py --logcl     # adds LogCL's repository with one-row ICEWS14 and ICEWS18
python experiments/dyhist/analyse_two.py results/list_controls/two/arrays
python experiments/dyhist/analyse_dyhist.py results/list_controls/dyhist work/nng/work/data/raw/data/ICEWS14s
python experiments/question_list/rule_check.py
```

`three_seeds.py` and `summarize_results.py` need only the relation names from `work/`. Scripts that look for `work/dumps/` or `work/lcl/liveC/` need score files that are not in this release ([Section 10](#10-what-is-missing-and-known-limits)). Rerun the notebook that writes them and copy its `arrays/` files there, named `<run folder>__arrays__<file>`.

## 5. Notebooks and run times

Times were measured on one NVIDIA RTX Pro 6000 with 30 GB of host memory, unless noted.

| Notebook | What it runs | Time |
|---|---|---|
| `closure_experts`, `closure_seeds`, `closure_ensemble` | Reference model on ICEWS; the first also trains FreqDiff | per seed: 8.5 min (ICEWS14), 48 min (ICEWS18), 40 min (ICEWS05-15) |
| `gdelt_part1` to `gdelt_part4` | Reference model and FreqDiff on GDELT, one seed each | reference model 2.8 h per seed |
| `closure_ablation_seed0` to `closure_ablation_seed3` | All ablation arms on six datasets, one seed each | 9 to 10 h |
| `closure_events` | First run of the reference model on six datasets | not recorded |
| `freqdiff_seeds`, `nadex_seed*` | FreqDiff and NADEx with the authors' README settings | see the notebook |
| `cogntke_seed*` | CognTKE on ICEWS14 | see the notebook |
| `cogntke_0515_seed*` | CognTKE on ICEWS05-15; `*_stop20` stops at the README's 20 epochs | about one day per seed |
| `cogntke_onecopy` | CognTKE on one-row ICEWS14, two seeds | see the notebook |
| `logcl_*`, `listmodels*`, `listcontrols_*` | LogCL, Re-Temp and DiMNet with and without the list, one-row data and changed lists | see the notebook |
| `dyhist_list_kaggle.ipynb` | DyHist on ICEWS14, both variants at once | 2.5 h on two T4 GPUs |
| `dyhist_onerow_kaggle.ipynb`, `logcl_reverse_kaggle.ipynb` | One-row DyHist; LogCL without same-day reverses and its control | see the notebook |
| `transfir_list_kaggle_1of2`, `_2of2` | TransFIR on ICEWS14, seed 0: list, no list, previous day's list; standard, one-row and authors' setting | 1.0 to 2.6 h per run on one T4 |
| `transfir_seeds_kaggle`, `transfir_own_seeds_kaggle` | The same with and without the list, seeds 1 and 2 | 0.7 to 2.1 h per run on one T4 |
| `transfir_own_icews18_kaggle`, `transfir_icews18_kaggle` | TransFIR on ICEWS18 in the authors' and the standard setting, seed 0 | 2.2 to 2.7 h and 5.7 to 6.2 h per run on one T4 |
| `transfir_own_icews18_seeds_kaggle` | TransFIR on ICEWS18 in the authors' setting, seeds 1 and 2 | 2.0 to 2.8 h per run on one T4 |
| `regcn_kaggle` | RE-GCN on ICEWS14 and ICEWS18 in the setting of TransFIR's authors, seeds 0 to 2 | 5.5 min (ICEWS14) and 29 min (ICEWS18) per run on one T4 |
| `seeds_1_dyhist_kaggle` | DyHist on ICEWS14 and one-row ICEWS14, seeds 1 and 2 | 7.5 h on two T4 GPUs, as for the next seven, estimated from seed 0 |
| `seeds_2_retemp_logcl_kaggle` | Re-Temp on GDELT (seeds 1 and 2) and on one-row data (seed 2), LogCL on one-row ICEWS14 (seeds 1 and 2) | 10.5 h |
| `seeds_3_logcl_icews18_kaggle` | LogCL on one-row ICEWS18, seeds 1 and 2 | 9 h |
| `seeds_4_transfir_seed1_kaggle`, `seeds_5_transfir_seed2_kaggle` | TransFIR on ICEWS18 and one-row ICEWS18, and with the previous day's list in the authors' setting | 10.5 h each |
| `seeds_6_transfir_one_row_kaggle` | TransFIR on one-row ICEWS14 and ICEWS18, seeds 1 and 2 | 9.5 h |
| `seeds_7_logcl_reverse_seed1_kaggle`, `seeds_8_logcl_reverse_seed2_kaggle` | LogCL without same-day reverses and its control | 7 h each |
| `bestofk_*`, `bestofk0515_*` | Best of 20 samples | ICEWS05-15: 1.7 h (NADEx), 2 to 4 h (FreqDiff), estimated |
| `dgl_parity` | Stand-ins against native DGL | 1 to 1.5 h, estimated |
| `witness_process`, `reciprocal_bayes` | Two extensions of the reference | CPU |

"See the notebook" means that its first cell gives the expected time.

## 6. One-row-per-event data

`data/one_row_per_event/` has ICEWS14, ICEWS18 and ICEWS05-15 with each event stored once.

- **Self-mirrored relations** (*Consult, Engage in negotiation, Sign formal agreement, Discuss by telephone, Meet at a 'third' location*): one of the two directions is kept, chosen at random with a fixed seed.
- **Mirror pairs:** *Host a visit* becomes *Make a visit*, and *Receive deployment of peacekeepers* becomes *Provide military protection or peacekeeping*, with the actors swapped.
- Entity ids, relation ids, days and split borders do not change.

| Data | Train | Validation | Test |
|---|---|---|---|
| ICEWS14 | 74,845 to 65,221 | 8,514 to 7,323 | 7,371 to 6,462 |
| ICEWS18 | 373,018 to 328,618 | 45,995 to 40,390 | 49,545 to 43,453 |
| ICEWS05-15 | 368,868 to 318,251 | 46,302 to 40,269 | 46,159 to 39,799 |

**Filter with `valid_filter.txt` and `test_filter.txt`,** not with the question files. They hold every true fact of the day, including the dropped rows. Without them, a true answer can count as a wrong one.

To make the files again:

```bash
python experiments/one_row_and_small_network/release_onecopy.py OUT_DIR
```

The files `setup_workspace.py` writes to `work/.../<data>_one/` follow the same rule with another random draw. They were used for the small network.

## 7. Testing your own forecaster

`experiments/question_list_breadth/listcheck.py` needs only numpy and has two parts:

- **The data:** `data_report(train, test, ...)` finds mirrored relations and gives the untrained rule's score with and without the list. It shows whether a benchmark rewards reading the list.
- **The model:** it rescores a sample of questions without the other questions of their day, and sends each twice. Both are needed, because batch size one alone can change the scores of some models.

`lc_test.py` and `lc_logcl.py` in the same folder show it on Re-Temp and LogCL, with outputs in `out/lc_test*.log` and `out/lc_logcl.log`. The docstring of `listcheck.py` gives the arguments.

The paper's reporting protocol: test for the dependence, label the model as *question-list* or *history-only* and rank only within a label, and report one-row scores when a benchmark has mirrored relations.

## 8. Other people's code and data

No third-party repository is included. The notebooks clone each one from its authors at the commit below and stop if the commit differs. Several have no licence file, so please check with their authors before you reuse their code.

| Model | Repository | Commit | Licence file | What we change at run time |
|---|---|---|---|---|
| LogCL | [WeiChen3690/LogCL](https://github.com/WeiChen3690/LogCL) | `0c0f553` | none | Strict variant: the gate uses the question's own subject and relation, all other entities get the code's zero gate, and the global graph holds all earlier facts |
| Re-Temp | [adlnlp/re-temp](https://github.com/adlnlp/re-temp) | `af5b80a` | none | Strict variant: the previous day's list |
| DyHist | [PANPANKK/DyHist](https://github.com/PANPANKK/DyHist) | `614650d` | none | Strict variant as LogCL; pooled inputs get a list that is the same every day. The word file and history graphs are rebuilt, because the repository does not have them |
| TransFIR | [zhaodazhuang2333/TransFIR](https://github.com/zhaodazhuang2333/TransFIR) | `0ccc729` | none | Strict variant: no question is written into the table that scores the candidates (the authors' switch `no_drift`, applied to the cluster score as well). When an entity is asked about twice in a day, the last question is kept, because the original result is not fixed on a GPU. Event chains are cut out with arrays, for speed |
| DiMNet | [hhdo/DiMNet](https://github.com/hhdo/DiMNet) | `302e036` | MIT | Strict variant: the previous day's list. A weight that the code leaves uninitialised starts at zero |
| FreqDiff | [AONE-NLP/FreqDiff](https://github.com/AONE-NLP/FreqDiff) | `0f63433` | none | Paths, checkpoints and logging; model and training unchanged |
| NADEx | [AONE-NLP/TKG-NADEx](https://github.com/AONE-NLP/TKG-NADEx) | `0b19020` | none | Same |
| RE-GCN | [Lee-zix/RE-GCN](https://github.com/Lee-zix/RE-GCN) | `bc64211` | none | Run in the setting of TransFIR's authors. Best epoch chosen and training stopped as for TransFIR; the epoch chosen by validation MRR over all questions is scored too. Words of entity names are numbered in sorted order. A loop over relations is replaced by one call with the same result |
| CognTKE | [WeiChen3690/CognTKE](https://github.com/WeiChen3690/CognTKE) | `4f30966` | none | Checkpoints and score dumps; ties also counted half |

Some patches quote a few characters of the original file to find the place to change, including one absolute path from the NADEx code. If the text is not found, the notebook stops.

**Data**

- **ICEWS14, ICEWS18, ICEWS05-15, GDELT, YAGO, WIKI:** the standard splits of Li et al. (2021), from [Lee-zix/RE-GCN](https://github.com/Lee-zix/RE-GCN). Its folder `ICEWS14s` is the paper's ICEWS14.
- **tkgl-smallpedia, tkgl-polecat, tkgl-icews:** TGB 2.0, from the [TGB project](https://tgb.complexdatalab.com). `experiments/question_list_breadth/prep.py` expects them under `work/tgb2/`.
- **One-row splits:** derived from the ICEWS splits above.

## 9. Evaluation protocol

- Every test fact gives two questions, one for the object and one for the subject.
- All entities are ranked. Other true answers at the same time step are removed first (time-aware filter).
- Ties count half: the rank is 1, plus the number of entities with a higher score, plus half the number of other entities with the same score.
- MRR is the mean of 1/rank, reported times 100.
- Checkpoints are chosen on validation data and scored on test once.
- TransFIR's authors' setting (`own`, `own18`) differs: a 50/20/30 split of the days, no filter, and only questions with a new entity. It is compared only with the scores in the TransFIR paper and with our RE-GCN runs in the same setting. The claim about their order covers new entities: over all questions RE-GCN scores above TransFIR, also with the list.
- Intervals come from resampling whole test days.

**File format in `results/`.** Each `.npz` holds `test_question` (subject, relation, object, time step; inverse questions have the relation id plus the number of relations) and `test_rank`. Files with `test_strict_scoring_*` also hold the same weights scored with one question at a time. In `results/list_controls/refix/`, `ours` is the rank from our run, and `theirs` is the rank when the global graph also holds the validation facts, as in LogCL's own test code. File names read `<run>__arrays__<model>_<data>_<variant>_seed<k>`. The files in `results/list_controls/transfir/` and `results/list_controls/seeds/` have no `<run>` part. The TransFIR files have an extra column: `test_new` marks the questions whose subject or answer appears on no earlier day, which are the ones the authors' setting scores.

**Folder names in logs and code.** The released loaders accept only some data names, so the one-row data is stored under names they know: `SMALL` is one-row ICEWS14, `ICEWS14s` inside a LogCL folder is one-row ICEWS18, and `YAGO` and `WIKI` in `results/list_controls/two/logs/` are one-row ICEWS18 without same-day reverses and its control.

## 10. What is missing and known limits

- **Checkpoints are not included,** because of their size. The notebooks create them again.
- **Per-question scores that are not included:** all runs of CognTKE, FreqDiff, NADEx and the reference model. Their scores in the paper come from the reports of the notebooks listed above.
- **First LogCL runs:** seeds 0 and 1 on ICEWS14 are included only as rescored files (`results/list_controls/refix/`). Their `ours` column holds the ranks of the original run.
- **TransFIR with the previous day's list** was run with seed 0 on ICEWS14 and with three seeds on ICEWS18 in its authors' setting. RE-GCN was rerun only in the setting of TransFIR's authors.
- **CognTKE** was run on ICEWS14 and ICEWS05-15. Runs on ICEWS18 were started but not finished, and are not evaluated.
- **DyHist, checkpoint of its authors:** in our harness it scores 21 to 22 MRR on the first three test days. The probable reason is the file that numbers the words of entity names, which is not in their repository. All DyHist results come from our own training.
- **TransFIR on ICEWS18, standard setting:** at epoch 8 of seed 0 the variant without the list was ahead on validation data (28.8 against 26.0 MRR). At the end of training the variant with the list was ahead.
- **DiMNet** gains 4.4 to 4.6 MRR from the list on ICEWS14. On ICEWS18 only 18% of its gain sits in the nine relations. Scoring the two directions separately gives almost the same score as removing the list (39.40 against 39.53).
- **Splits by question type** in `leftover18.py`, `outside_nine.py`, `stratum.py` and `covered.py` were made after the main results were known.
- **Other experiments of the project** that the paper does not use are not included.
- **Repeat runs differ slightly.** GPU training is not deterministic. For the reference model, two runs with the same settings differ by about 0.1 to 0.2 MRR.
- **FreqDiff and NADEx on ICEWS05-15** number words in the order of a Python set, which changes between processes. A checkpoint tested in a new process then scores 22 to 29 MRR instead of 41 to 48. Train and test in one process, or fix the word file as `bestofk0515_*` does.
- **Research code.** Many analysis scripts are short and written for one question. They expect to run from the root of this repository.
