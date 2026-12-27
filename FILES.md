# Code files

One line per file, taken from its own description where it has one.

## (root)

| File | Description |
|---|---|
| `setup_workspace.py` | Prepares the folder work/ that the analysis scripts read. Run from the root of this repository: python setup_workspace.py benchmark data + copies of the saved results ... |
| `summarize_results.py` | Rebuilds the main table of the paper (MRR with and without the day's question list) from the saved per-question ranks. python setup_workspace.py once, for the ... |

## experiments

| File | Description |
|---|---|
| `build_events_nb.py` | Assembles the event-forecasting molab notebook from lib_core.py (bucket, claims, downloads) and lib_events.py. |
| `freqdiff_runner.py` | FreqDiff as a cell Runs the official FreqDiff code (EMNLP 2026, MIT licence, github.com/AONE-NLP/FreqDiff) unchanged, with three adapters: (1) plain-PyTorch stand-ins ... |
| `lib_core.py` | CORE: logging, files, hashing, downloads, the Hugging Face Storage Bucket, claims |
| `lib_events.py` | EVENTS: closure-cell world model for temporal knowledge graph forecasting (ICEWS, GDELT, YAGO, WIKI) One chronological pass per dataset. Every feature of a question ... |
| `lib_regcn.py` | strong neural cell A recurrent relational graph forecaster in plain PyTorch (no DGL), following the RE-GCN design (Li et al., SIGIR 2021): entity states evolve over ... |
| `real_run.py` | Real-settings run of the notebook's run_dataset on one dataset, CPU (graph cell + ComplEx cell + cells + arbiter). |
| `test_event_resume.py` | Resume test for run_dataset: an uninterrupted run vs a run killed repeatedly (fresh work folder each time, so every checkpoint must come back from the bucket). Usage: ... |

## experiments/ablation

| File | Description |
|---|---|
| `abl_ext.py` |  |
| `abl_ext_v20arms_backup.py` |  |
| `build_abl_nb.py` | Builds notebooks/closure_ablation_seed{0..3}_molab.py from the closure-ensemble notebook (same library, same config) plus abl_ext.py. One notebook per seed; each runs ... |
| `build_abl_nb_v20arms_backup.py` | Builds notebooks/closure_ablation_seed{0..3}_molab.py from the closure-ensemble notebook (same library, same config) plus abl_ext.py. One notebook per seed; each runs ... |

## experiments/baselines_and_reference

| File | Description |
|---|---|
| `blend.py` | Arbiter over experts, fitted on VALID (FreqDiff never trained on it, our arbiter neither), tested on TEST. Candidates per question: our candidate set ∪ FreqDiff's ... |
| `build_closure_seeds_nb.py` | Assembles closure_seeds_molab.py: our closure learner (cross-fitted, same config as the experts notebook) re-run with seeds 1-3 on ICEWS14 / ICEWS18 / ICEWS05-15, to ... |
| `build_cogn_dump_from_nb.py` | Builds a CognTKE notebook with score dumps by patching the delivered cogntke_seed2_molab.py, because the original builder chain depends on old scratch files. Each ... |
| `build_cogn_nb.py` | Assembles one CognTKE reproduction notebook (one seed, ICEWS14/18/05-15) from the wide-notebook infrastructure (bucket, claims, exact-resume checkpoints) and ... |
| `build_ensemble_nb.py` | Assembles closure_ensemble_molab.py: our closure learner re-run with seeds 1-3 WITH candidate dumps on ICEWS14 / ICEWS18 / ICEWS05-15, then the 4-seed ensemble (seed ... |
| `build_experts_nb.py` | Assembles closure_experts_molab.py: the closure learner (cross-fitted) + FreqDiff (authors' code, resumable) + the expert arbiter, on ICEWS14 / ICEWS18 / ICEWS05-15. |
| `build_nadex_nb.py` | Assembles one NADEx reproduction notebook (one seed, ICEWS14/18/05-15) from the wide-notebook infrastructure (bucket, claims, exact-resume checkpoints) and ... |
| `build_seeds_nb.py` | Assembles freqdiff_seeds_molab.py: FreqDiff (authors' code, default settings) re-trained with extra seeds on ICEWS14 / ICEWS18 / ICEWS05-15, to measure whether its ... |
| `build_wide_nb.py` | Assembles wide_seeds_molab.py: our closure learner (closure-seeds configuration) with seeds 0-3 on YAGO, WIKI and GDELT, and FreqDiff (authors' code, default ... |
| `build_witness_nb.py` | Assembles witness_law_molab.py: witness levels of every test question on six benchmarks, and the per-level MRR of our learner, FreqDiff, the arbiter and the oracle ... |
| `build_yw.py` | Build closure_ensemble_yw_molab.py from the delivered closure_ensemble notebook: YAGO and WIKI, all 4 seeds run here (no seed-0 dump exists for them), same config. ... |
| `cmp_dgl.py` | Compares NADEx's forward pass, loss and gradients under real DGL + torch_scatter vs our plain-PyTorch stand-ins. Same process setup, same torch build, same seeds; ... |
| `lib_blend.py` | EXPERT ARBITER: our closure learner and FreqDiff as experts, arbitrated per question (fitted on VALID) ... |
| `lib_cogn.py` | CognTKE as a cell Runs the official CognTKE code (github.com/WeiChen3690/CognTKE, pinned commit) with the command its README gives (--n_layer 3 --window_size 15 ... |
| `lib_ens.py` | seed ensemble + newcomer layer (#84) Seed ensemble. Each seed's closure learner dumps, for every valid/test question, its candidate entities (the filtered entities ... |
| `lib_fd.py` | FreqDiff as a cell Runs the official FreqDiff code (EMNLP 2026, MIT licence, github.com/AONE-NLP/FreqDiff) unchanged, with three adapters: (1) plain-PyTorch stand-ins ... |
| `lib_nadex.py` | NADEx as a cell Runs the official NADEx code (EACL 2026, github.com/AONE-NLP/TKG-NADEx) with the same three adapters as FreqDiff (plain-PyTorch DGL / torch_scatter / ... |
| `lib_witness.py` | witness levels (#78) Witness level of a test question (s, r, o, t), from the history strictly before t: 3 the triple (s, r, o) was seen / 2 the pair (s, o) was seen ... |

## experiments/best_of_k

| File | Description |
|---|---|
| `audit_lib.py` | Best-of-K audit of the released FreqDiff and NADEx evaluation (run log #128). The released utils_entity.py of FreqDiff (commit 0f63433), NADEx (0b19020) and DiffuTKG ... |
| `build_audit_nb.py` | Builds notebooks/bestofk_{freqdiff,nadex}_molab.py . event_library.py (FreqDiff/NADEx runners, data hooks, bucket store) is the code that trained the checkpoints ... |
| `event_library.py` | CORE: logging, files, hashing, downloads, the Hugging Face Storage Bucket, claims |

## experiments/covered_questions

| File | Description |
|---|---|
| `combos.py` |  |
| `covered.py` |  |
| `perturb.py` |  |
| `sampler.py` |  |

## experiments/dyhist

| File | Description |
|---|---|
| `analyse_dyhist.py` | DyHist, seed 0: released minus strict on the ICEWS14 test set (both directions, ties half), and its share in the nine relations mirrored at >= 0.90 in the training ... |
| `analyse_two.py` | Seed 0: DyHist on one-row ICEWS14, and LogCL on one-row ICEWS18 without same-day reverses, with its control. usage: analyse_two.py ARRAYS_DIR |
| `build_dyhist_kaggle.py` | Kaggle version of the DyHist notebook (Kaggle, not molab). Same library as dyhist_list_molab.py. With two GPUs the two versions train at the same time, one process ... |
| `build_dyhist_nb.py` | Builds the DyHist notebook from the tested LogCL controls notebook (bucket, claims, exact resume, report). |
| `build_two_kaggle.py` | Two Kaggle notebooks (two notebooks that run in parallel, each using both T4s). They share one queue in the bucket: each starts with its own runs, one per GPU, and ... |
| `common_reverse.py` | LogCL on one-row ICEWS18, seed 0: the same questions with the reverse kept (control) and removed. usage: common_reverse.py ARRAYS_DIR |
| `dy.py` | DyHist (github.com/PANPANKK/DyHist, 614650d) on CPU. Authors' model, layers, decoder, graph builders and command line; added here: in-memory inputs, ties counted ... |
| `lib_dyhist.py` | DyHist Runs the official DyHist code (Findings of EMNLP 2026, github.com/PANPANKK/DyHist, pinned commit) with its released ICEWS14 settings, twice: released : their ... |
| `order_dy.py` |  |
| `order_dy_seeds.py` |  |
| `order_onerow.py` | DyHist against CognTKE on one-row ICEWS14, and on the original data over the kept questions (#233). |
| `order_three_seeds.py` | DyHist, three seeds, against CognTKE and FreqDiff: values for Tables 14 and 15 (original, kept questions, one-row, inside and outside the nine relations). The ... |
| `outside_nine.py` |  |
| `t1.py` |  |
| `t2.py` |  |
| `t3.py` |  |
| `t4.py` |  |
| `t5.py` |  |
| `worker_dyhist.py` | Child process of the Kaggle notebook. `worker.py setup` tests the bucket and fetches code and data; `worker.py preflight` checks the model on the GPU; `worker.py run ... |
| `worker_two.py` | Child process of the two Kaggle notebooks. `setup` tests the bucket and writes the data; `preflight logcl/dyhist` checks a model on the GPU and measures it; `run ... |

## experiments/dyhist/tests

| File | Description |
|---|---|
| `mem.py` |  |
| `mem2.py` | bytes kept for the backward pass (unique storages), device independent; H = history days |
| `smoke.py` |  |

## experiments/extra_runs

| File | Description |
|---|---|
| `build_bestofk0515_nb.py` | Best-of-K audit on ICEWS05-15 with a deterministic, pinned entity-word graph . Built from notebooks/bestofk_{model}_molab.py (same library, same audit code, same K = ... |
| `build_cogn0515_seeds.py` | Builds CognTKE ICEWS05-15 notebooks for extra seeds with a 30-epoch schedule, by patching the delivered seed-0 notebook (which ran cleanly on molab). CognTKE has no ... |
| `build_cogn_stop20.py` | CognTKE 05-15 seeds 1, 2: stop by themselves after the authors' 20 epochs (Dec 22). FD, and so the checkpoint name, is unchanged, so the saved runs are continued. ... |
| `build_dgl_parity_nb.py` | Builds notebooks/dgl_parity_molab.py (GPU check of the DGL / torch_scatter stand-in). Same setup and library cells as notebooks/bestofk_freqdiff_molab.py; new bucket ... |
| `dgl_parity.py` | Library parity of the FreqDiff test pass: our plain-PyTorch DGL / torch_scatter stand-in vs native DGL. One trained checkpoint is tested with the authors' own --test ... |

## experiments/extra_runs/pool

| File | Description |
|---|---|
| `pool2.py` | Common candidate pool + included/excluded-by-level analysis from saved dumps. Usage: pool2.py DATASET Ours = 4-seed z-ensemble (closure_ensemble arrays; excluded ... |

## experiments/one_row_and_small_network

| File | Description |
|---|---|
| `derived.py` | Derived conditioning of a frozen strict network on the day's question list (run log #162). Train and valid only. usage: derived.py SEED OUT (env DS, NT, EP) |
| `grid_summary.py` | Summary of the one-copy grid (run log #166): list gain (indep - strict) per dataset version and seed, by-day bootstrap CI. |
| `hist_part.py` | History features (same definition as pilot.py) and list features for the last ROWS training questions, valid and test. env DS, ROWS |
| `joint.py` | Joint decoding of one day's questions (run log #159). Question-list setting. Real ICEWS14, train and valid only. usage: joint.py ARM SEED OUT ARM in indep / twin / ... |
| `jointds.py` | joint.py on any dataset, trained on the last ROWS training questions, chosen on valid, scored once on test (labs #165, #166). usage: jointds.py ARM SEED OUT (ARM ... |
| `jointtest.py` | One ICEWS14 test evaluation of saved joint.py weights (run log #164). usage: jointtest.py ARM SEED WEIGHTS OUT [check] The question groups, list features and past ... |
| `listtest.py` | AUDIT, one test evaluation (run log #164): a small history network with and without the day's same-direction question list. Chosen on valid, then scored once on test. ... |
| `listwise_variants.py` | Cheap information tests for three suggested architectures (run log #152). Real ICEWS14, valid only. Extra evidence per candidate, all strictly before t: decayed pair ... |
| `onecopy_data.py` | usage: dedup2.py DATASET -> writes DATASET+"_one" (one copy per event) and "_del" (placebo: same number of rows deleted among facts with no same-day reverse) |
| `pilot.py` | Foresight-training pilot (run log #150). Real ICEWS14, CPU. usage: pilot.py SEED OUT.json |
| `queryset.py` | AUDIT test (run log #153): what is the day's question list worth? Real ICEWS14, valid only. NOT a method: a real forecaster has no such list. arms: strict / same ... |
| `queryset_rel.py` | AUDIT test (run log #153): what is the day's question list worth? Real ICEWS14, valid only. NOT a method: a real forecaster has no such list. arms: strict / same ... |
| `refilter.py` | Rescore the saved one-copy networks with every true fact of the day filtered, including the dropped copies (run log #171). usage: refilter.py ARM SEED OUT env as ... |
| `release_onecopy.py` | Corrected ICEWS benchmarks: one row per event (run log #175). usage: release_onecopy.py OUT_DIR Each folder: train/valid/test.txt (one copy kept), ... |
| `seqinfo.py` | Information test (run log #151): raw event sequences vs counts, entity-id-free. usage: seqinfo.py SEED OUT.json |
| `stricttest.py` | Test score of saved strict weights (run log #164). usage: stricttest.py SEED WEIGHTS OUT |

## experiments/one_row_icews18_cpu

| File | Description |
|---|---|
| `ev.py` |  |
| `ev18.py` | No training: the ICEWS18 weights trained on original data (GPU runs of Dec 22), scored on the one-row ICEWS18 test set. Paired by question with their scores on the ... |
| `fin18.py` | Test on one-row ICEWS18 at one common epoch, trained from scratch on CPU. usage: fin18.py EPOCH ARM |
| `fin18b.py` |  |
| `keep.sh` | restarts an arm from its checkpoint if it is killed for memory |
| `keep2.sh` | restarts an arm from its checkpoint if it is killed for memory |
| `lw18.py` | trained LogCL (released arm, ICEWS14, seed 0), no retraining: test MRR when the names on the day's list are changed |
| `m18.py` | ICEWS18, Re-Temp seed 0: list gain on the same questions, original lists against one-row lists; weights trained on original data in both cases. |
| `m18l.py` | ICEWS18, Re-Temp seed 0: list gain on the same questions, original lists against one-row lists; weights trained on original data in both cases. |
| `rc.py` | No training: Re-Temp's released weights scored under each control list (test-time change only). |
| `tr18b.py` | real-data trial on CPU: Re-Temp on full ICEWS14 with one control list. usage: tr.py ARM SEED |

## experiments/question_list

| File | Description |
|---|---|
| `ana.py` |  |
| `ana2b.py` |  |
| `anaG.py` | Released minus strict for any list-model result file, any ICEWS set (run log #179, #183). usage: anaG.py FOLDER |
| `anaL.py` |  |
| `base_notebook.py` | TiRGN reproduction, seed 0: ICEWS18. Fully independent notebook. |
| `build_cogn_onecopy.py` | CognTKE on one-copy ICEWS14, seeds 0 and 1 (run log #177): the published list-free model for the changed ranking. usage: build_cogn_onecopy.py [OUT] |
| `build_controls.py` | Two notebooks: third seeds, one row per event on ICEWS18, matched controls for the day's question list, and Re-Temp outside ICEWS. usage: build_controls.py ... |
| `build_last.py` | Last list notebook (run log #183): Re-Temp one-copy seed 1, DiMNet one-copy seed 0, DiMNet seed 1, LogCL on ICEWS18 seed 0. usage: build_last.py [OUT] |
| `build_lists.py` | Re-Temp and DiMNet with and without the day's question list (run log #173), ICEWS14, one notebook. usage: build_lists.py [OUT] |
| `build_lists2.py` | Re-Temp and DiMNet with and without the day's question list on ICEWS18 and ICEWS05-15 (run log #179). usage: build_lists2.py [OUT] |
| `build_logcl_nb.py` | LogCL with and without the day's question list (run log #153-#157), one seed, ICEWS14. Built from the proven TiRGN notebook's infrastructure plus lib_logcl.py. usage: ... |
| `build_logcl_part2.py` | LogCL part 2 (run log #169): one-copy ICEWS14 (both arms, seed 0) and original ICEWS14 seed 1 (both arms), one notebook. Lab #171: filter fixed on one-copy data, and ... |
| `check_cogn_filter.py` |  |
| `leftover18.py` |  |
| `lib_controls.py` | control arms for the day's question list Every arm is trained from scratch with the authors' model, loss, schedule and stopping rule. Only the list changes. The list ... |
| `lib_lists.py` | Re-Temp and DiMNet as cells Two more published models that read the day's question list, run with their own code at pinned commits: Re-Temp (EMNLP Findings 2023, ... |
| `lib_logcl.py` | LogCL as a cell Runs the official LogCL code (ICDE 2024, github.com/WeiChen3690/LogCL, pinned commit) with its README command, twice: released : their code path ... |
| `lib_norev.py` | one-row ICEWS18 without same-day reverses |
| `matched.py` | Matched settings, written independently of verification/recompute_09.py. Compares models only through per-day sums, so it does not depend on how questions are ordered ... |
| `matched_did.py` | The list's value on the SAME questions, trained and tested on original against one-row ICEWS14 . delta_mirror = (original list - original strict) - (one-row list - ... |
| `one_vs_small.py` |  |
| `order.py` |  |
| `order3.py` |  |
| `outside_nine.py` | Released list models minus CognTKE / FreqDiff on questions outside the nine two-row relations; day-block intervals (#228). |
| `pairs13.py` | All list-model against history-only-model pairs, with and without the list. Per-day sums only, so question order does not matter. |
| `pairs17.py` | List models against history-only models, the pairs PAIRS13.txt lacks: DyHist on ICEWS14, Re-Temp on GDELT. Same day-block bootstrap (5,000 resamples of test days; ... |
| `published_order.py` | The 17 pairs of Figure 2 with the baselines' published scores in place of our reruns. Means over the seeds we trained. |
| `refix.py` | LogCL's test() builds the global graph from training AND validation facts (its (s, r) lookup is from training only). Our harness used training facts only. Rescore ... |
| `relation_shares.py` |  |
| `reversal.py` | Published order on original and one-copy ICEWS14 (run log #177, #181): list models as released minus CognTKE, by-day bootstrap. Reads the downloaded bucket files. ... |
| `rule_check.py` | No training at all: one fixed ranking rule, scored with history alone, with yesterday's list and with the forecast day's list. Written independently, fixed before the ... |

## experiments/question_list_breadth

| File | Description |
|---|---|
| `an.py` |  |
| `cmp_net.py` |  |
| `feat.cpp` | History and list features of the small network (joint.py / hist_part.py) for chosen steps, sparse. usage: feat IN.bin OUT.bin ROWS LIMIT OUT per chosen step: header ... |
| `gains.py` | Prints the gain from the question list and the effect of the changed lists for every saved run of LogCL and Re-Temp (nan: not in this release). |
| `keep14.sh` | usage: keep14.sh SEED ARM... ; runs the arms one after another, resuming from the checkpoint if killed |
| `lc_logcl.py` |  |
| `lc_test.py` | Real-data test of listcheck on trained models: Re-Temp released and strict, LogCL released and strict (ICEWS14, seed 0). |
| `listcheck.py` | listcheck: does a temporal-knowledge-graph forecaster read the other questions of the forecast day, and does the data reward it? Needs numpy only. data_report(train, ... |
| `net.py` | The small network of joint.py (arm indep = the day's list, arm strict = no list input) on sparse features from feat.cpp. Entities with no feature on a step all score ... |
| `net50.py` | The small network of joint.py (arm indep = the day's list, arm strict = no list input) on sparse features from feat.cpp. Entities with no feature on a step all score ... |
| `one50.py` |  |
| `prep.py` |  |
| `prepf.py` |  |
| `q.sh` | one arm per line of work; arguments: ARM ; runs the sets in order |
| `q2.sh` |  |
| `rule_all.cpp` | The fixed untrained rule of rule_check.py on any temporal knowledge graph, exact and sparse so that it scales to millions of facts. Key of a candidate c for (s,r,?): ... |
| `tr14.py` | real-data trial on CPU: Re-Temp on full ICEWS14 with one control list. usage: tr.py ARM SEED |
| `why.py` | Where does the list's remaining gain on one-row ICEWS18 sit? LogCL and Re-Temp, seed 0, saved GPU scores. |
| `why2.py` |  |
| `why3.py` |  |

## experiments/regcn

| File | Description |
|---|---|
| `compare_transfir.py` | RE-GCN in TransFIR's evaluation setting beside TransFIR with and without the day's question list, from the saved per-question ranks. python ... |
| `lib_regcn.py` | RE-GCN in TransFIR's setting Runs the official RE-GCN code (SIGIR 2021, github.com/Lee-zix/RE-GCN, pinned commit) in the evaluation setting of the TransFIR paper ... |
| `worker.py` | Child process of the RE-GCN Kaggle notebook. `setup` tests the bucket and fetches code and data; `preflight ICEWS14/ICEWS18` checks the model on the GPU and measures ... |

## experiments/score_fusion

| File | Description |
|---|---|
| `fuse.py` | Score-level fusion of ours (closure learner, seed 0 candidates) and CognTKE (top-100 dump), weights fitted on VALID only, evaluated once on TEST. Time-aware filtered ... |
| `fuse3.py` | Three-way score fusion on ICEWS14-style data: ours (closure learner seed-0 candidates) + CognTKE (top-100 dump) + FreqDiff (top-500 dump, ids mapped by name as in ... |
| `fuse4.py` | Three-way score fusion on ICEWS14-style data: ours (closure learner seed-0 candidates) + CognTKE (top-100 dump) + FreqDiff (top-500 dump, ids mapped by name as in ... |
| `long_history_bound.py` | Long-history bound for ICEWS14: add real ICEWS facts from 2005-2013 (ICEWS05-15 days &lt; 3287, i.e. strictly before 2014-01-01; offset verified: ICEWS14 day t == ... |
| `oracle_bound.py` | Theory-first bound for ours + CognTKE on one dataset: per-question oracle and a simple 2-way switch ceiling, from the CognTKE score dump ... |
| `slice_gap.py` | Where would ICEWS14 50.9 have to come from? Per-slice MRR of ours, CognTKE, FreqDiff and their oracles on test. Slices from the facts strictly before the query time ... |
| `text_prior.py` | Text prior for ICEWS14: frozen MiniLM embeddings of entity/relation names -> small MLP + diagonal relation bilinear, trained ONLY on train.txt facts (both directions, ... |
| `witness_factor_bound.py` | Witness-factorized ranking, theory-first bound on ICEWS14 (our seed-0 candidates). Candidate witness level, from facts strictly before t (inverses included): 3 = (s, ... |
| `witness_factor_learned.py` | Witness-factorized re-ranking with a LEARNED query-level predictor of the answer's witness level (ICEWS14). score'(c) = z(score_ours(c)) + lam * log P(level(c) / q). ... |

## experiments/shims/dgl

| File | Description |
|---|---|
| `__init__.py` | Minimal plain-PyTorch stand-in for the few DGL graph operations the FreqDiff/DiffuTKG/NADEx code uses (DGLGraph, ndata/edata, apply_edges, update_all with a sum ... |
| `function.py` |  |

## experiments/shims/fitlog

| File | Description |
|---|---|
| `__init__.py` | Stand-in for the fitlog experiment-tracking package, which FreqDiff imports only to record hyperparameters and metrics in its own dashboard. The run's metrics are ... |

## experiments/shims/torch_scatter

| File | Description |
|---|---|
| `__init__.py` |  |

## experiments/significance

| File | Description |
|---|---|
| `paired.py` | Paired significance of ours vs reproduced baselines on per-question test reciprocal rank (single seeds, joined on (s, r, o, t)). Paired bootstrap (10k resamples of ... |
| `sig_block.py` | Day-block paired bootstrap (fact- and day-clustered: both queries of a fact share a day) and seed-level tests. |

## experiments/stratified_checks

| File | Description |
|---|---|
| `pool2z.py` | Common candidate pool + included/excluded-by-level analysis from saved dumps. Usage: pool2.py DATASET Ours = 4-seed z-ensemble (closure_ensemble arrays; excluded ... |
| `stratum.py` | Split 'all other questions' into: answer is on the day's same-direction list / answer is not on it. Every number from saved per-question ranks; no training. 95% ... |
| `support.py` |  |
| `tt.py` | trained LogCL (released arm, ICEWS14, seed 0), no retraining: test MRR when the names on the day's list are changed |

## experiments/three_seeds

| File | Description |
|---|---|
| `three_seeds.py` | Results with three seeds, from the saved per-question ranks: gain from the question list, its share in the nine relations, the gain on one-row data, TransFIR with the ... |
| `worker.py` | Child process of the six seed notebooks. `setup &lt;units>` tests the bucket and writes code and data; `preflight &lt;model:data>` checks a model on the GPU and ... |

## experiments/transfir

| File | Description |
|---|---|
| `compare_list.py` | TransFIR with and without the day's question list, from the saved per-question ranks. python setup_workspace.py once, for the relation names python ... |
| `lib_transfir.py` | TransFIR Runs the official TransFIR code (ICLR 2026, github.com/zhaodazhuang2333/TransFIR, pinned commit) with its released ICEWS14 settings. The model writes the ... |
| `worker.py` | Child process of the TransFIR Kaggle notebook. `setup` tests the bucket and writes code, data and name vectors; `preflight own/std` checks the model on the GPU and ... |

## experiments/verification

| File | Description |
|---|---|
| `nine_relations_icews0515.py` |  |
| `recompute_08.py` |  |
| `recompute_09.py` |  |
| `recompute_10.py` | every list-model minus history-only pair that our dumps allow, with and without the list |
| `recompute_11.py` | Fig 1 example, 303 Make-a-visit rows, W3 accuracy of every run on ICEWS14 (is 74.4 "above any model we ran"?), Welch test |
| `recompute_12.py` | arithmetic of the new ablation paragraph (web text of LogCL Tables III and IV) and of the omitted HiSMatch row |
| `recompute_13.py` | Independent checks. (a) matched-question list gain, own code; (b) own untrained rule (rank by explicit lexicographic tuple, no big float weights); (c) mirror support; ... |
| `recompute_14.py` | independent recomputation from saved ranks and raw data (one core, numpy only). |
| `recompute_15.py` | checks of the one50/del50 test (project files only, one core). usage: python3 -I r15.py GDELT 24 |
| `recompute_16.py` | Independent recomputation, three parts, run separately: python3 -I r16.py seeds/order/breadth (reads local copies under work). |

## experiments/witness_process

| File | Description |
|---|---|
| `build_rb_nb.py` | Builds notebooks/reciprocal_bayes_molab.py . |
| `build_wp_nb.py` | Builds the molab notebook witness_process_molab.py from wp_lib.py. Output: notebooks/witness_process_molab.py. |
| `rb_lib.py` | Reciprocal Bayes forecasting (RB): a second, exact route to the forward posterior. For an event (s, r, o, t): P(o / s, r) = P(s / o, r^-1) * P(o in the r^-1 subject ... |
| `toy_wel.py` | TOY (synthetic) check of the witness escape ladder: code paths, the Good-Turing answerability law under exchangeable and recency-driven streams, and WEL ranking ... |
| `toy_wp.py` | TOY (synthetic only) checks of the witness process. A. Well-specified: data drawn from the process itself with known parameters -> parameter recovery, level-share ... |
| `wel.py` | Witness escape ladder (WEL): the witness levels read as the context ladder of a relational PPM code. For a query (s, r, t) and the history strictly before t: C3 = ... |
| `wp.py` | The witness process: a hierarchical, recency-discounted Pitman-Yor ladder over witness contexts. Contexts, from most to least specific (each backs off to the next): ... |
| `wp_lib.py` | Witness process (WP) screening library: a hierarchical, recency-discounted Pitman-Yor ladder over witness contexts, fitted by prequential likelihood on TRAINING ... |

## figures

| File | Description |
|---|---|
| `fig_leak.py` | Figure 1. (a) one ICEWS14 test event and the eight entities asked as hosts that day; (b) MRR reduction without the question list, by question group (seed 0). |
| `fig_order.py` | Figure 2. List model (seed 0) minus history-only rerun (all FreqDiff seeds), with and without the list: 17 pairs. Point: mean over the rerun's seeds; bar: lowest to ... |
| `fig_two.py` | Figure 3. (a) TransFIR with and without the question list beside RE-GCN, emerging entities, three-seed means with 95% day-block intervals. (b) Gain from the question ... |

## notebooks

| File | Description |
|---|---|
| `bestofk0515_freqdiff_seed1_molab.py` | Best-of-K audit on ICEWS05-15 with a pinned word graph (FreqDiff, seed 1, GPU). |
| `bestofk0515_freqdiff_seed2_molab.py` | Best-of-K audit on ICEWS05-15 with a pinned word graph (FreqDiff, seed 2, GPU). |
| `bestofk0515_freqdiff_seed3_molab.py` | Best-of-K audit on ICEWS05-15 with a pinned word graph (FreqDiff, seed 3, GPU). |
| `bestofk0515_nadex_seed1_molab.py` | Best-of-K audit on ICEWS05-15 with a pinned word graph (NADEx, seed 1, GPU). |
| `bestofk0515_nadex_seed2_molab.py` | Best-of-K audit on ICEWS05-15 with a pinned word graph (NADEx, seed 2, GPU). |
| `bestofk0515_nadex_seed3_molab.py` | Best-of-K audit on ICEWS05-15 with a pinned word graph (NADEx, seed 3, GPU). |
| `bestofk_freqdiff_molab.py` | Best-of-K audit (GPU): what the authors' unused test-time selection rule would report. |
| `bestofk_nadex_molab.py` | Best-of-K audit (GPU): what the authors' unused test-time selection rule would report. |
| `closure_ablation_seed0_molab.py` | Closure learner, final-configuration ablation (one seed, six datasets). |
| `closure_ablation_seed1_molab.py` | Closure learner, final-configuration ablation (one seed, six datasets). |
| `closure_ablation_seed2_molab.py` | Closure learner, final-configuration ablation (one seed, six datasets). |
| `closure_ablation_seed3_molab.py` | Closure learner, final-configuration ablation (one seed, six datasets). |
| `closure_ensemble_molab.py` | Closure learner: 4-seed ensemble and newcomer layer on ICEWS14/18/05-15. |
| `closure_events_molab.py` | Closure cells for real-world event forecasting (ICEWS14, ICEWS18, ICEWS05-15, GDELT, YAGO, WIKI). |
| `closure_experts_molab.py` | Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts, arbitrated per question. |
| `closure_seeds_molab.py` | Closure learner seed study: our method re-run with extra seeds on ICEWS14/18/05-15. |
| `cogntke_0515_seed0_molab.py` | CognTKE reproduction with score dumps, seed 0: ICEWS05-15. Fully independent notebook. |
| `cogntke_0515_seed1_molab.py` | CognTKE reproduction with score dumps, seed 1: ICEWS05-15 (README 20 epochs + extended to 30). Fully independent notebook. |
| `cogntke_0515_seed1_stop20_molab.py` | CognTKE reproduction with score dumps, seed 1: ICEWS05-15 (stops by itself after the README's 20 epochs). Fully independent notebook. |
| `cogntke_0515_seed2_molab.py` | CognTKE reproduction with score dumps, seed 2: ICEWS05-15 (README 20 epochs + extended to 30). Fully independent notebook. |
| `cogntke_0515_seed2_stop20_molab.py` | CognTKE reproduction with score dumps, seed 2: ICEWS05-15 (stops by itself after the README's 20 epochs). Fully independent notebook. |
| `cogntke_onecopy_molab.py` | CognTKE on ICEWS14 with each event stored once, seeds 0 and 1. Fully independent notebook. |
| `cogntke_seed0_molab.py` | CognTKE reproduction, seed 0: ICEWS14. Fully independent notebook. |
| `cogntke_seed1_molab.py` | CognTKE reproduction, seed 1: ICEWS14. Fully independent notebook. |
| `cogntke_seed2_molab.py` | CognTKE reproduction with score dumps, seed 2: ICEWS14. Fully independent notebook. |
| `cogntke_seed2_nodump_molab.py` | CognTKE reproduction, seed 2: ICEWS14. Fully independent notebook. |
| `cogntke_seed3_molab.py` | CognTKE reproduction, seed 3: ICEWS14. Fully independent notebook. |
| `dgl_parity_molab.py` | Graph-library parity on the GPU: DGL stand-in vs native DGL on trained FreqDiff checkpoints. |
| `dyhist_list_kaggle.ipynb` | DyHist on ICEWS14, with and without the question list of the day |
| `dyhist_list_molab.py` | DyHist on ICEWS14, with and without the question list of the day. Fully independent notebook. |
| `dyhist_onerow_kaggle.ipynb` | DyHist on ICEWS14 with one row per event |
| `freqdiff_seeds_molab.py` | FreqDiff seed study: the authors' code re-trained with extra seeds, to test whether its published numbers reproduce. |
| `gdelt_part1_molab.py` | GDELT, part 1 of 4: our closure learner (seed 0) and FreqDiff (seed 2026). Fully independent notebook. |
| `gdelt_part2_molab.py` | GDELT, part 2 of 4: our closure learner (seed 1) and FreqDiff (seed 1). Fully independent notebook. |
| `gdelt_part3_molab.py` | GDELT, part 3 of 4: our closure learner (seed 2) and FreqDiff (seed 2). Fully independent notebook. |
| `gdelt_part4_molab.py` | GDELT, part 4 of 4: our closure learner (seed 3) and FreqDiff (seed 3). Fully independent notebook. |
| `listcontrols_logcl_molab.py` | LogCL: third seeds, matched list controls and one-row ICEWS18. Fully independent notebook. |
| `listcontrols_retemp_molab.py` | Re-Temp: third seeds, matched list controls, one-row ICEWS18, GDELT and WIKI. Fully independent notebook. |
| `listmodels2_molab.py` | Re-Temp and DiMNet with and without the day's question list, ICEWS18 and ICEWS05-15. Fully independent notebook. |
| `listmodels3_molab.py` | LogCL on ICEWS18, and missing Re-Temp and DiMNet runs on ICEWS14, with and without the day's question list. Fully independent notebook. |
| `listmodels_molab.py` | Re-Temp and DiMNet with and without the day's question list, ICEWS14. Fully independent notebook. |
| `logcl_part2b_molab.py` | LogCL part 2: one row per event, and a second seed, ICEWS14. Fully independent notebook. |
| `logcl_question_list_seed0_molab.py` | LogCL with and without the day's question list, ICEWS14, seed 0. Fully independent notebook. |
| `logcl_question_list_seed1_molab.py` | LogCL with and without the day's question list, ICEWS14, seed 1. Fully independent notebook. |
| `logcl_reverse_kaggle.ipynb` | LogCL on one-row ICEWS18 without same-day reverse events, and its control |
| `nadex_seed10_molab.py` | NADEx reproduction, seed 10: ICEWS14, ICEWS18, ICEWS05-15. Fully independent notebook. |
| `nadex_seed1_molab.py` | NADEx reproduction, seed 1: ICEWS14, ICEWS18, ICEWS05-15. Fully independent notebook. |
| `nadex_seed2_molab.py` | NADEx reproduction, seed 2: ICEWS14, ICEWS18, ICEWS05-15. Fully independent notebook. |
| `nadex_seed3_molab.py` | NADEx reproduction, seed 3: ICEWS14, ICEWS18, ICEWS05-15. Fully independent notebook. |
| `reciprocal_bayes_molab.py` | Reciprocal Bayes forecasting (CPU): does the reverse route P(s / o, r^-1) add to the 4-seed ensemble? |
| `regcn_kaggle.ipynb` | RE-GCN (SIGIR 2021), official code, in the evaluation setting of TransFIR (ICLR 2026) |
| `seeds_1_dyhist_kaggle.ipynb` | DyHist: two more seeds on ICEWS14, original and one row per event |
| `seeds_2_retemp_logcl_kaggle.ipynb` | Re-Temp and LogCL: GDELT and the missing one-row seeds |
| `seeds_3_logcl_icews18_kaggle.ipynb` | LogCL: two more seeds on ICEWS18 with one row per event |
| `seeds_4_transfir_seed1_kaggle.ipynb` | TransFIR on ICEWS18: seed 1 |
| `seeds_5_transfir_seed2_kaggle.ipynb` | TransFIR on ICEWS18: seed 2 |
| `seeds_6_transfir_one_row_kaggle.ipynb` | TransFIR with one row per event: the remaining runs |
| `seeds_7_logcl_reverse_seed1_kaggle.ipynb` | LogCL without same-day reverse events, and its control: seed 1 |
| `seeds_8_logcl_reverse_seed2_kaggle.ipynb` | LogCL without same-day reverse events, and its control: seed 2 |
| `transfir_icews18_kaggle.ipynb` | TransFIR (ICLR 2026) on ICEWS18, with and without the day's question list |
| `transfir_list_kaggle_1of2.ipynb` | TransFIR (ICLR 2026) on ICEWS14, with and without the day's question list: notebook 1 of 2 |
| `transfir_list_kaggle_2of2.ipynb` | TransFIR (ICLR 2026) on ICEWS14, with and without the day's question list: notebook 2 of 2 |
| `transfir_own_icews18_kaggle.ipynb` | TransFIR (ICLR 2026) on ICEWS18, authors' own setting, with and without the day's question list |
| `transfir_own_icews18_seeds_kaggle.ipynb` | TransFIR (ICLR 2026) on ICEWS18, authors' own setting: seeds 1 and 2, with and without the day's question list |
| `transfir_own_seeds_kaggle.ipynb` | TransFIR (ICLR 2026) on ICEWS14, authors' own setting: seeds 1 and 2, with and without the day's question list |
| `transfir_seeds_kaggle.ipynb` | TransFIR (ICLR 2026) on ICEWS14: seeds 1 and 2, with and without the day's question list |
| `witness_process_molab.py` | Witness process screening (CPU): does one fitted generative process predict the witness-level laws, and does it add to the 4-seed ensemble? |
