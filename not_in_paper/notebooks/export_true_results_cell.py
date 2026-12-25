# ===================================================================================================================
# ICML 2027 study: download every real result from the Hugging Face bucket and pack it into one zip.
# Standalone: paste into a NEW molab notebook as one cell and run. Set HF_BUCKET and HF_TOKEN first.
# Nothing is computed or retrained here: every number comes from the files the runs wrote to the bucket.
# HF_BUCKET and HF_TOKEN are read from the environment.
# ===================================================================================================================
import os, sys, json, time, zipfile, hashlib, subprocess, importlib, importlib.util, shutil, datetime

HF_BUCKET = os.environ["HF_BUCKET"]
HF_TOKEN = os.environ["HF_TOKEN"]
OUT_DIR = os.path.abspath("icml2027_results_export")
STAMP = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
ZIP_NAME = f"icml2027_true_results_{STAMP}.zip"

# Every folder that produced a reported result, and the stage of the consolidated notebook it corresponds to.
RUNS = {
    "closure_events": "first run on all 6 datasets; its 9 arms are the ablation table (stage 7)",
    "closure_experts": "closure learner seed 0 on ICEWS + FreqDiff seed 2026 + expert arbiter (stages 1-3)",
    "closure_seeds": "closure learner seeds 1-3 on ICEWS14/18/05-15 (stage 1)",
    "freqdiff_seeds": "FreqDiff seeds 1-3 on ICEWS14/18/05-15 (stage 2)",
    "gdelt_part1": "GDELT: closure learner seed 0 + FreqDiff seed 2026 (stages 1-2)",
    "gdelt_part2": "GDELT: closure learner seed 1 + FreqDiff seed 1 (stages 1-2)",
    "gdelt_part3": "GDELT: closure learner seed 2 + FreqDiff seed 2 (stages 1-2)",
    "gdelt_part4": "GDELT: closure learner seed 3 + FreqDiff seed 3 (stages 1-2)",
    "wide_yago_wiki": "YAGO and WIKI: closure learner seeds 0-3 (stage 1)",
    "closure_ensemble": "ICEWS: seeds 1-3 rerun with dumps + 4-seed ensemble + newcomer layer (stages 1, 4)",
    "closure_ensemble_yw": "YAGO and WIKI: seeds 0-3 with dumps + ensemble + newcomer layer (stages 1, 4)",
    "nadex_seed1": "NADEx seed 1, ICEWS14/18/05-15 (stage 5)",
    "nadex_seed2": "NADEx seed 2 (stage 5)",
    "nadex_seed3": "NADEx seed 3 (stage 5)",
    "cogntke_seed0": "CognTKE ICEWS14 seed 0 (stage 6)",
    "cogntke_seed1": "CognTKE ICEWS14 seed 1 (stage 6)",
    "cogntke_seed2": "CognTKE ICEWS14 seed 2, with score dump (stage 6)",
    "cogntke_0515_seed0": "CognTKE ICEWS05-15 seed 0, with score dump (stage 6)",
    "witness_law": "witness levels per dataset; per-level MRR of each model (stage 8)",
    "witness_closure": "chess lab, 9 rule systems (stage 9)",
}
# What goes in the zip: results, reports, logs and per-question arrays. Left out (and listed in MANIFEST.csv with
# their sizes): training checkpoints, candidate dumps, raw data and model weights, about 150 GB in total.
KEEP = ("results", "reports", "logs", "arrays", "evals")
LEAVE_OUT = ("ckpt", "cands", "data", "models", "freqdiff", "claims", "_probe")

# ---- 1. the Hugging Face client (Storage Buckets need huggingface_hub >= 1.5) ---------------------------------------
def _hf_ok():
    if importlib.util.find_spec("huggingface_hub") is None:
        return False
    from importlib.metadata import version
    return tuple(int(x) for x in version("huggingface_hub").split(".")[:2]) >= (1, 5)

if not _hf_ok():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub>=1.5"], check=True)
    importlib.invalidate_caches()
    for _m in [m for m in sys.modules if m == "huggingface_hub" or m.startswith("huggingface_hub.")]:
        del sys.modules[_m]
from huggingface_hub import HfApi, download_bucket_files

api = HfApi(token=HF_TOKEN)
if not hasattr(api, "list_bucket_tree"):
    raise RuntimeError("huggingface_hub is too old for Storage Buckets; restart the kernel and run this cell again")

# ---- 2. list the bucket and choose the files ----------------------------------------------------------------------
t0 = time.time()
listing = {}
for item in api.list_bucket_tree(HF_BUCKET, recursive=True, token=HF_TOKEN):
    if getattr(item, "type", "file") == "file":
        listing[item.path] = int(getattr(item, "size", 0) or 0)
if not listing:
    raise RuntimeError(f"the bucket {HF_BUCKET} lists no files: check the bucket id and the token")
missing_runs = [r for r in RUNS if not any(p.startswith(r + "/") for p in listing)]
if missing_runs:
    raise RuntimeError(f"these run folders are not in the bucket: {missing_runs}")

def _wanted(path):
    parts = path.split("/")
    return (parts[0] in RUNS and len(parts) >= 3 and parts[1] in KEEP
            and not any(x in parts for x in LEAVE_OUT) and not path.endswith((".tmp", ".part")))

take = sorted(p for p in listing if _wanted(p))
skip = sorted(p for p in listing if p.split("/")[0] in RUNS and not _wanted(p))
print(f"bucket {HF_BUCKET}: {len(listing)} files. Taking {len(take)} files "
      f"({sum(listing[p] for p in take) / 1e6:.0f} MB); leaving out {len(skip)} files "
      f"({sum(listing[p] for p in skip) / 1e9:.1f} GB of checkpoints, dumps, data and weights).", flush=True)

# ---- 3. download (batched; every file checked against its listed size) ---------------------------------------------
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
FILES = os.path.join(OUT_DIR, "bucket")
os.makedirs(FILES)
for i in range(0, len(take), 200):
    part = take[i:i + 200]
    for p in part:
        os.makedirs(os.path.dirname(os.path.join(FILES, p)), exist_ok=True)
    download_bucket_files(HF_BUCKET, [(p, os.path.join(FILES, p)) for p in part], token=HF_TOKEN)
    print(f"  downloaded {min(i + 200, len(take))}/{len(take)} files", flush=True)
bad = [p for p in take if not os.path.exists(os.path.join(FILES, p))
       or os.path.getsize(os.path.join(FILES, p)) != listing[p]]
if bad:
    raise RuntimeError(f"{len(bad)} files are missing or have the wrong size after download, e.g. {bad[:5]}")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# ---- 4. the summary tables, read straight from the result files -----------------------------------------------------
def J(rel):
    p = os.path.join(FILES, rel)
    if not os.path.exists(p):
        raise FileNotFoundError(f"expected result file not in the bucket: {rel}")
    with open(p) as f:
        return json.load(f)

def at(d, *keys):
    for k in keys:
        d = d[k]
    return float(d)

def ms(vals):
    import statistics as st
    v = [100 * x for x in vals]
    return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"

ICEWS = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
ALL6 = ICEWS + ["GDELT", "YAGO", "WIKI"]
rows, seedrows = {}, []

def add(method, ds, vals, src):
    rows.setdefault(method, {})[ds] = f"{ms(vals)} ({len(vals)})"
    seedrows.append(f"| {method} | {ds} | " + ", ".join(f"{100 * v:.2f}" for v in vals) + f" | {src} |")

# ours: seed 0 from closure_experts, seeds 1-3 from closure_seeds (ICEWS); GDELT parts; YAGO/WIKI from wide_yago_wiki
for n in ICEWS:
    add("closure learner (ours)", n, [at(J(f"closure_experts/results/closure_{n}.json"), "results", "test", "full", "MRR")]
        + [at(J(f"closure_seeds/results/closure_{n}_seed{s}.json"), "results", "test", "full", "MRR") for s in (1, 2, 3)],
        "closure_experts (seed 0), closure_seeds (1-3)")
add("closure learner (ours)", "GDELT", [at(J(f"gdelt_part{s + 1}/results/ours_GDELT_seed{s}.json"), "results", "test", "full", "MRR")
                                        for s in range(4)], "gdelt_part1-4")
for n in ("YAGO", "WIKI"):
    add("closure learner (ours)", n, [at(J(f"wide_yago_wiki/results/ours_{n}_seed{s}.json"), "results", "test", "full", "MRR")
                                      for s in range(4)], "wide_yago_wiki")
# the reruns with candidate dumps (inputs of the ensemble)
for n in ICEWS:
    add("ours, rerun with dumps (seeds 1-3)", n, [at(J(f"closure_ensemble/results/closure_{n}_seed{s}.json"), "results", "test", "full", "MRR")
                                                  for s in (1, 2, 3)], "closure_ensemble")
for n in ("YAGO", "WIKI"):
    add("ours, rerun with dumps (seeds 0-3)", n, [at(J(f"closure_ensemble_yw/results/closure_{n}_seed{s}.json"), "results", "test", "full", "MRR")
                                                  for s in range(4)], "closure_ensemble_yw")
ens = {}
for n in ICEWS:
    ens[n] = J(f"closure_ensemble/results/ensemble_{n}.json")
for n in ("YAGO", "WIKI"):
    ens[n] = J(f"closure_ensemble_yw/results/ensemble_{n}.json")
rows["ours, 4-seed ensemble + newcomer layer"] = {n: f"{100 * at(e, 'final', 'test'):.2f}" for n, e in ens.items()}
# FreqDiff: seed 2026 from closure_experts, seeds 1-3 from freqdiff_seeds; GDELT parts
for n in ICEWS:
    add("FreqDiff, reproduced", n, [at(J(f"closure_experts/results/freqdiff_{n}.json"), "test", "MRR")]
        + [at(J(f"freqdiff_seeds/results/{n}_seed{s}.json"), "test", "MRR") for s in (1, 2, 3)],
        "closure_experts (seed 2026), freqdiff_seeds (1-3)")
add("FreqDiff, reproduced", "GDELT", [at(J(f"gdelt_part{k + 1}/results/freqdiff_GDELT_seed{s}.json"), "test", "MRR")
                                      for k, s in enumerate((2026, 1, 2, 3))], "gdelt_part1-4")
for n in ICEWS:
    add("NADEx, reproduced (README test flags)", n, [at(J(f"nadex_seed{s}/results/nadex_{n}_seed{s}.json"), "test", "MRR")
                                                     for s in (1, 2, 3)], "nadex_seed1-3")
    add("NADEx, reproduced (default flags)", n, [at(J(f"nadex_seed{s}/results/nadex_{n}_seed{s}.json"), "default_flags", "test", "MRR")
                                                 for s in (1, 2, 3)], "nadex_seed1-3")
cg14 = [J(f"cogntke_seed{s}/results/cogntke_ICEWS14_seed{s}.json") for s in (0, 1, 2)]
cg05 = [J("cogntke_0515_seed0/results/cogntke_ICEWS05-15_seed0.json")]
add("CognTKE, reproduced (ties half)", "ICEWS14", [at(r, "ties_half", "test", "MRR") for r in cg14], "cogntke_seed0-2")
add("CognTKE, reproduced (ties half)", "ICEWS05-15", [at(r, "ties_half", "test", "MRR") for r in cg05], "cogntke_0515_seed0")
add("CognTKE, reproduced (authors' ranking)", "ICEWS14", [at(r, "test", "MRR") for r in cg14], "cogntke_seed0-2")
add("CognTKE, reproduced (authors' ranking)", "ICEWS05-15", [at(r, "test", "MRR") for r in cg05], "cogntke_0515_seed0")
PUBLISHED = {
    "FreqDiff (paper)": {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7, "GDELT": 25.0},
    "NADEx (paper)": {"ICEWS14": 49.0, "ICEWS18": 36.8, "ICEWS05-15": 52.2, "GDELT": 23.7},
    "CognTKE (paper)": {"ICEWS14": 46.1, "ICEWS18": 35.2, "ICEWS05-15": 53.1},
    "DiffuTKG (paper)": {"ICEWS14": 47.6, "ICEWS18": 35.7, "ICEWS05-15": 49.0, "GDELT": 21.4},
    "TiRGN (paper)": {"ICEWS14": 44.0, "ICEWS18": 33.7, "ICEWS05-15": 50.0, "GDELT": 21.7},
    "best rerun in Gastinger et al. 2024": {"YAGO": 90.9, "WIKI": 82.3},
}
for k, v in PUBLISHED.items():
    rows[k] = {n: f"{x:.1f}" for n, x in v.items()}
main = ["| method | " + " | ".join(ALL6) + " |", "|---|" + "---|" * len(ALL6)]
main += [f"| {m} | " + " | ".join(r.get(n, "-") for n in ALL6) + " |" for m, r in rows.items()]

hits = ["| method | dataset | MRR | H@1 | H@3 | H@10 |", "|---|---|---|---|---|---|"]
def _hits(method, ds, recs, keys):
    import statistics as st
    vals = []
    for k in keys:
        try:
            vals.append(f"{100 * st.mean(at(r, *k) for r in recs):.2f}")
        except (KeyError, TypeError):
            vals.append("-")
    hits.append(f"| {method} | {ds} | " + " | ".join(vals) + " |")
_ok = [("results", "test", "full", x) for x in ("MRR", "H1", "H3", "H10")]
for n in ICEWS:
    _hits("ours", n, [J(f"closure_experts/results/closure_{n}.json")] + [J(f"closure_seeds/results/closure_{n}_seed{s}.json") for s in (1, 2, 3)], _ok)
_hits("ours", "GDELT", [J(f"gdelt_part{s + 1}/results/ours_GDELT_seed{s}.json") for s in range(4)], _ok)
for n in ("YAGO", "WIKI"):
    _hits("ours", n, [J(f"wide_yago_wiki/results/ours_{n}_seed{s}.json") for s in range(4)], _ok)
for n in ICEWS:
    _hits("NADEx (README flags)", n, [J(f"nadex_seed{s}/results/nadex_{n}_seed{s}.json") for s in (1, 2, 3)],
          [("test", x) for x in ("MRR", "hits1", "hits3", "hits10")])

arb = ["| dataset | ours | FreqDiff | expert arbiter | two-model oracle |", "|---|---|---|---|---|"]
for n in ICEWS:
    b = J(f"closure_experts/results/blend_{n}.json")
    arb.append(f"| {n} | {100 * at(b, 'test', 'ours'):.2f} | {100 * at(b, 'test', 'freqdiff'):.2f} | "
               f"{100 * at(b, 'test', 'blend'):.2f} | {100 * float(b['oracle']):.2f} |")

ensr = ["| dataset | single seeds, mean | ensemble (combination) | + newcomer layer | layer used |", "|---|---|---|---|---|"]
for n, e in ens.items():
    ensr.append(f"| {n} | {100 * float(e['single_seed_mean']):.2f} | {100 * at(e, 'test', e['combination']):.2f} "
                f"({e['combination']}) | {100 * at(e, 'final', 'test'):.2f} | {e['newcomer_layer']['used']} |")
lvl = ["| dataset | level | n | ours, seed 0 | ensemble + layer |", "|---|---|---|---|---|"]
for n, e in ens.items():
    for name, v in e.get("by_witness_test", {}).items():
        if v.get("n"):
            lvl.append(f"| {n} | {name} | {v['n']} | {100 * float(v['seed0']):.2f} | {100 * float(v['final']):.2f} |")

wit = ["| dataset | share per witness level (W3, W2, W1, W0, Wn) |", "|---|---|"]
witm = ["| dataset | model | per-level test MRR (W3, W2, W1, W0, Wn) |", "|---|---|---|"]
for n in ALL6:
    w = J(f"witness_law/results/witness_{n}.json")
    wit.append(f"| {n} | " + ", ".join(f"{k.split()[0]} {100 * v:.1f}%" for k, v in w["share"].items()) + " |")
    for m, lv in (w.get("models") or {}).items():
        witm.append(f"| {n} | {m} | " + ", ".join(f"{k.split()[0]} " + ("-" if v["MRR"] is None else f"{100 * v['MRR']:.1f}")
                                                  for k, v in lv.items()) + " |")

ARMS = ["full", "no_neural", "no_graph_cell", "no_name_cells", "no_two_hop", "no_rule_cells", "no_popularity",
        "cells_only_recurrency", "neural_only"]
abl = ["| dataset | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
for n in ALL6:
    t = J(f"closure_events/results/{n}.json")["results"]["test"]
    abl.append(f"| {n} | " + " | ".join(f"{100 * t[a]['MRR']:.2f}" if a in t else "-" for a in ARMS) + " |")

chess_board = open(os.path.join(FILES, "witness_closure/reports/SCOREBOARD.md")).read() \
    if os.path.exists(os.path.join(FILES, "witness_closure/reports/SCOREBOARD.md")) else "(no scoreboard file)"

SUMMARY = (
    "# ICML 2027 study: every result, read from the bucket\n\n"
    f"Exported {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC from hf://buckets/{HF_BUCKET}. Test set, time-aware "
    "filtered MRR x100, ties counted half unless stated. `±` is the sample sd over seeds; the number of seeds is in brackets.\n\n"
    "## Main table\n\n" + "\n".join(main)
    + "\n\n## Every seed\n\n| method | dataset | test MRR per seed | source folder |\n|---|---|---|---|\n" + "\n".join(seedrows)
    + "\n\n## Hits (mean over seeds)\n\n" + "\n".join(hits)
    + "\n\n## Seed ensemble + newcomer layer\n\n" + "\n".join(ensr)
    + "\n\n### Per witness level\n\n" + "\n".join(lvl)
    + "\n\n## Expert arbiter (ours seed 0 + FreqDiff seed 2026, fitted on valid)\n\n" + "\n".join(arb)
    + "\n\n## Witness levels\n\n" + "\n".join(wit) + "\n\n" + "\n".join(witm)
    + "\n\n## Ablations (closure_events run, one arbiter per arm)\n\n" + "\n".join(abl)
    + "\n\n## Chess lab scoreboard\n\n" + chess_board + "\n"
)
with open(os.path.join(OUT_DIR, "SUMMARY.md"), "w") as f:
    f.write(SUMMARY)
with open(os.path.join(OUT_DIR, "RUNS.md"), "w") as f:
    f.write("# Run folders in the bucket and what each produced\n\n| folder | what it is |\n|---|---|\n"
            + "\n".join(f"| {k} | {v} |" for k, v in RUNS.items()) + "\n")
with open(os.path.join(OUT_DIR, "MANIFEST.csv"), "w") as f:
    f.write("path,bytes,in_zip,sha256\n")
    _taken = set(take)
    for p in sorted(p for p in listing if p.split("/")[0] in RUNS):
        inz = p in _taken
        f.write(f"{p},{listing[p]},{'yes' if inz else 'no'},{sha256(os.path.join(FILES, p)) if inz else ''}\n")

# ---- 5. the zip, saved next to the notebook and uploaded to the bucket ----------------------------------------------
zpath = os.path.abspath(ZIP_NAME)
with zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            full = os.path.join(root, fn)
            z.write(full, os.path.join("icml2027_true_results", os.path.relpath(full, OUT_DIR)))
os.replace(zpath + ".part", zpath)
with zipfile.ZipFile(zpath) as z:
    if z.testzip() is not None:
        raise RuntimeError(f"zip check failed: {z.testzip()}")
# a small zip of the tables and result files (no arrays), small enough to download straight from this cell
spath = os.path.abspath(ZIP_NAME.replace(".zip", "_tables.zip"))
with zipfile.ZipFile(spath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, OUT_DIR)
            if rel.split(os.sep)[0] != "bucket" or rel.split(os.sep)[2] in ("results", "reports", "logs"):
                z.write(full, os.path.join("icml2027_true_results", rel))
print(f"  small zip (tables, results, reports, logs; no arrays): {spath} ({os.path.getsize(spath) / 1e6:.1f} MB)")
api.batch_bucket_files(HF_BUCKET, add=[(zpath, f"exports/{ZIP_NAME}"), (spath, f"exports/{ZIP_NAME.replace('.zip', '_tables.zip')}")], token=HF_TOKEN)
up = {i.path: i for i in api.list_bucket_tree(HF_BUCKET, prefix="exports", recursive=True, token=HF_TOKEN)}
if f"exports/{ZIP_NAME}" not in up:
    raise RuntimeError(f"the zip was written locally ({zpath}) but is not listed in the bucket after upload")
print(f"\nDONE in {(time.time() - t0) / 60:.1f} min.\n  zip here: {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB)\n"
      f"  and in the bucket: hf://buckets/{HF_BUCKET}/exports/{ZIP_NAME}\n"
      f"  inside: SUMMARY.md (all tables), RUNS.md, MANIFEST.csv (every file with size and sha256), bucket/ (the files)")
try:
    import marimo as mo
    with open(spath, "rb") as _f:
        _out = mo.vstack([mo.md(f"**Full zip:** `{zpath}` (molab file panel) and `hf://buckets/{HF_BUCKET}/exports/{ZIP_NAME}`"),
                          mo.download(data=_f.read(), filename=os.path.basename(spath),
                                      label=f"Download {os.path.basename(spath)}"),
                          mo.md(SUMMARY)])
except ImportError:
    _out = None
_out
