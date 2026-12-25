"""Kaggle version of the witness-transfer notebook: the marimo notebook exported to .ipynb (topological order), with
the marimo display calls replaced by IPython ones and Kaggle paths. Code is otherwise identical.
Writes not_in_paper/notebooks/witness_transfer_kaggle.ipynb."""
import json, os, re, subprocess, sys
ROOT = "."
SRC = f"{ROOT}/not_in_paper/notebooks/witness_transfer_molab.py"
OUT = f"{ROOT}/not_in_paper/notebooks/witness_transfer_kaggle.ipynb"
tmp = "/tmp/wt_export.ipynb"
subprocess.run(["marimo", "export", "ipynb", "--sort", "topological", SRC, "-o", tmp], check=True, capture_output=True)
nb = json.load(open(tmp))
cells = nb["cells"]

def src(c): return "".join(c["source"])
def setsrc(c, s): c["source"] = s.splitlines(keepends=True)

def rep(c, a, b):
    s = src(c); assert s.count(a) == 1, (a[:60], s.count(a)); setsrc(c, s.replace(a, b))

setup = cells[0]
rep(setup, "import marimo as mo\n", "")
rep(setup, 'WORK = os.path.abspath(os.environ.get("WT_WORK", "wt_work"))',
    'WORK = os.path.abspath(os.environ.get("WT_WORK", "/kaggle/working/wt_work" if os.path.isdir("/kaggle/working") else "wt_work"))')
last = cells[-1]
rep(last, '''with open(_z, "rb") as _f:
    _dl = mo.download(_f.read(), filename="witness_transfer_results.zip", label="Download the results zip")
mo.vstack([_dl, mo.md(REPORT)])''', '''from IPython.display import Markdown, display
print(f"results zip: {_z} (also in the bucket: witness_transfer/exports/witness_transfer_results.zip)")
display(Markdown(REPORT))''')
for c in cells:
    if c["cell_type"] == "code":
        assert not re.search(r"\bmo\.", src(c)), src(c)[:80]
intro = [c for c in cells if c["cell_type"] == "markdown"][0]
s = src(intro)
i, j = s.index("**Compute.**"), s.index("No buttons, no time limit")
setsrc(intro, s[:i] + '''**Compute (Kaggle).** CPU session, no accelerator, 4 cores and 30 GB RAM. Measured on a comparable 4-core machine:
phase A 30-50 min per dataset, phase C 10-35 min per target, phase B 6-7 min for ICEWS14 / YAGO test and about 3-4 h for
GDELT. Total about 9-12 h, close to Kaggle's 12-hour session limit, so the run may need a second session (see below).
Peak RAM expected 12-16 GB.

''' + s[j:].replace("No buttons, no time limit, no retries.", "No buttons, no retries."))
howto = {"cell_type": "markdown", "metadata": {}, "source": '''# Witness transfer — Kaggle version

**Before you press Run All:**
1. Settings → Accelerator: **None** (CPU). Settings → **Internet: On** (the notebook downloads the RE-GCN data and writes to the Hugging Face bucket).
2. Run All. Nothing else to click.

**If the session stops** (Kaggle's 12-hour limit, or any disconnect): open the notebook again and Run All. Every finished
phase and a phase-B checkpoint every 10 minutes are already in the bucket, so it continues where it stopped; nothing is
recomputed.

**Results:** `hf://buckets/<HF_BUCKET>/witness_transfer/` (reports/REPORT.md, exports/witness_transfer_results.zip).
Set HF_BUCKET and HF_TOKEN first (for example as Kaggle secrets copied into the environment), or a local folder.
'''.splitlines(keepends=True)}
cells.insert(0, howto)
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3.11"},
                  "kaggle": {"accelerator": "none", "isInternetEnabled": True, "language": "python", "sourceType": "notebook", "isGpuEnabled": False}}
nb["nbformat"], nb["nbformat_minor"] = 4, 5
for k, c in enumerate(cells):
    c.setdefault("metadata", {}); c["id"] = f"wt-cell-{k:02d}"
    if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None
json.dump(nb, open(OUT, "w"), indent=1)
print("built", OUT, len(cells), "cells")
