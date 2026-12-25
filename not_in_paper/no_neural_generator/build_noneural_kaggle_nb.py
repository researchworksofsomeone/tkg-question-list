"""Kaggle (CPU) version of the neural-free candidate-generator notebook, seed S.
The molab notebook exported to .ipynb in topological order, marimo display calls replaced by IPython, work folder under
/kaggle/working. Code is otherwise identical (same library, config, bucket folder closure_noneural_gen/, resume).
Usage: python3 build_noneural_kaggle_nb.py SEED [HOURS_TEXT]"""
import json, re, subprocess, sys
ROOT = "."
S = int(sys.argv[1])
HOURS = sys.argv[2] if len(sys.argv) > 2 else "about 15-25 h"
SRC = f"{ROOT}/not_in_paper/notebooks/closure_noneural_gen_seed{S}_molab.py"
OUT = f"{ROOT}/not_in_paper/notebooks/closure_noneural_gen_kaggle_seed{S}.ipynb"
tmp = f"/tmp/nn_export_{S}.ipynb"
subprocess.run(["marimo", "export", "ipynb", "--sort", "topological", SRC, "-o", tmp], check=True, capture_output=True)
nb = json.load(open(tmp))
cells = nb["cells"]
def src(c): return "".join(c["source"])
def setsrc(c, s): c["source"] = s.splitlines(keepends=True)
def rep(c, a, b):
    s = src(c); assert s.count(a) == 1, (a[:60], s.count(a)); setsrc(c, s.replace(a, b))

rep(cells[0], "import marimo as mo\n", "")
bucket = [c for c in cells if 'os.environ.get("EV_WORK", "ex_work")' in src(c)]
assert len(bucket) == 1
rep(bucket[0], 'os.environ.get("EV_WORK", "ex_work")',
    'os.environ.get("EV_WORK", "/kaggle/working/ex_work" if os.path.isdir("/kaggle/working") else "ex_work")')
rep(cells[-1], "mo.md(REPORT)", "from IPython.display import Markdown, display\ndisplay(Markdown(REPORT))")
for c in cells:
    if c["cell_type"] == "code":
        assert not re.search(r"\bmo\.", src(c)), src(c)[:80]
    if c["cell_type"] == "code" and "return" in src(c).split("\n")[-1:]:
        pass
howto = {"cell_type": "markdown", "metadata": {}, "source": f'''# Closure learner without any neural model, seed {S} — Kaggle version

**Before you press Run All:**
1. Settings → Accelerator: **None** (CPU). Settings → **Internet: On** (it downloads the RE-GCN data and writes to the Hugging Face bucket).
2. Run All. Nothing else to click.

**Time on Kaggle (4 CPU cores):** {HOURS} for all six datasets, which is longer than Kaggle's 12-hour session limit.
When the session stops, open the notebook again and press Run All: finished datasets are skipped and the running one
continues from its last bucket checkpoint (saved every 10 minutes), so nothing finished is recomputed.

**Seeds.** Seeds 0-3 are four separate notebooks; run them in separate Kaggle sessions at the same time if you can.

**Results:** `hf://buckets/<HF_BUCKET>/closure_noneural_gen/` (results/, arrays/, reports/REPORT_seed{S}.md).
Set HF_BUCKET and HF_TOKEN first (for example as Kaggle secrets copied into the environment), or a local folder.
'''.splitlines(keepends=True)}
cells.insert(0, howto)
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3.11"},
                  "kaggle": {"accelerator": "none", "isInternetEnabled": True, "language": "python",
                             "sourceType": "notebook", "isGpuEnabled": False}}
nb["nbformat"], nb["nbformat_minor"] = 4, 5
for k, c in enumerate(cells):
    c.setdefault("metadata", {}); c["id"] = f"nn{S}-cell-{k:02d}"
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
json.dump(nb, open(OUT, "w"), indent=1)
print("built", OUT, len(cells), "cells")
