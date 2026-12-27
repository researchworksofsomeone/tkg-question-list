"""Prepares the folder work/ that the analysis scripts read. Run from the root of this repository:

    python setup_workspace.py            benchmark data + copies of the saved results (needs numpy)
    python setup_workspace.py --logcl    the same, plus LogCL's repository with the one-row ICEWS14 and ICEWS18 data
                                         (needs git, numpy, scipy, pandas and torch; runs LogCL's own ent2word.py)

Nothing is uploaded. Running it again only adds what is missing."""
import glob, os, shutil, subprocess, sys, tarfile, urllib.request
import numpy as np

RAW = "work/nng/work/data/raw/"
URL = "https://github.com/Lee-zix/RE-GCN/raw/master/data-release.tar.gz"   # the standard splits of Li et al. (2021)


def data():
    if not os.path.exists(RAW + "data/GDELT/train.txt"):
        os.makedirs(RAW, exist_ok=True); tgz = RAW + "data-release.tar.gz"; print("downloading", URL)
        urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as f:
            f.extractall(RAW, [m for m in f.getmembers() if not os.path.basename(m.name).startswith("._")], filter="data")
        os.remove(tgz)
    for ds in ("ICEWS14s", "ICEWS18", "ICEWS05-15"):
        if not os.path.exists(f"{RAW}data/{ds}_one/train.txt"):
            subprocess.run([sys.executable, "experiments/one_row_and_small_network/onecopy_data.py", ds], check=True, stdout=subprocess.DEVNULL)
    print("data ready in", RAW + "data")


def copy(src, dst):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(src, dst)


def rescored(name, dst):
    """First LogCL runs: only the rescored file is in this release. Its 'ours' column holds the ranks of the original run."""
    if not os.path.exists(dst):
        z = np.load(f"results/list_controls/refix/{name}.npz"); os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, test_rank=z["ours"], test_question=z["question"])


def results():
    for f in glob.glob("results/list_models/*"):      # listmodels -> liveL, listmodels2 -> liveM, listmodels3 -> liveN
        copy(f, f"work/lcl/{'liveL' if 'listmodels__' in f else 'liveM' if 'listmodels2__' in f else 'liveN'}/{os.path.basename(f)}")
    for f in glob.glob("results/list_controls/listcontrols_*"):
        copy(f, "work/gpu/" + os.path.basename(f))
    for arm in ("released", "strict"):
        for s in (0, 1):
            rescored(f"logcl_orig_{arm}_seed{s}", f"work/lcl/live/logcl_question_list_seed{s}__arrays__logcl_{arm}_seed{s}.npz")
        rescored(f"logcl_orig_{arm}_seed1", f"work/lcl/live2b/logcl_part2b__arrays__logcl_orig_{arm}_seed1.npz")
        rescored(f"logcl_one_{arm}_seed0", f"work/lcl/live2b/logcl_part2b__arrays__logcl_one_{arm}_seed0.npz")
        rescored(f"logcl_cl_{arm}_seed0", f"work/lcl/live2b/logcl_part2b__arrays__logcl_cl_{arm}_seed0.npz")
    for f in glob.glob("experiments/question_list_breadth/out/net_*"):
        copy(f, "work/tgb2/aud/" + os.path.basename(f))
    for f in glob.glob("experiments/one_row_and_small_network/wiki/*"):
        copy(f, "work/fs/g/" + os.path.basename(f))
    print("saved results copied into work/")


def logcl():
    sys.path.insert(0, "experiments/one_row_icews18_cpu"); import ev
    ev.fetch_logcl("work/lcl", print, ("ICEWS14", "ICEWS18"))
    if not os.path.exists("work/ctl/LogCL"): shutil.copytree("work/lcl/LogCL", "work/ctl/LogCL")
    ev.make_one_copy("work/ctl/LogCL", print); ev.make_one_copy_18("work/ctl/LogCL", print)
    shutil.copyfile("experiments/one_row_icews18_cpu/ev.py", "work/ctl/ev.py")


if __name__ == "__main__":
    if not os.path.isdir("results/list_controls"): raise SystemExit("run this from the root of the repository")
    data(); results()
    if "--logcl" in sys.argv: logcl()
