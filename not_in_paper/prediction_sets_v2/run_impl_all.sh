#!/bin/sh
set -e
cd work/dglcheck/conf
for n in ICEWS05-15 YAGO WIKI ICEWS18; do
  HF_N=$n python3 - <<'PY' 2>&1 | grep -v Warn
import os
from huggingface_hub import download_bucket_files
n = os.environ["HF_N"]
if n in ("YAGO", "WIKI"):
    fs = [(f"closure_ensemble_yw/cands/{n}_seed{s}.pkl", f"cand_{n}_s{s}.pkl") for s in range(4)]
else:
    fs = [(f"closure_experts/cands/{n}.pkl", f"cand_{n}_s0.pkl")] + [(f"closure_ensemble/cands/{n}_seed{s}.pkl", f"cand_{n}_s{s}.pkl") for s in (1, 2, 3)]
download_bucket_files(os.environ["HF_BUCKET"], files=[(a, "work/dglcheck/conf/" + b) for a, b in fs], token=os.environ["HF_TOKEN"])
print(n, "downloaded", flush=True)
PY
  python3 -u not_in_paper/prediction_sets_v2/implementable.py $n cand_${n}_s0.pkl cand_${n}_s1.pkl cand_${n}_s2.pkl cand_${n}_s3.pkl
  rm -f cand_${n}_s*.pkl
done
echo ALL_DONE
