#!/bin/bash
export CHUNK=2 NT=1 OMP_NUM_THREADS=1
for x in "GDELT indep" "tkgl-polecat strict" "tkgl-polecat indep" "tkgl-smallpedia indep"; do set -- $x; [ -f net_$1_$2_0.json ] || python3 net.py $1 $2 0 >> net_$1_$2_0.log 2>&1; done
