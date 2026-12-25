#!/bin/bash
# one arm per line of work; arguments: ARM ; runs the sets in order
export CHUNK=2 NT=1 OMP_NUM_THREADS=1
for d in tkgl-smallpedia GDELT tkgl-polecat; do [ -f net_${d}_$1_0.json ] || python3 net.py $d $1 0 > net_${d}_$1_0.log 2>&1; done
