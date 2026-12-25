#!/bin/bash
# usage: keep14.sh SEED ARM... ; runs the arms one after another, resuming from the checkpoint if killed
cd work/ctl; export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 MALLOC_CONF=background_thread:true,metadata_thp:auto,dirty_decay_ms:30000,muzzy_decay_ms:30000,narenas:2,thp:always
s=$1; shift; for a in "$@"; do n=0; until [ -f R14/res_${a}_$s.json ] || [ $n -ge 8 ]; do n=$((n+1)); python3 tr14.py $a $s 1 >> R14/${a}_$s.log 2>&1; echo "exit $? $(date -u +%T)" >> R14/${a}_$s.log; sleep 3; done; done
