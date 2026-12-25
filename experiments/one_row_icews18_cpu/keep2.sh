#!/bin/bash
# restarts an arm from its checkpoint if it is killed for memory
cd work/ctl; export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 MALLOC_CONF=background_thread:true,metadata_thp:auto,dirty_decay_ms:30000,muzzy_decay_ms:30000,narenas:2,thp:always
until [ -f R18/res_$1_0.json ]; do python3 tr18b.py $1 0 2 >> R18/$1.log 2>&1; echo "exit $? $(date -u +%T)" >> R18/$1.log; sleep 5; done
