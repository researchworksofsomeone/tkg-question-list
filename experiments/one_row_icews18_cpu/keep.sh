#!/bin/bash
# restarts an arm from its checkpoint if it is killed for memory
cd work/ctl; export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_MMAP_THRESHOLD_=16777216
until [ -f R18/res_$1_0.json ]; do python3 tr18b.py $1 0 2 >> R18/$1.log 2>&1; echo "exit $? $(date -u +%T)" >> R18/$1.log; sleep 5; done
