#!/bin/bash
# Finish the English embedding benchmark on GPU 1 beside indic ASR (production stays up; a two-GPU run needs a
# production stop, which the user has not yet allowed): encode nomic, score all questions, report.
C=/home/mediaplanet/.cache/five_min_cards; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/bench_gpu1.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
cd $C
log "encode nomic"; $PYS embed_bench.py encode nomic-v1.5 >> $LOG 2>&1 || { log "encode FAILED"; exit 1; }
log "score"; $PYS embed_bench.py score 0 1 >> $LOG 2>&1 || { log "score FAILED"; exit 1; }
log "report"; $PYS embed_bench.py report >> $LOG 2>&1 || { log "report FAILED"; exit 1; }
log "ALL DONE"
