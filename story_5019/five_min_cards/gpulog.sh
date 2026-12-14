#!/bin/bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 2 > "$1" 2>&1 &
echo $! > logs/gpulog.pid
