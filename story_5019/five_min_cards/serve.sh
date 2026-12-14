#!/bin/bash
# serve.sh <gpu list e.g. 0 or 0,1> <port> <gguf> <parallel> <ctx total> [extra llama-server args...]
L=/home/mediaplanet/ollama_test/v0.40.4/lib/ollama
G=$1; P=$2; M=$3; NP=$4; C=$5; shift 5
export GGML_BACKEND_PATH=$L/cuda_v12/libggml-cuda.so LD_LIBRARY_PATH=$L/cuda_v12:$L CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G GGML_VK_VISIBLE_DEVICES=-1
exec $L/llama-server -m "$M" --host 127.0.0.1 --port $P -ngl 999 -np $NP -c $C -fa on --reasoning off --no-webui -t 4 "$@"
