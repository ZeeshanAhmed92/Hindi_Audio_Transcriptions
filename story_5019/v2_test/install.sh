#!/bin/bash
# vLLM + Qwen2.5-7B-Instruct-AWQ for the v2 search test (user 2026-11-24: "Qwen2.5-7B-AWQ + vLLM"). Own venv: the live
# engine's env (intelli_search) is not touched.
L=/home/mediaplanet/.cache/v2_test/logs
( /home/mediaplanet/.pyenv/versions/intelli_search/bin/python -c "
import os; os.environ['HF_HUB_OFFLINE']='0'
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen2.5-7B-Instruct-AWQ'); print('MODEL OK', p)" > $L/qwen_download.log 2>&1 ) &
/home/mediaplanet/.pyenv/versions/3.12.3/bin/python -m venv /home/mediaplanet/venvs/vllm > $L/vllm_install.log 2>&1
/home/mediaplanet/venvs/vllm/bin/pip install --no-cache-dir -q "vllm==0.8.5" >> $L/vllm_install.log 2>&1 && \
  /home/mediaplanet/venvs/vllm/bin/python -c "import vllm, torch; print('VLLM OK', vllm.__version__, torch.__version__)" >> $L/vllm_install.log 2>&1
wait; echo "ALL DONE" >> $L/vllm_install.log
