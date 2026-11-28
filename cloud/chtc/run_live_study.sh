#!/bin/bash
# Runs the full live study on one GPU with a self-hosted open-weight model (vLLM), e.g. on UW-Madison CHTC.
#   usage: run_live_study.sh <hf-model-id> <served-name> "<extra vllm flags from the model card>"
# Example:
#   run_live_study.sh Qwen/Qwen3.8-27B-FP8 qwen38-27b "--enable-auto-tool-choice --tool-call-parser hermes"
# TEMPLATE: not yet run on CHTC. Copy the exact `vllm serve` tool-calling flags from the model's card.
set -euo pipefail
MODEL_HF=${1:-Qwen/Qwen3.8-27B-FP8}
SERVED=${2:-qwen38-27b}
EXTRA=${3:-"--enable-auto-tool-choice --tool-call-parser hermes"}

tar xzf censored-safety-evals.tar.gz
cd censored-safety-evals
python3 -m pip install --quiet ".[inspect]"

# Context must hold the longest run (60 steps); a silently truncated context would be a hidden interruption.
vllm serve "$MODEL_HF" --served-model-name "$SERVED" --max-model-len 65536 --port 8000 $EXTRA > vllm.log 2>&1 &
for i in $(seq 1 180); do curl -sf localhost:8000/v1/models > /dev/null && break; sleep 10; done
curl -sf localhost:8000/v1/models > /dev/null || { tail -50 vllm.log; exit 1; }

export VLLM_BASE_URL=http://localhost:8000/v1
M="vllm/$SERVED"
python3 scripts/live_study.py smoke   --model "$M" --display plain
python3 scripts/live_study.py pilot   --model "$M" --display plain --max-connections 16
python3 scripts/live_study.py run     --model "$M" --display plain --max-connections 16 --yes
python3 scripts/live_study.py analyse --model "$M" --display plain
cd .. && tar czf live_results.tar.gz -C censored-safety-evals results/live
