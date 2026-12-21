#!/usr/bin/env bash
set -euo pipefail

BASE_ROOT=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-search/chenjinwen04
PROJECT_ROOT="$BASE_ROOT/Gen_AI_project_2026/streaming-llm"
DATA_PATH="$PROJECT_ROOT/data/pg19_test.jsonl"
MODEL_ROOT="$BASE_ROOT/model_zoo/streaming-llm-main"
OUTPUT_ROOT="$PROJECT_ROOT/outputs/paper_reproduction"
PYTHON="$BASE_ROOT/envs/streaming/bin/python"
STAGES=${PAPER_STAGES:-smoke efficiency figures ablations oracle}
BLOCK_SIZE=${PAPER_BLOCK_SIZE:-128}
PPL_BIN=${PAPER_PPL_BIN:-256}
RECOMPUTE_BATCH=${PAPER_RECOMPUTE_BATCH:-8}
WARMUP=${PAPER_WARMUP:-5}
REPETITIONS=${PAPER_REPETITIONS:-32}

umask 000
mkdir -p "$OUTPUT_ROOT"
exec > >(tee "$OUTPUT_ROOT/$(hostname).log") 2>&1
trap 'chmod -R 777 "$OUTPUT_ROOT"' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
printf 'Worker %s\n' "$(hostname)"
"$PYTHON" -B -c 'import torch, transformers; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
for stage in $STAGES; do
    "$PYTHON" -B evaluate.py \
        --stage "$stage" --data "$DATA_PATH" --models "$MODEL_ROOT" --output "$OUTPUT_ROOT" \
        --block-size "$BLOCK_SIZE" --ppl-bin "$PPL_BIN" --recompute-batch "$RECOMPUTE_BATCH" \
        --warmup "$WARMUP" --repetitions "$REPETITIONS"
done
chmod -R 777 "$OUTPUT_ROOT"
