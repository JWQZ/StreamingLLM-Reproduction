#!/usr/bin/env bash
set -euo pipefail

# Edit these paths before running the experiment.
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/streaming-llm}
ENV_ROOT=${ENV_ROOT:-/path/to/envs/streaming}
MODEL_ROOT=${MODEL_ROOT:-/path/to/streaming-models}
DATA_PATH=${DATA_PATH:-$PROJECT_ROOT/data/pg19_test.jsonl}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/paper_reproduction}
PYTHON=${PYTHON:-$ENV_ROOT/bin/python}

STAGES=${PAPER_STAGES:-smoke efficiency figures ablations oracle}
BLOCK_SIZE=${PAPER_BLOCK_SIZE:-128}
PPL_BIN=${PAPER_PPL_BIN:-256}
RECOMPUTE_BATCH=${PAPER_RECOMPUTE_BATCH:-8}
WARMUP=${PAPER_WARMUP:-5}
REPETITIONS=${PAPER_REPETITIONS:-32}

umask 000
mkdir -p "$OUTPUT_ROOT"
exec > >(tee "$OUTPUT_ROOT/worker.log") 2>&1
trap 'chmod -R 777 "$OUTPUT_ROOT"' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

printf 'Worker: %s\n' "$(hostname)"
"$PYTHON" -B -c 'import torch, transformers; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'

for stage in $STAGES; do
    "$PYTHON" -B "$PROJECT_ROOT/paper_reproduction/evaluate.py" \
        --stage "$stage" --data "$DATA_PATH" --models "$MODEL_ROOT" --output "$OUTPUT_ROOT" \
        --block-size "$BLOCK_SIZE" --ppl-bin "$PPL_BIN" --recompute-batch "$RECOMPUTE_BATCH" \
        --warmup "$WARMUP" --repetitions "$REPETITIONS"
done

chmod -R 777 "$OUTPUT_ROOT"
