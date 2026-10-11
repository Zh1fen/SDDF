#!/usr/bin/env bash
# Adapted for SDDF from YOLO-World.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

CONFIG=$1
CHECKPOINT=$2
GPUS=$3
# GPUS=$1
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29510}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
SDDF_ROOT=$(realpath "$(dirname "$0")/..")

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$SDDF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    "$(dirname "$0")/test.py" \
    "$CONFIG" \
    "$CHECKPOINT" \
    --launcher pytorch \
    "${@:4}"
