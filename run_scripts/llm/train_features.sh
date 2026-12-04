#!/usr/bin/env bash
# Train on frozen DINO feature streams (tools/extract_features.py output).
#   Stage 1 (YouTube-ASL captions):  STAGE=1 SAVE_DIR=checkpoints/llm/qwen3_A_s1 bash run_scripts/llm/train_features.sh
#   Stage 2 (OpenASL, from stage 1): STAGE=2 INIT_FROM=checkpoints/llm/qwen3_A_s1/checkpoint_best.pt \
#                                    SAVE_DIR=checkpoints/llm/qwen3_A_s2 bash run_scripts/llm/train_features.sh
# Options: FUSION=block_diagonal (Option A) | full (Option C); LLM=...; BODY=body_posture | smplx (+ SMPLX_ROOT=...)
set -x -e -u -o pipefail

STAGE=${STAGE:?set STAGE=1 (YouTube-ASL) or 2 (OpenASL)}
SAVE_DIR=${SAVE_DIR:?set SAVE_DIR}
FUSION=${FUSION:-block_diagonal}
LLM=${LLM:-Qwen/Qwen3-1.7B-Base}
BODY=${BODY:-body_posture}
SMPLX_ARGS=${SMPLX_ROOT:+--smplx-root ${SMPLX_ROOT}}
INIT_ARGS=${INIT_FROM:+--init-from ${INIT_FROM}}
if [ "${STAGE}" = 1 ]; then
    DATA=${DATA:-data/llm/ytasl};   FEAT_ROOT=${FEAT_ROOT:-/mnt/pub2/features/SL/ytasl};   EPOCHS=${EPOCHS:-3}; EVAL_EVERY=${EVAL_EVERY:-5000}
else
    DATA=${DATA:-data/llm/openasl}; FEAT_ROOT=${FEAT_ROOT:-/mnt/pub2/features/SL/openasl}; EPOCHS=${EPOCHS:-10}; EVAL_EVERY=${EVAL_EVERY:-0}
fi

mkdir -p ${SAVE_DIR}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m llm_slt.train \
    --train-manifest ${DATA}/train.jsonl \
    --valid-manifest ${DATA}/valid.jsonl \
    --input-type features --feat-root ${FEAT_ROOT} --body-source ${BODY} ${SMPLX_ARGS} \
    --llm ${LLM} --fusion ${FUSION} \
    --enc-layers 0 \
    --frame-stride 2 --max-frames 256 \
    --batch-size ${BATCH:-16} --grad-accum ${GRAD_ACCUM:-2} \
    --epochs ${EPOCHS} --warmup-steps 1000 --eval-every ${EVAL_EVERY} \
    --lr 3e-4 --lora-lr 2e-4 --lora-r 16 --lora-alpha 32 \
    --label-smoothing 0.1 \
    --gradient-checkpointing \
    --eval-beam 1 --eval-max-samples 1000 \
    ${INIT_ARGS} \
    --save-dir ${SAVE_DIR} 2>&1 | tee -a ${SAVE_DIR}.log
