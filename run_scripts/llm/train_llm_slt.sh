#!/bin/bash
# Train one LLM-based SLT model on one GPU.
#
#   FUSION=block_diagonal LLM=Qwen/Qwen3-1.7B-Base SAVE_DIR=checkpoints/llm/qwen3_A bash run_scripts/llm/train_llm_slt.sh
#   FUSION=full           LLM=Qwen/Qwen3-1.7B-Base SAVE_DIR=checkpoints/llm/qwen3_C bash run_scripts/llm/train_llm_slt.sh
#   FUSION=block_diagonal LLM=meta-llama/Llama-3.2-1B SAVE_DIR=checkpoints/llm/llama_A bash run_scripts/llm/train_llm_slt.sh
#
# Run from the repo root. Manifests come from: python -m llm_slt.make_manifest ...
set -x -e -u -o pipefail

FUSION=${FUSION:-block_diagonal}          # block_diagonal (Option A) | full (Option C)
LLM=${LLM:-Qwen/Qwen3-1.7B-Base}
SAVE_DIR=${SAVE_DIR:?set SAVE_DIR}
# Default: OpenASL (face landmarks are inside the .npz as face_pose).
# YouTube-ASL (pretraining data): DATA=data/llm/ytasl
#   FEAT_ROOT=/mnt/pub/sign_language_datasets/features/YouTube-ASL/osx/video-clips-stacked
#   FACE_ROOT=/mnt/pub/sign_language_datasets/features/YouTube-ASL/rtmpose_lmk
DATA=${DATA:-data/llm/openasl}
FEAT_ROOT=${FEAT_ROOT:-/mnt/pub/sign_language_datasets/features/OpenASL/smplx_body_wRTMPose_face}
FACE_ROOT=${FACE_ROOT:-}
FACE_ARGS=${FACE_ROOT:+--face-root ${FACE_ROOT}}

mkdir -p ${SAVE_DIR}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m llm_slt.train \
    --train-manifest ${DATA}/train.jsonl \
    --valid-manifest ${DATA}/valid.jsonl \
    --feat-root ${FEAT_ROOT} ${FACE_ARGS} \
    --llm ${LLM} \
    --fusion ${FUSION} \
    --split-face --face-norm similarity \
    --frame-stride ${FRAME_STRIDE:-1} \
    --max-tokens ${MAX_TOKENS:?set MAX_TOKENS} --grad-accum ${GRAD_ACCUM:-1} \
    --epochs 10 --warmup-steps 1000 \
    --lr 3e-4 --lora-lr 2e-4 --lora-r 16 --lora-alpha 32 \
    --label-smoothing 0.1 \
    --gradient-checkpointing \
    --eval-beam 1 --eval-max-samples 1000 \
    --save-dir ${SAVE_DIR} 2>&1 | tee -a ${SAVE_DIR}.log
