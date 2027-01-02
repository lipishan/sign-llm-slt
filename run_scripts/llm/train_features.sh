#!/usr/bin/env bash
# Train on frozen DINO feature streams (tools/extract_features.py output), every frame, dynamic batching.
#   Timing run first (largest batches, no saving):
#     STAGE=1 SAVE_DIR=checkpoints/llm/timing MAX_TOKENS=16384 TIMING_RUN=10 bash run_scripts/llm/train_features.sh
#   Stage 1 (YouTube-ASL captions):  STAGE=1 MAX_TOKENS=... SAVE_DIR=checkpoints/llm/qwen3_A_s1 bash run_scripts/llm/train_features.sh
#   Continue a stopped run (same settings, same SAVE_DIR; also on another machine): add RESUME=1
#   Stage 2 (OpenASL, from stage 1): STAGE=2 MAX_TOKENS=... INIT_FROM=checkpoints/llm/qwen3_A_s1/checkpoint_best.pt \
#                                    SAVE_DIR=checkpoints/llm/qwen3_A_s2 bash run_scripts/llm/train_features.sh
# Options: FUSION=block_diagonal (Option A) | full (Option C); STREAM_ATTN=bidirectional | causal;
#          LLM=...; GRAD_CKPT=1 (gradient checkpointing); FULL_FT=1 (full fine-tuning ablation);
#          fairseq recipe: LR_SCHED=inverse_sqrt PATIENCE=<N> BEST_METRIC=loss (EPOCHS = upper limit);
#          EVAL_EVERY=<steps>: validate every N steps instead of at each epoch end (patience counts validations);
#          Validation: BEST_METRIC=loss|bleu, EVAL_BLEU_EPOCHS="3 5" (BLEU only after these epochs; the
#              validation loss runs every epoch), EVAL_MAX_NEW_TOKENS (generation limit for validation BLEU
#              during training; default: the LLM's own, 2048 for Qwen3);
#          PROJ_NORM=1 (RMSNorm on projector output at word-embedding scale);
#          INPUT_TYPE=shubert_streams SHUBERT_CKPT=shubert_weights/checkpoint_836_400000.pt ENC_LAYERS=0
#              PROJECTOR=linear PROJ_NORM=1 [SHUBERT_FACE=split|full] [SHUBERT_TRAIN=1 SHUBERT_LR=5e-5: fine-tune it] (each stream through SHuBERT's own
#              pretrained model alone, others hidden by its placeholder; frozen). Needs the Python 3.10 env
#              and SHUBERT_FAIRSEQ=<SHuBERT repo>/fairseq (added to PYTHONPATH);
#          ALIGN=1 (alignment stage: LLM frozen, no LoRA; then a LoRA run with INIT_FROM=<its checkpoint_last.pt>);
#          LABEL_SMOOTHING=0.1 (ablation: 0, 0.2)
# Diagnostics: INPUT_TYPE=shubert FEAT_ROOT=<SHuBERT output folder> ENC_LAYERS=0 PROJECTOR=linear (SHuBERT-feature baseline);
#          DATA=<subset folder from tools/make_subset_manifest.py> (overfitting check);
#          LR / LORA_LR (defaults 3e-4 / 2e-4: new parts / LoRA), WARMUP (default 1000), EVAL_BLEU_EVERY (BLEU at every Nth validation; default 1)
# ECHO reproduction settings (all off by default): PROJECTOR=echo; LORA_TARGETS="q_proj k_proj v_proj o_proj";
#          WEIGHT_DECAY=0.1 NO_DECAY_1D=1; TOTAL_STEPS=250000 (cosine length); MAX_SENTENCES=16 (clips per batch);
#          TRAIN_MANIFEST / VALID_MANIFEST: list files with other names than DATA/train.jsonl, DATA/valid.jsonl
set -x -e -u -o pipefail
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}   # the tokenizer runs before the loader workers fork: silences its warning

STAGE=${STAGE:?set STAGE=1 (YouTube-ASL) or 2 (OpenASL)}
SAVE_DIR=${SAVE_DIR:?set SAVE_DIR}
MAX_TOKENS=${MAX_TOKENS:?set MAX_TOKENS (token budget per batch; choose it with TIMING_RUN)}
FUSION=${FUSION:-block_diagonal}
STREAM_ATTN=${STREAM_ATTN:-bidirectional}
LLM=${LLM:-Qwen/Qwen3-1.7B-Base}
INIT_ARGS=${INIT_FROM:+--init-from ${INIT_FROM}}
GC_ARGS=${GRAD_CKPT:+--gradient-checkpointing}
FT_ARGS=${FULL_FT:+--full-finetune}
ALIGN_ARGS=${ALIGN:+--align-stage}
PNORM_ARGS=${PROJ_NORM:+--projector-norm}
SHUB_ARGS=${SHUBERT_CKPT:+--shubert-checkpoint ${SHUBERT_CKPT} --shubert-face ${SHUBERT_FACE:-split}}
SHUB_TRAIN_ARGS=${SHUBERT_TRAIN:+--shubert-trainable --shubert-lr ${SHUBERT_LR:-5e-5}}
if [ -n "${SHUBERT_CKPT}" ]; then
    export PYTHONPATH="${SHUBERT_FAIRSEQ:?set SHUBERT_FAIRSEQ=<SHuBERT repo>/fairseq}${PYTHONPATH:+:${PYTHONPATH}}"
fi
TIMING_ARGS=${TIMING_RUN:+--timing-run ${TIMING_RUN}}
RESUME_ARGS=${RESUME:+--resume}
if [ "${STAGE}" = 1 ]; then
    DATA=${DATA:-data/llm/ytasl_fixed_merged};   FEAT_ROOT=${FEAT_ROOT:-/mnt/pub2/features/SL/ytasl}
else
    DATA=${DATA:-data/llm/openasl_final}; FEAT_ROOT=${FEAT_ROOT:-/mnt/pub2/features/SL/openasl}
fi

mkdir -p ${SAVE_DIR}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m llm_slt.train \
    --train-manifest ${TRAIN_MANIFEST:-${DATA}/train.jsonl} \
    --valid-manifest ${VALID_MANIFEST:-${DATA}/valid.jsonl} \
    --input-type ${INPUT_TYPE:-features} --feat-root ${FEAT_ROOT} --body-source body_posture \
    --llm ${LLM} --fusion ${FUSION} --stream-attn ${STREAM_ATTN} \
    --enc-dim 1024 --enc-layers ${ENC_LAYERS:-6} --enc-heads 8 --enc-ffn 2048 --dropout 0.1 --projector ${PROJECTOR:-mlp} \
    --max-tokens ${MAX_TOKENS} --grad-accum ${GRAD_ACCUM:-1} ${MAX_SENTENCES:+--max-sentences ${MAX_SENTENCES}} \
    --epochs ${EPOCHS:-10} --warmup-steps ${WARMUP:-1000} --lr-scheduler ${LR_SCHED:-cosine} --patience ${PATIENCE:-0} --eval-every ${EVAL_EVERY:-0} \
    --lr ${LR:-3e-4} --lora-lr ${LORA_LR:-2e-4} --lora-r 16 --lora-alpha 32 ${LORA_TARGETS:+--lora-targets ${LORA_TARGETS}} \
    --weight-decay ${WEIGHT_DECAY:-0.01} ${NO_DECAY_1D:+--no-decay-1d} ${TOTAL_STEPS:+--total-steps ${TOTAL_STEPS}} \
    --label-smoothing ${LABEL_SMOOTHING:-0.1} \
    --eval-beam 1 --eval-max-samples 0 --eval-bleu-every ${EVAL_BLEU_EVERY:-1} \
    --eval-bleu-epochs ${EVAL_BLEU_EPOCHS:-} --best-metric ${BEST_METRIC:-bleu} \
    ${EVAL_MAX_NEW_TOKENS:+--eval-max-new-tokens ${EVAL_MAX_NEW_TOKENS}} \
    --save-every-steps ${SAVE_EVERY:-2000} \
    ${GC_ARGS} ${FT_ARGS} ${ALIGN_ARGS} ${PNORM_ARGS} ${SHUB_ARGS} ${SHUB_TRAIN_ARGS} ${INIT_ARGS} ${TIMING_ARGS} ${RESUME_ARGS} \
    --save-dir ${SAVE_DIR} 2>&1 | tee -a ${SAVE_DIR}.log
