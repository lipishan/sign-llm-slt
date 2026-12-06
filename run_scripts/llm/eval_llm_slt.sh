#!/bin/bash
# Evaluate a trained model on the OpenASL test set (tokenized-text references, sacreBLEU 13a),
# with Hugging Face generate() and the LLM's own generation settings, then once per ablated stream.
#
#   CKPT=checkpoints/llm/qwen3_A_s2 bash run_scripts/llm/eval_llm_slt.sh
set -x -e -u -o pipefail

CKPT=${CKPT:?set CKPT}
DATA=${DATA:-data/llm/openasl_final}
FEAT_ROOT=${FEAT_ROOT:-/mnt/pub2/features/SL/openasl}
BEAM=${BEAM:-5}
MAX_TOKENS=${MAX_TOKENS:-16384}           # token budget per batch, divided by the beam size
ABLATION=${ABLATION:-zero}                # zero | resample

python -m llm_slt.evaluate --ckpt-dir ${CKPT} --manifest ${DATA}/test.jsonl --feat-root ${FEAT_ROOT} \
    --beam ${BEAM} --max-tokens ${MAX_TOKENS} --out ${CKPT}/eval/test_beam${BEAM}

for S in body left right upper_face mouth; do
  python -m llm_slt.evaluate --ckpt-dir ${CKPT} --manifest ${DATA}/test.jsonl --feat-root ${FEAT_ROOT} \
      --beam ${BEAM} --max-tokens ${MAX_TOKENS} --ablate-stream ${S} --ablation ${ABLATION} \
      --out ${CKPT}/eval/test_beam${BEAM}_${ABLATION}_${S}
done
