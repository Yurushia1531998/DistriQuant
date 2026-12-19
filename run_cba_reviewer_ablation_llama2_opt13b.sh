#!/bin/bash
#SBATCH --job-name=cba_review_ab
#SBATCH --gres=gpu:A100:1
#SBATCH --time=12:00:00
#SBATCH --mem=256G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-13
#SBATCH --output=slurm-cba-review-ablation-%A_%a.out
#SBATCH --error=slurm-cba-review-ablation-%A_%a.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "${REPO_DIR}"
export OOD_QUANT_STORAGE_ROOT="${OOD_QUANT_STORAGE_ROOT:-$PWD/artifacts}"

# Matched reviewer ablation: 2 models x 7 runs.
#
# Set 1, seed variance (three runs):
#   seed={0,1,2}, up_lim=20, nsamples=128
# Set 2, mask-search budget (two fixed-seed runs):
#   seed=0, up_lim={10,30}, nsamples=128
# Set 3, calibration budget (two fixed-seed runs):
#   seed=0, up_lim=20, nsamples={32,64}
#
# The seed-0 standard run is the shared up_lim=20, nsamples=128 reference for
# both ablations, avoiding duplicate jobs and keeping the budgets matched.
#
# C4 sequences have length 2048, so nsamples={32,64,128} correspond to
# nominal calibration-token budgets of {65,536; 131,072; 262,144} tokens.
MODELS=(
  "meta-llama/Llama-2-7b-hf"
  "facebook/opt-1.3b"
)
MODEL_TAGS=(
  "llama_2_7b"
  "opt_1_3b"
)
RUN_NAMES=(
  "seed_s0"
  "seed_s1"
  "seed_s2"
  "mask_u10"
  "mask_u30"
  "calib_n32"
  "calib_n64"
)
UP_LIMS=(20 20 20 10 30 20 20)
NSAMPLES=(128 128 128 128 128 32 64)
SEEDS=(0 1 2 0 0 0 0)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
RUNS_PER_MODEL=${#RUN_NAMES[@]}
MODEL_INDEX=$((TASK_ID / RUNS_PER_MODEL))
RUN_INDEX=$((TASK_ID % RUNS_PER_MODEL))

if ((MODEL_INDEX >= ${#MODELS[@]})); then
  echo "Unexpected array task ${TASK_ID}" >&2
  exit 2
fi

MODEL="${MODELS[${MODEL_INDEX}]}"
MODEL_TAG="${MODEL_TAGS[${MODEL_INDEX}]}"
EXPERIMENT_RUN="${RUN_NAMES[${RUN_INDEX}]}"
UP_LIM="${UP_LIMS[${RUN_INDEX}]}"
NUM_SAMPLES="${NSAMPLES[${RUN_INDEX}]}"
CALIBRATION_SEED="${SEEDS[${RUN_INDEX}]}"
CALIBRATION_TOKENS=$((NUM_SAMPLES * 2048))
RUN_ID="${SLURM_ARRAY_JOB_ID:-manual}_${TASK_ID}"
OBJECTIVE="signed_surprisal_self_cosine_all"
RUN_NAME="${MODEL_TAG}_c4_arb_rc_cba_selfcos_${EXPERIMENT_RUN}_${OBJECTIVE}_p4_u${UP_LIM}_n${NUM_SAMPLES}_t${CALIBRATION_TOKENS}_seed${CALIBRATION_SEED}_${RUN_ID}"

echo "Starting ${RUN_NAME} on $(hostname) at $(date)"
echo "Model: ${MODEL}"
echo "Experiment run: ${EXPERIMENT_RUN}"
echo "Calibration: C4, seed=${CALIBRATION_SEED}, samples=${NUM_SAMPLES}, nominal_tokens=${CALIBRATION_TOKENS}"
echo "Mask search: objective=${OBJECTIVE}, up_lim=${UP_LIM}"

# Keep every non-ablated setting identical across runs. The standard CBA
# objective self-whitens the FP and quantized projected outputs and compares
# their signed-power representations by cosine similarity.
#
# Do not pass --mask_search_enforce_max_tokens: the historical/default CBA
# behavior uses all available calibration tokens. The 4096 value remains in
# the recorded configuration for compatibility, but is not enforced for this
# objective. This is necessary for nsamples={32,64,128} to change the actual
# calibration-token budget.
python3 -u run_arb.py \
  "${MODEL}" c4 our-x-whiten-mask-all \
  --seed "${CALIBRATION_SEED}" \
  --blocksize 128 \
  --salient_metric hessian \
  --device cuda:0 \
  --save \
  --save_name "${RUN_NAME}" \
  --num_p 1 \
  --order2_group \
  --using_hessian 0 \
  --using_gptq 0 \
  --fine_grained_scheme arb-rc \
  --layer_index_list 99 \
  --using_cos_sign 2 \
  --our_gptq 1 \
  --matrix_matching 2 \
  --using_AMP 5 \
  --amp_hessian_scale 1 \
  --our_x_projected_projections 128 \
  --nsamples "${NUM_SAMPLES}" \
  --mask_search_objective "${OBJECTIVE}" \
  --mask_search_weight_mse 0 \
  --mask_search_output_mse 0 \
  --mask_search_objective_weight 1 \
  --mask_search_projections 32 \
  --mask_search_max_tokens 4096 \
  --mask_search_signed_power 4 \
  --up_lim "${UP_LIM}"

echo "Finished ${RUN_NAME} at $(date)"
