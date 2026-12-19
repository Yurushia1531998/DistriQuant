#!/bin/bash
#SBATCH --job-name=selfcos_7b8b
#SBATCH --gres=gpu:A100:1
#SBATCH --time=12:00:00
#SBATCH --mem=256G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-7
#SBATCH --output=slurm-selfcos-7b8b-%A_%a.out
#SBATCH --error=slurm-selfcos-7b8b-%A_%a.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "${REPO_DIR}"
export OOD_QUANT_STORAGE_ROOT="${OOD_QUANT_STORAGE_ROOT:-$PWD/artifacts}"


# Array layout: 2 models x 2 calibration datasets x 2 seeds = 8 jobs.
#
#   task  model                         dataset     seed
#   0     meta-llama/Llama-2-7b-hf     c4          1
#   1     meta-llama/Llama-2-7b-hf     c4          2
#   2     meta-llama/Llama-2-7b-hf     wikitext2   1
#   3     meta-llama/Llama-2-7b-hf     wikitext2   2
#   4     Qwen/Qwen3-8B                c4          1
#   5     Qwen/Qwen3-8B                c4          2
#   6     Qwen/Qwen3-8B                wikitext2   1
#   7     Qwen/Qwen3-8B                wikitext2   2
MODELS=(
  "meta-llama/Llama-2-7b-hf"
  "Qwen/Qwen3-8B"
)
MODEL_TAGS=(
  "llama_2_7b"
  "qwen_3_8b"
)
DATASETS=(c4 wikitext2)
SEEDS=(1 2)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
RUNS_PER_MODEL=$((${#DATASETS[@]} * ${#SEEDS[@]}))

if ! [[ "${TASK_ID}" =~ ^[0-7]$ ]]; then
  echo "SLURM_ARRAY_TASK_ID must be an integer from 0 through 7; got '${TASK_ID}'" >&2
  exit 2
fi

MODEL_INDEX=$((TASK_ID / RUNS_PER_MODEL))
WITHIN_MODEL=$((TASK_ID % RUNS_PER_MODEL))
DATASET_INDEX=$((WITHIN_MODEL / ${#SEEDS[@]}))
SEED_INDEX=$((WITHIN_MODEL % ${#SEEDS[@]}))

MODEL="${MODELS[${MODEL_INDEX}]}"
MODEL_TAG="${MODEL_TAGS[${MODEL_INDEX}]}"
CALIBRATION_DATASET="${DATASETS[${DATASET_INDEX}]}"
CALIBRATION_SEED="${SEEDS[${SEED_INDEX}]}"

OBJECTIVE="signed_surprisal_self_cosine_all"
NUM_SAMPLES="${NUM_SAMPLES:-128}"
METHOD="${METHOD:-our-x-whiten-mask-all}"
case "$METHOD" in
  our-x-whiten-mask-all) UP_LIM="${UP_LIM:-20}" ;;
  arb-rc|arb-x) UP_LIM="${UP_LIM:-50}"; OBJECTIVE=none ;;
  *) echo "Unknown method: $METHOD" >&2; exit 2 ;;
esac
PROJECTED_PROJECTIONS="${PROJECTED_PROJECTIONS:-128}"
MASK_SEARCH_PROJECTIONS="${MASK_SEARCH_PROJECTIONS:-32}"
SIGNED_POWER="${SIGNED_POWER:-4}"
RUN_ID="${SLURM_ARRAY_JOB_ID:-manual}_${TASK_ID}"
RUN_NAME="${MODEL_TAG}_${CALIBRATION_DATASET}_our-x-whiten-mask-all_full_layer_amp0_p${PROJECTED_PROJECTIONS}_mp${MASK_SEARCH_PROJECTIONS}_${OBJECTIVE}_pwr${SIGNED_POWER}_uplim${UP_LIM}_seed${CALIBRATION_SEED}_${RUN_ID}"


if [[ "$METHOD" != our-x-whiten-mask-all ]]; then
  RUN_NAME="${MODEL_TAG}_${CALIBRATION_DATASET}_${METHOD}_uplim${UP_LIM}_n${NUM_SAMPLES}_seed${CALIBRATION_SEED}_${RUN_ID}"
fi
iteration_args=()
if [[ -n "${ARB_ITERATIONS:-}" ]]; then
  iteration_args=(--arb_iterations "$ARB_ITERATIONS")
  RUN_NAME="${RUN_NAME}_iter${ARB_ITERATIONS}"
fi

echo "Starting ${RUN_NAME} on $(hostname) at $(date)"
echo "Model: ${MODEL}"
echo "Checkpoint directory: ${OOD_QUANT_STORAGE_ROOT}/output"
echo "Calibration dataset: ${CALIBRATION_DATASET}"
echo "Calibration seed: ${CALIBRATION_SEED}"
echo "Mask objective: ${OBJECTIVE}"

python_bin=python3
if ((MODEL_INDEX == 0)); then
  python_bin="${LLAMA_PYTHON:-python3}"
else
  python_bin="${QWEN_PYTHON:-python3}"
fi
if [[ "$METHOD" != our-x-whiten-mask-all ]]; then
  "$python_bin" -u run_arb.py "$MODEL" "$CALIBRATION_DATASET" "$METHOD" \
    --seed "$CALIBRATION_SEED" --blocksize 128 --salient_metric hessian \
    --device cuda:0 --save --save_name "$RUN_NAME" --num_p 1 --order2_group \
    --nsamples "$NUM_SAMPLES" --up_lim "$UP_LIM" "${iteration_args[@]}"
  exit 0
fi

"$python_bin" -u run_arb.py \
  "${MODEL}" "${CALIBRATION_DATASET}" our-x-whiten-mask-all \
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
  --using_AMP 0 \
  --amp_hessian_scale 1 \
  --our_x_projected_projections "${PROJECTED_PROJECTIONS}" \
  --nsamples "${NUM_SAMPLES}" \
  --mask_search_objective "${OBJECTIVE}" \
  --mask_search_weight_mse 0 \
  --mask_search_output_mse 0 \
  --mask_search_objective_weight 1 \
  --mask_search_projections "${MASK_SEARCH_PROJECTIONS}" \
  --mask_search_max_tokens 4096 \
  --mask_search_signed_power "${SIGNED_POWER}" \
  --up_lim "${UP_LIM}" "${iteration_args[@]}"

echo "Finished ${RUN_NAME} at $(date)"
