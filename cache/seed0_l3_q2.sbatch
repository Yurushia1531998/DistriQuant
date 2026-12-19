#!/bin/bash
#SBATCH --job-name=dq_c4_s0
#SBATCH --array=0-1
#SBATCH --gres=gpu:A100:1
#SBATCH --time=12:00:00
#SBATCH --mem=256G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail
source "$SLURM_SUBMIT_DIR/cache/seed0-env.sh"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
task="${SLURM_ARRAY_TASK_ID:-0}"
case "$task" in
  0) model=meta-llama/Meta-Llama-3-8B; tag=llama_3_8b; python_bin="${LLAMA_PYTHON:-python3}" ;;
  1) model=Qwen/Qwen2-7B; tag=qwen_2_7b; python_bin="${QWEN_PYTHON:-python3}" ;;
  *) echo "Expected task 0 or 1" >&2; exit 2 ;;
esac

objective=signed_surprisal_self_cosine_all
run_name="${tag}_c4_our-x-whiten-mask-all_full_layer_amp0_p128_mp32_${objective}_pwr4_uplim20_seed0_${SLURM_ARRAY_JOB_ID:-manual}_${task}"
echo "Starting $run_name"

entry=run_arb.py
if [[ "$task" == 0 ]]; then entry=cache/llama3_cached.py; fi
"$python_bin" -u "$entry" "$model" c4 our-x-whiten-mask-all \
  --seed 0 --blocksize 128 --salient_metric hessian --device cuda:0 \
  --save --save_name "$run_name" --num_p 1 --order2_group \
  --using_hessian 0 --using_gptq 0 --fine_grained_scheme arb-rc \
  --layer_index_list 99 --using_cos_sign 2 --our_gptq 1 --matrix_matching 2 \
  --using_AMP 0 --amp_hessian_scale 1 --our_x_projected_projections 128 \
  --nsamples 128 --mask_search_objective "$objective" \
  --mask_search_weight_mse 0 --mask_search_output_mse 0 \
  --mask_search_objective_weight 1 --mask_search_projections 32 \
  --mask_search_max_tokens 4096 --mask_search_signed_power 4 \
  --up_lim 20 --arb_iterations 15
