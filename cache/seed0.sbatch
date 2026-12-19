#!/bin/bash
#SBATCH --job-name=dq_c4_s0
#SBATCH --array=0-2
#SBATCH --gres=gpu:A100:1
#SBATCH --time=12:00:00
#SBATCH --mem=256G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail
set -eu
root=/fs04/scratch2/dv90/dung
export OOD_QUANT_MODEL_CACHE="$root/arb-llm_improved/pretrained_model"
export OOD_QUANT_DATASETS_ROOT="$root/arb-llm_improved/datasets/datasets"
export OOD_QUANT_STORAGE_ROOT="$root/storage_ood2"
export OOD_QUANT_LOADERS_CACHE_ROOT="$PWD/cache/loaders"
export LLAMA_PYTHON="$root/all_conda_env/arbllm_5_new/bin/python3"
export OPT_PYTHON="$LLAMA_PYTHON"
export QWEN_PYTHON="$root/all_conda_env/arbllm_new/bin/python3"
export HF_HOME="$root/huggingface"
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
  export HF_TOKEN="$(<"$HF_HOME/token")"
  test -n "$HF_TOKEN"
fi
if [[ "$SLURM_ARRAY_TASK_ID" != 2 ]]; then
  export HF_HOME=/fs04/scratch2/dv94/dung/cache/huggingface
fi
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OOD_QUANT_WIKITEXT_ARROW_DIR="$OOD_QUANT_DATASETS_ROOT/wikitext/wikitext-2-raw-v1/0.0.0/eeccd6e914e980ab"
export OOD_QUANT_PTB_TEXT_ONLY_ARROW_DIR="$OOD_QUANT_DATASETS_ROOT/ptb_text_only/penn_treebank/1.1.0/8d1b97746fb9765d140e569ec5ddd35e20af4d37761f5e1bf357ea0b081f2c1f"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
task="${SLURM_ARRAY_TASK_ID:-0}"
case "$task" in
  0) model=meta-llama/Llama-2-7b-hf; tag=llama_2_7b; python_bin="${LLAMA_PYTHON:-python3}" ;;
  1) model=Qwen/Qwen2-1.5B; tag=qwen_2_1_5b; python_bin="${QWEN_PYTHON:-python3}" ;;
  2) model=facebook/opt-1.3b; tag=opt_1_3b; python_bin="${OPT_PYTHON:-${LLAMA_PYTHON:-python3}}" ;;
  *) echo "Expected task 0, 1 or 2" >&2; exit 2 ;;
esac

objective=signed_surprisal_self_cosine_all
run_name="${tag}_c4_our-x-whiten-mask-all_full_layer_amp0_p128_mp32_${objective}_pwr4_uplim20_seed0_${SLURM_ARRAY_JOB_ID:-manual}_${task}"
echo "Starting $run_name"

"$python_bin" -u run_arb.py "$model" c4 our-x-whiten-mask-all \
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
