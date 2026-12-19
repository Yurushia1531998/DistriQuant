#!/bin/bash
#SBATCH --job-name=dq_qa
#SBATCH --account=dv90
#SBATCH --partition=fit,gpu
#SBATCH --qos=fitq
#SBATCH --array=0-4
#SBATCH --gres=gpu:A100:1
#SBATCH --time=06:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
root=/fs04/scratch2/dv90/dung
export HF_HOME="$root/huggingface" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
# Reset cache paths inherited from the quantization environment.
unset TRANSFORMERS_CACHE
export HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
hub=/fs04/scratch2/dv94/dung/cache/huggingface/hub
tokenizers=(
 "$hub/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9"
 "$hub/models--Qwen--Qwen2-1.5B/snapshots/8a16abf2848eda07cc5253dec660bf1ce007ad7a"
 "$HF_HOME/hub/models--facebook--opt-1.3b/snapshots/3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"
 "$PWD/cache/llama3_tokenizer"
 "$hub/models--Qwen--Qwen2-7B/snapshots/453ed1575b739b5b03ce3758b23befdb0967f40e"
)
tags=(llama_2_7b qwen_2_1_5b opt_1_3b llama_3_8b qwen_2_7b)
# Standalone submission evaluates last night's five cosine checkpoints.
runs=(64576154_0 64576154_1 64576154_2 64584998_0 64584998_1)
slot=${SLURM_ARRAY_TASK_ID:?}
case "$slot" in
  1|4) qa_env=arbllm_new ;;
  0|2|3) qa_env=lm_eval_2_new ;;
  *) echo "Expected task 0 through 4" >&2; exit 2 ;;
esac
python="$root/all_conda_env/$qa_env/bin/python"
tokenizer="${tokenizers[slot]}"
objective=self_cosine_all
name="${tags[slot]}_c4_our-x-whiten-mask-all_full_layer_amp0_p128_mp32_signed_surprisal_${objective}_pwr4_uplim20_seed0_${runs[slot]}"
checkpoint="$root/storage_ood2/output/$name.pt"
out="reasoning_results/${SLURM_ARRAY_JOB_ID:-manual}/${tags[slot]}_${objective}"
echo "QA using $python on $checkpoint -> $out"
test -x "$python"
test -s "$checkpoint/config.json"
test -s "$tokenizer/tokenizer_config.json"
if [[ ${1:-} == --check ]]; then exit 0; fi
if [[ ${1:-} == --check-data ]]; then set -- --check; fi
exec "$python" -u evaluate_distriquant_qa.py "$checkpoint" "$tokenizer" "$out/results.json" "$@"
