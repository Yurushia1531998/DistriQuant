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
