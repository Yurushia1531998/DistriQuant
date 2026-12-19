#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model="${1:?Usage: run_experiment.sh MODEL [ours|arb-rc] [SEED] [DATASET]}"
method="${2:-ours}"
seed="${3:-0}"
dataset="${4:-c4}"
python_bin="${QWEN_PYTHON:-python3}"
[[ "$model" == *llama* || "$model" == *Llama* ]] && python_bin="${LLAMA_PYTHON:-python3}"
case "$method" in
  ours)
    quant_method=our-x-whiten-mask-all
    options=(--up_lim 20)
    ;;
  arb-rc)
    quant_method=arb-rc
    options=(--mask_search_objective none --mask_search_weight_mse 1 --mask_search_objective_weight 0 --up_lim 50)
    ;;
  *) echo "Method must be ours or arb-rc" >&2; exit 2 ;;
esac
exec "$python_bin" -u run_arb.py "$model" "$dataset" "$quant_method" \
 --seed "$seed" --save "${options[@]}" \
 --save_name "${model//\//_}_${dataset}_selfcos_seed${seed}"
