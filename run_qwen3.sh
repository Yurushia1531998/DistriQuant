#!/usr/bin/env bash
set -euo pipefail
case "${1:-c4}:${2:-1}" in
  c4:1) task=0 ;;
  c4:2) task=1 ;;
  wikitext2:1) task=2 ;;
  wikitext2:2) task=3 ;;
  *) echo "Usage: $0 [c4|wikitext2] [1|2]" >&2; exit 2 ;;
esac
export SLURM_ARRAY_TASK_ID=$((task + 4))
exec bash "$(dirname "$0")/run_llama2_qwen3_selfcos_c4_wikitext_seeds.sh"
