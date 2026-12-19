# DistriQuant (ICLR 2027)
Official implementation of **DistriQuant: Beyond
Reconstruction for Robust Binary LLMs**.

This repository contains DistriQuant'code, plus the ARB-RC and ARB-X baselines. 

DistriQuant improves the robustness of binary LLM
quantization under calibration distribution shifts
through covariance-balanced alignment and salient
weight allocation.

## Install

Use Python 3.11, a CUDA-enabled PyTorch install, and the dependencies in `requirements-qwen3.txt` or `requirements-llama2.txt`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-qwen3.txt
export QWEN_PYTHON="$PWD/.venv/bin/python"
```

For Llama, install `requirements-llama2.txt` in a compatible environment. The original runs used `arbllm_new` for Qwen, `arbllm_5_new` for Llama quantization, and `lm_eval_2_new` for Llama/OPT QA. Environment snapshots are in `environments/`. Llama downloads require Hugging Face access. Set `HF_TOKEN` in your environment. Model weights and datasets are downloaded separately.

## Run an experiment

Prepare C4 once:

```bash
"$QWEN_PYTHON" prepare_c4.py
```

Prepare C4 once, then run either method. Use `ours` for DistriQuant's method or `arb-rc` for the baseline:

```bash
./run_experiment.sh meta-llama/Llama-2-7b-hf ours
./run_experiment.sh Qwen/Qwen3-8B ours
./run_experiment.sh Qwen/Qwen3-8B arb-rc
```

Seed and calibration dataset are optional third and fourth arguments, for example `./run_experiment.sh Qwen/Qwen3-8B ours 1 wikitext2`. Each run saves a quantized checkpoint and evaluates perplexity on C4, WikiText-2 and PTB.

## Evaluate zero-shot QA

Install lm-evaluation-harness in the selected environment, then run:

```bash
python -m lm_eval --model hf \
  --model_args pretrained=artifacts/output/CHECKPOINT,tokenizer=MODEL,dtype=bfloat16 \
  --tasks boolq,copa,piqa,openbookqa,winogrande,arc_easy,arc_challenge,hellaswag,lambada_openai \
  --num_fewshot 0 --device cuda:0 --batch_size auto \
  --output_path reasoning_results/RESULT
```

## License

Apache-2.0. Models and datasets follow their own terms. This code builds on ARB-LLM.
