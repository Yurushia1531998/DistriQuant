# DistriQuant

Research code for **DistriQuant** (ICLR 2027). This release covers post-training binary quantization of Llama-2-7B and Qwen3-8B with C4 or WikiText2 calibration.

## Method

DistriQuant searches for weight groups that preserve the distribution of layer outputs. Within each 128-column block, a Hessian score ranks candidate columns. The search evaluates prefixes of that ranking and refines the groups with percentile thresholds.

For each candidate, the search projects reference and quantized outputs onto the same 32 directions. It centers and whitens each output separately using its own regularized covariance. For a whitened entry $z$, the transform is $g(z)=\operatorname{sign}(z)\min(|z|,5)^4$. The search minimizes one minus the mean cosine similarity between transformed columns across tokens.

The reference command uses `our-x-whiten-mask-all` with `signed_surprisal_self_cosine_all`. Projection index 99 is outside every standard decoder block, so all linear projections use the inherited ARB-RC solver with the DistriQuant mask. ARB-RC fits row and column scales and binary signs. GPTQ propagates block errors to the remaining columns. The reported average bit width counts the one- and two-component masks. Saved checkpoints contain reconstructed weights in Hugging Face format.

## Installation

Use Linux, Bash, Python 3.10 or 3.11 and a CUDA GPU. The original jobs requested one A100 and 256 GB of host memory. Install the two recorded environments separately because their Transformers and PyTorch versions differ.

```bash
python3 -m venv .venv-llama
.venv-llama/bin/python -m pip install -r requirements-llama2.txt
python3 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r requirements-qwen3.txt
export LLAMA_PYTHON="$PWD/.venv-llama/bin/python"
export QWEN_PYTHON="$PWD/.venv-qwen/bin/python"
```

Obtain access to `meta-llama/Llama-2-7b-hf` and set `HF_TOKEN` through your shell or secret manager. Qwen uses `Qwen/Qwen3-8B`. The launchers use the active `python3` when the corresponding interpreter variable is unset.

## Reproduction

Run from the repository root. Prepare C4 once, including for WikiText2 runs, since evaluation always measures C4, WikiText2 and Penn Treebank in that order. The preparation script saves the first English training and validation shards. WikiText2 and PTB load through Hugging Face Datasets.

```bash
"$QWEN_PYTHON" prepare_c4.py
./run_llama2.sh c4 1
./run_qwen3.sh wikitext2 2
```

Each launcher accepts a calibration dataset and seed. To reproduce all eight runs sequentially, use the following loop.

```bash
for model in llama2 qwen3; do
  for dataset in c4 wikitext2; do
    for seed in 1 2; do
      "./run_${model}.sh" "$dataset" "$seed"
    done
  done
done
```

Alternatively, submit the array from the repository root with both interpreter variables exported. Adjust scheduler resource requests for your cluster.

```bash
sbatch run_llama2_qwen3_selfcos_c4_wikitext_seeds.sh
```

| Array tasks | Model | Calibration | Seeds in order |
|---|---|---|---|
| 0–1 | Llama-2-7B | C4 | 1, 2 |
| 2–3 | Llama-2-7B | WikiText2 | 1, 2 |
| 4–5 | Qwen3-8B | C4 | 1, 2 |
| 6–7 | Qwen3-8B | WikiText2 | 1, 2 |

Each run samples 128 sequences of 2,048 tokens. The mask search uses all calibration tokens. The recorded cap of 4,096 applies only with `--mask_search_enforce_max_tokens`, which is off. The candidate budget is 20. The separate 128-direction projection is used in layer diagnostics. The main runs disable AMP filtering.

The default storage root is `artifacts/`. Set `OOD_QUANT_STORAGE_ROOT` before preparation to relocate it. Checkpoints are directories ending in `.pt` under `output/` within that root. Dataset storage, loader caches and logs can be set independently with `OOD_QUANT_DATASETS_ROOT`, `OOD_QUANT_LOADERS_CACHE_ROOT` and `OOD_QUANT_LOG_ROOT`. Model downloads go to `pretrained_model/`. Use a fresh loader cache when changing data or tokenizer revisions.

## ARB baselines and iterations

The same launchers accept `METHOD=arb-rc`, `METHOD=arb-x` or `METHOD=our-x-whiten-mask-all` (DistriQuant, the default).

```bash
METHOD=arb-rc ./run_llama2.sh c4 1
METHOD=arb-x ./run_llama2.sh c4 1
./run_llama2.sh c4 1
```

All three use Hessian ranking and structured groups. ARB-RC scores splits with reconstruction MSE. ARB-X uses MSE for the salient prefix and the activation Gram matrix for the remaining split and scale refinement. Both baselines retain the original candidate budget of 50. Set `UP_LIM=20` for a matched budget with DistriQuant.

Research runs default to **15 iterations per alternating stage**. ARB-X has two stages. To shorten both for a test, use `METHOD=arb-x ARB_ITERATIONS=1 ./run_qwen3.sh c4 1`. The direct Python option is `--arb_iterations 1`. An explicit override adds an iteration suffix to the launcher output name. One iteration changes the fitted weights and may change the masks. This still runs the full model and datasets.

## Code and tests

- `run_arb.py` and `cli.py` handle model loading, calibration hooks, sequential quantization and saving.
- `utils/structure_arb.py` and `utils/autosearch_arb.py` implement salience ranking and distribution-based mask search.
- `binary_arb.py` and `bigptq_arb.py` implement residual binarization and error propagation.
- `datautils.py` and `eval_ppl_utils.py` implement sampling and perplexity evaluation.

Run `python3 -m unittest discover -s tests -p test_launchers.py` to check launch commands without a GPU. With the model dependencies and pytest installed, run `python3 -m pytest tests/test_mask_search_objectives.py` for CPU objective tests.

### Offline smoke test

Run one task per environment to exercise the calibration hooks, mask search, quantization and perplexity evaluation on CPU.

```bash
"$LLAMA_PYTHON" -B tests/smoke_quantization.py 0
"$QWEN_PYTHON" -B tests/smoke_quantization.py 4
```

The smoke script defaults to one iteration. Append `--method arb-rc` or `--method arb-x` for a baseline, and `--arb_iterations 15` for the research iteration count. Task IDs follow the array table. The test uses a random single-layer model, two synthetic sequences and float32 arithmetic. It redirects CUDA transfers within the test process and skips downloads and checkpoint writes. A pass checks execution and finite outputs. Comparing paper results requires the full models and datasets.

### Ablations

The separate `run_cba_reviewer_ablation_llama2_opt13b.sh` array uses the Llama environment's active Python. It varies seed, candidate budget and sample count on Llama-2-7B and OPT-1.3B with the original AMP setting of 5, which the whitened update maps to first-order filtering. The optional first-block analysis in `rebuttal_distriquant_experiments.py` uses the additional packages in `requirements-analysis.txt`. See its `--help` for checkpoint and task arguments.

## Acknowledgements

DistriQuant adds distribution-based mask scoring and selection to [ARB-LLM](https://github.com/ZHITENGLI/ARB-LLM) by Zhiteng Li et al. (ICLR 2025). The inherited implementation includes residual binarization, structural grouping and GPTQ-based compensation. ARB-LLM credits [BiLLM](https://github.com/Aaronhuang-778/BiLLM). The optional task analysis uses [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). See the original [Apache 2.0 license](LICENSE). Model weights and datasets remain subject to their respective terms.
