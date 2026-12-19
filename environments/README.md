# Recorded environments

These YAML files were exported from the installed environments on December 19, 2026. Machine-specific names and prefixes were replaced with portable environment names.

| Stage | Environment |
|---|---|
| Llama and OPT quantization | arbllm_5_new |
| Qwen quantization and current Qwen QA launcher | arbllm_new |
| Llama and OPT QA | lm_eval_2_new |

The actual name is arbllm_5_new, rather than arbllm_new_5. The earlier Qwen QA runs also completed using lm_eval_2_new.

Create each environment with conda env create -f environments/ENVIRONMENT.yml. For pip packages with CUDA version suffixes, set PIP_EXTRA_INDEX_URL to the matching PyTorch wheel index during creation, such as https://download.pytorch.org/whl/cu118 for +cu118 packages. These are installed-environment snapshots. Fresh installation has not been tested.

The scripts retain their original cluster paths and expect external model, tokenizer and dataset caches. Adapt those paths for another machine. No model weights, tokenizer downloads, datasets or experiment results are included.
