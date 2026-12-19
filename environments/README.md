# Recorded environments

| Stage | Environment |
|---|---|
| Llama and OPT quantization | arbllm_5_new |
| Qwen quantization and current Qwen QA launcher | arbllm_new |
| Llama and OPT QA | lm_eval_2_new |

Create each environment with conda env create -f environments/ENVIRONMENT.yml. For pip packages with CUDA version suffixes, set PIP_EXTRA_INDEX_URL to the matching PyTorch wheel index during creation, such as https://download.pytorch.org/whl/cu118 for +cu118 packages. 
