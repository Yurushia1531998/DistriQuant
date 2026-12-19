"""Calibrate decoder layers in order, save quantized weights and measure perplexity."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
STORAGE_ROOT = (
    Path(os.environ.get("OOD_QUANT_STORAGE_ROOT", PROJECT_ROOT / "artifacts"))
    .expanduser()
    .resolve()
)
OUTPUT_DIR = str(STORAGE_ROOT / "output")
import time
import torch
import torch.nn as nn
from bigptq_arb import BRAGPTQ
from binary_arb import Binarization
from modelutils import find_layers
import logging


def _configure_mask_search_for_layer(args, layer_index):
    """Use custom mask scoring only on the requested projection indices."""
    from utils.autosearch_arb import set_mask_search_cfg

    selected = args.mask_search_layer_index_list
    use_custom_search = selected is None or layer_index in selected
    if use_custom_search:
        set_mask_search_cfg(
            objective=args.mask_search_objective,
            weight_mse=args.mask_search_weight_mse,
            output_mse=args.mask_search_output_mse,
            objective_weight=args.mask_search_objective_weight,
            mean_weight=1.0,
            projections=args.mask_search_projections,
            max_tokens=args.mask_search_max_tokens,
            enforce_max_tokens=args.mask_search_enforce_max_tokens,
            whiten_rcond=args.mask_search_whiten_rcond,
            signed_power=args.mask_search_signed_power,
            seed=args.seed,
            independent_column_swap=args.mask_search_independent_column_swap,
            independent_column_swap_k=args.mask_search_independent_column_swap_k,
        )
    else:
        set_mask_search_cfg(
            objective="none",
            weight_mse=1.0,
            output_mse=0.0,
            objective_weight=0.0,
            mean_weight=1.0,
            projections=32,
            max_tokens=4096,
            whiten_rcond=1e-06,
            signed_power=2.0,
            seed=args.seed,
            independent_column_swap=False,
            independent_column_swap_k=None,
        )
    return use_custom_search


def setup_logger(log_file):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def get_model(model):
    import torch

    def skip(*args, **kwargs):
        pass

    model_cache = os.environ.get("OOD_QUANT_MODEL_CACHE", "pretrained_model/")
    is_qwen = "qwen" in model.lower()
    if not is_qwen:
        torch.nn.init.kaiming_uniform_ = skip
        torch.nn.init.uniform_ = skip
        torch.nn.init.normal_ = skip
    if "opt" in model:
        from transformers import OPTForCausalLM

        model = OPTForCausalLM.from_pretrained(
            model, torch_dtype="auto", cache_dir=model_cache
        )
        model.seqlen = model.config.max_position_embeddings
    elif "llama" in model or "Llama" in model:
        from transformers import LlamaForCausalLM

        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN is not set. Export a Hugging Face token that has been approved for meta-llama/Llama-2-7b-hf."
            )
        model = LlamaForCausalLM.from_pretrained(
            model,
            torch_dtype="auto",
            cache_dir=model_cache,
            use_safetensors=True,
            use_auth_token=hf_token,
        )
        model.seqlen = 2048
    elif "qwen" in model.lower():
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            cache_dir=model_cache,
        )
        model.seqlen = 2048
    return model


def quant_sequential(model, dataloader, dev):
    mask_bit_counts = {1: 0, 2: 0}
    mask_weight_count = 0
    for name, module in model.named_modules():
        module.global_name = args.model + name
    use_cache = model.config.use_cache
    model.config.use_cache = False
    curr_sample_weight = None
    if "opt" in args.model:
        layers = model.model.decoder.layers
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(
            dev
        )
        if (
            hasattr(model.model.decoder, "project_out")
            and model.model.decoder.project_out
        ):
            model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
        if (
            hasattr(model.model.decoder, "project_in")
            and model.model.decoder.project_in
        ):
            model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
    elif "llama" in args.model:
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
    elif "qwen" in args.model.lower():
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            core = model.model
            layers = core.layers
            core.embed_tokens = core.embed_tokens.to(dev)
            if hasattr(core, "norm"):
                core.norm = core.norm.to(dev)
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            core = model.transformer
            layers = core.h
            core.wte = core.wte.to(dev)
            if hasattr(core, "ln_f"):
                core.ln_f = core.ln_f.to(dev)
    layers[0] = layers[0].to(dev)
    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    fp_inp = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            for attr in ["attention_type", "layer_idx"]:
                if hasattr(module, attr):
                    setattr(self, attr, getattr(module, attr))

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            fp_inp[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            raise ValueError

    class Catcher_Qwen(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            for attr in ["attention_type", "layer_idx"]:
                if hasattr(module, attr):
                    setattr(self, attr, getattr(module, attr))

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            fp_inp[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs.get("position_ids", None)
            cache["position_embeddings"] = kwargs.get("position_embeddings", None)
            cache["cache_position"] = kwargs.get("cache_position", None)
            raise ValueError

    if "qwen" in args.model.lower():
        layers[0] = Catcher_Qwen(layers[0])
    else:
        layers[0] = Catcher(layers[0])
    with torch.no_grad():
        for batch in dataloader:
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    if "opt" in args.model:
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
        if (
            hasattr(model.model.decoder, "project_out")
            and model.model.decoder.project_out
        ):
            model.model.decoder.project_out = model.model.decoder.project_out.cpu()
        if (
            hasattr(model.model.decoder, "project_in")
            and model.model.decoder.project_in
        ):
            model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    elif "llama" in args.model:
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
    elif "qwen" in args.model.lower():
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            core = model.model
            layers = core.layers
            core.embed_tokens = core.embed_tokens.to(dev)
            if hasattr(core, "norm"):
                core.norm = core.norm.to(dev)
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            core = model.transformer
            layers = core.h
            core.wte = core.wte.to(dev)
            if hasattr(core, "ln_f"):
                core.ln_f = core.ln_f.to(dev)
    torch.cuda.empty_cache()
    outs = torch.zeros_like(inps)
    fp_outs = torch.zeros_like(fp_inp)
    attention_mask = cache["attention_mask"]
    if "qwen" in args.model.lower():
        position_embeddings = cache["position_embeddings"]
        position_ids = cache["position_ids"]
        cache_position = cache["cache_position"]
    layer_list = find_layers(layers[0])
    forward_mode = {layer_name: "FP" for i, layer_name in enumerate(layer_list)}
    layer_index_by_name = {
        layer_name: index for index, layer_name in enumerate(layer_list)
    }
    if args.mask_search_layer_index_list is not None:
        invalid_mask_layers = sorted(
            set(args.mask_search_layer_index_list) - set(layer_index_by_name.values())
        )
        if invalid_mask_layers:
            raise ValueError(
                f"--mask_search_layer_index_list contains invalid projection indices {invalid_mask_layers}; valid indices are 0..{len(layer_index_by_name) - 1}"
            )
    # Index 99 selects no decoder projection. Each uses the fine-grained ARB-RC scheme.
    method = (
        args.fine_grained_scheme
        if args.low_quant_method == "our-x-whiten-mask-all"
        else args.low_quant_method
    )
    all_selected_block = torch.arange(len(layers))
    all_quantized_block = range(len(layers))
    for i in all_quantized_block:
        layer = layers[i].to(dev)
        subset = find_layers(layer)
        gptq = {}
        for index, name in enumerate(subset):
            if not -1 <= i < 1000:
                continue
            all_selected_layer = list(map(int, args.layer_index_list.split(",")))
            if (
                args.low_quant_method == "our-x-whiten-mask-all"
                and index in all_selected_layer
                and i in all_selected_block
            ):
                raise ValueError(
                    "Projection 99 is reserved for the reference configuration"
                )
            braq_quantizer = Binarization(
                subset[name].weight,
                method=method,
                groupsize=groupsize,
                iterations=args.arb_iterations,
            )
            gptq[name] = BRAGPTQ(
                subset[name],
                braq_quantizer,
                salient_metric=args.salient_metric,
                disable_gptq=False,
                method=method,
                order2_group=args.order2_group,
                block_size=args.blocksize,
                using_hessian=args.using_hessian,
                model=args.model,
                using_weighted_XX=0,
                using_cos_sign=args.using_cos_sign,
                using_AMP=args.using_AMP,
                amp_beta=0.0,
                amp_hessian_scale=args.amp_hessian_scale,
                our_x_projected_projections=args.our_x_projected_projections,
                our_x_projected_seed=args.seed,
                our_x_whiten_amp_all=args.low_quant_method == "our-x-whiten-mask-all",
            )

        def add_batch(name):
            def tmp(_, inp, out):
                if forward_mode[name] == "QUANT":
                    gptq[name].add_batch(
                        inp[0].detach().data,
                        out.detach().data,
                        sample_weight=curr_sample_weight,
                    )
                elif forward_mode[name] == "FP":
                    gptq[name].add_batch_fp(
                        inp[0].detach().data,
                        out.detach().data,
                        sample_weight=curr_sample_weight,
                    )

            return tmp

        handles = []
        for layer_index, name in enumerate(gptq):
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        assert (
            inps.shape == fp_inp.shape
        ), f"Shape mismatch: {inps.shape} vs {fp_inp.shape}"
        for j in range(args.nsamples):
            for key in forward_mode.keys():
                forward_mode[key] = "FP"
            with torch.no_grad():
                if (
                    model.config.model_type == "qwen2"
                    or model.config.model_type == "qwen3"
                ):
                    out = layer(
                        fp_inp[j].unsqueeze(0),
                        attention_mask=attention_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        use_cache=False,
                        cache_position=cache_position,
                        output_attentions=False,
                    )
                else:
                    out = layer(
                        fp_inp[j].unsqueeze(0),
                        attention_mask=attention_mask,
                        output_attentions=False,
                    )
                curr_output = out[0]
            fp_outs[j] = curr_output.detach()
        for key in forward_mode.keys():
            forward_mode[key] = "None"
        for h in handles:
            h.remove()
        for key in forward_mode.keys():
            forward_mode[key] = "QUANT"
        for layer_index, name in enumerate(gptq):
            mask_search_layer_index = layer_index_by_name[name]
            _configure_mask_search_for_layer(args, mask_search_layer_index)
            handles = subset[name].register_forward_hook(add_batch(name))
            for j in range(args.nsamples):
                with torch.no_grad():
                    if (
                        model.config.model_type == "qwen2"
                        or model.config.model_type == "qwen3"
                    ):
                        curr_output = layer(
                            inps[j].unsqueeze(0),
                            attention_mask=attention_mask,
                            position_embeddings=position_embeddings,
                            position_ids=position_ids,
                            use_cache=False,
                            cache_position=cache_position,
                        )
                    else:
                        curr_output = layer(
                            inps[j].unsqueeze(0), attention_mask=attention_mask
                        )[0]
            handles.remove()
            logging.info(f"{i} {name}")
            logging.info("Quantizing ...")
            with torch.no_grad():
                selected_hessian = None
                info = gptq[name].fasterquant(
                    percdamp=args.percdamp,
                    blocksize=args.blocksize,
                    num_p=args.num_p,
                    using_hessian=args.using_hessian,
                    using_gptq=args.using_gptq,
                    up_lim=args.up_lim,
                    BOA_matrix=selected_hessian,
                )
                if isinstance(info, dict) and "mask_bit_counts" in info:
                    for bits, count in info["mask_bit_counts"].items():
                        mask_bit_counts[int(bits)] += int(count)
                    mask_weight_count += int(info["mask_weight_count"])
                gptq[name].free()
        with torch.no_grad():
            for j in range(args.nsamples):
                if (
                    model.config.model_type == "qwen2"
                    or model.config.model_type == "qwen3"
                ):
                    outs[j] = layer(
                        inps[j].unsqueeze(0),
                        attention_mask=attention_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        use_cache=False,
                        cache_position=cache_position,
                    )[0]
                else:
                    outs[j] = layer(
                        inps[j].unsqueeze(0), attention_mask=attention_mask
                    )[0]
        layers[i] = layer.cpu()
        del layer
        gptq.clear()
        torch.cuda.empty_cache()
        inps, outs = (outs, inps)
        fp_inp, fp_outs = (fp_outs, fp_inp)
        normalized_output_fp = rmsnorm_like(fp_inp)
        normalized_output_q = rmsnorm_like(inps)
        print("Finished block", i)
    model.config.use_cache = use_cache
    return {"mask_bit_counts": mask_bit_counts, "mask_weight_count": mask_weight_count}


def rmsnorm_like(x, eps=1e-08):
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
    return x / (rms + eps)


if __name__ == "__main__":
    from datautils import get_loaders
    from cli import build_parser

    parser = build_parser()
    args = parser.parse_args()
    if args.low_quant_method == "arb-x" and not 2 <= args.up_lim <= args.blocksize:
        parser.error("ARB-X requires 2 <= up_lim <= blocksize")
    if args.arb_iterations < 1:
        parser.error("--arb_iterations must be positive")
    if args.low_quant_method in ("arb-x", "arb-rc") and (
        args.using_AMP
        or args.mask_search_objective != "none"
        or args.mask_search_output_mse
        or args.mask_search_independent_column_swap
    ):
        parser.error("Use our-x-whiten-mask-all for custom mask scoring or AMP")
    if args.mask_search_projections < 1:
        parser.error("--mask_search_projections must be positive")
    if args.mask_search_max_tokens < 1:
        parser.error("--mask_search_max_tokens must be positive")
    if not 0 < args.mask_search_whiten_rcond < 1:
        parser.error("--mask_search_whiten_rcond must be between 0 and 1")
    if (
        args.mask_search_independent_column_swap_k is not None
        and args.mask_search_independent_column_swap_k < 1
    ):
        parser.error("--mask_search_independent_column_swap_k must be positive")
    if (
        min(
            args.mask_search_weight_mse,
            args.mask_search_output_mse,
            args.mask_search_objective_weight,
            1.0,
        )
        < 0
    ):
        parser.error("mask-search loss weights must be non-negative")
    if (
        args.mask_search_layer_index_list is not None
        and min(args.mask_search_layer_index_list, default=0) < 0
    ):
        parser.error("--mask_search_layer_index_list cannot contain negatives")
    from utils.autosearch_arb import set_mask_search_cfg

    set_mask_search_cfg(
        objective=args.mask_search_objective,
        weight_mse=args.mask_search_weight_mse,
        output_mse=args.mask_search_output_mse,
        objective_weight=args.mask_search_objective_weight,
        mean_weight=1.0,
        projections=args.mask_search_projections,
        max_tokens=args.mask_search_max_tokens,
        enforce_max_tokens=args.mask_search_enforce_max_tokens,
        whiten_rcond=args.mask_search_whiten_rcond,
        signed_power=args.mask_search_signed_power,
        seed=args.seed,
        independent_column_swap=args.mask_search_independent_column_swap,
        independent_column_swap_k=args.mask_search_independent_column_swap_k,
    )
    groupsize = args.blocksize
    device = args.device
    quantization_bit_stats = None
    save_title = args.save_name or f"{args.model}_{args.dataset}_{args.seed}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_file = os.path.join(OUTPUT_DIR, save_title.replace("/", "_") + ".pt")
    log_root = os.environ.get("OOD_QUANT_LOG_ROOT", "./log")
    log_file = os.path.join(log_root, save_title.replace("/", "_") + "_" + ".log")
    log_path = os.path.dirname(log_file)
    os.makedirs(log_path, exist_ok=True)
    logger = setup_logger(log_file)
    model = get_model(args.model)
    model.eval()
    tick = time.time()
    dataloader, testloader = get_loaders(
        args.dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        model=args.model,
        seqlen=model.seqlen,
    )
    quantization_bit_stats = quant_sequential(model, dataloader, device)
    print("quantization time:", time.time() - tick, "s")
    if args.save:
        save_path = os.path.dirname(save_file)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model.save_pretrained(save_file)
    for dataset in ["c4", "wikitext2", "ptb"]:
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, seqlen=model.seqlen, model=args.model
        )
        print(dataset)
        if "opt" in args.model:
            from eval_ppl_utils import opt_eval

            opt_eval(model, testloader, device, dataset, False)
        elif "llama" in args.model:
            from eval_ppl_utils import llama_eval

            llama_eval(model, testloader, device, dataset, False)
        elif "qwen" in args.model.lower():
            from eval_ppl_utils import qwen_eval

            qwen_eval(model, testloader, device, dataset, False)
    if quantization_bit_stats is not None:
        counts = quantization_bit_stats["mask_bit_counts"]
        total = quantization_bit_stats["mask_weight_count"]
        if total > 0:
            average_bits = (counts[1] + 2 * counts[2]) / total
            print(
                f"Average quantized weight bit width: {average_bits:.6f} bits (1-bit mask: {counts[1] / total:.2%}, 2-bit mask: {counts[2] / total:.2%}, weights: {total})"
            )
