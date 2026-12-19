#!/usr/bin/env python3
"""Matched-budget first-block rebuttal experiments for DistriQuant.

The script deliberately imports the repository implementations of CBA scoring
and ``binary_arb.high_order_residual``.  It loads the FP model only long enough
to cache reference activations/first-block weights, then loads the fully
quantized checkpoint once and changes only block zero.

Directional metrics implement Eqs. (2)--(4), (6), and the left side of Eq. (7)
from the DistriQuant paper.  In particular, both FP
and quantized directional variances are divided by their covariance trace.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import torch

from binary_arb import high_order_residual
from random_column_survival_experiment import (
    collect_activations,
    covariance_trace,
    directional_variance,
    pca_basis,
)
from utils.autosearch_arb import (
    error_computing_mask_search,
    prepare_mask_search_error_context,
    set_mask_search_cfg,
)


EPS = 1e-12
DEFAULT_TASKS = "mmlu"


def decoder_blocks(model):
    """Return the decoder block list for the architectures used in this repo."""
    root = getattr(model, "model", model)
    if hasattr(root, "layers"):
        return root.layers
    if hasattr(root, "decoder") and hasattr(root.decoder, "layers"):
        return root.decoder.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise TypeError("cannot locate Transformer blocks in this model")


def linear_modules(block):
    return {
        name: module
        for name, module in block.named_modules()
        if name and isinstance(module, torch.nn.Linear)
    }


def load_model(path, device, *, cache_dir=None):
    from transformers import AutoModelForCausalLM

    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)
    if cache_dir:
        kwargs["cache_dir"] = str(cache_dir)
        kwargs["local_files_only"] = True
    model = AutoModelForCausalLM.from_pretrained(str(path), **kwargs)
    model.eval()
    model.config.use_cache = False
    return model.to(device)


def load_tokenizer(model_name, checkpoint, cache_dir=None):
    from transformers import AutoTokenizer

    kwargs = dict(trust_remote_code=True, use_fast=False)
    if cache_dir:
        kwargs["cache_dir"] = str(cache_dir)
        kwargs["local_files_only"] = True
    try:
        return AutoTokenizer.from_pretrained(str(checkpoint), **kwargs)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, **kwargs)


def mmlu_activation_loader(args, tokenizer):
    """Exact 5-shot lm-eval contexts sampled from the evaluated MMLU pool."""
    from lm_eval.evaluator_utils import get_task_list
    from lm_eval.tasks import TaskManager, get_task_dict

    task_dict = get_task_dict(["mmlu"], TaskManager())
    contexts = []
    per_subject_limit = int(args.limit)
    for task_output in get_task_list(task_dict):
        task = task_output.task
        task.set_config(key="num_fewshot", value=5)
        task.set_fewshot_seed(seed=args.eval_seed)
        task.build_all_requests(
            limit=per_subject_limit,
            rank=0,
            world_size=1,
            cache_requests=True,
            rewrite_requests_cache=False,
            system_instruction=None,
            apply_chat_template=False,
            fewshot_as_multiturn=False,
            chat_template=None,
            tokenizer_name="",
        )
        seen = set()
        for instance in task.instances:
            key = (instance.task_name, instance.doc_id)
            if key not in seen:
                seen.add(key)
                contexts.append(instance.args[0])
    if not contexts:
        raise RuntimeError("lm-eval produced no MMLU contexts")
    generator = torch.Generator().manual_seed(args.data_seed + 2)
    selected = torch.randperm(len(contexts), generator=generator)[
        : args.analysis_samples
    ].tolist()
    loader = []
    for index in selected:
        ids = tokenizer(
            contexts[index],
            return_tensors="pt",
            truncation=True,
            max_length=args.seqlen,
            add_special_tokens=True,
        ).input_ids
        loader.append((ids, ids.clone()))
    return loader


def get_loaders(args, tokenizer):
    """Use the existing project data loader; use disjoint deterministic seeds."""
    if args.datautils_path:
        spec = importlib.util.spec_from_file_location(
            "rebuttal_datautils", args.datautils_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import datautils from {args.datautils_path}")
        datautils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(datautils)
    else:
        import datautils

    def samples(dataset, count, seed):
        loader, _ = datautils.get_loaders(
            dataset,
            nsamples=count,
            seed=seed,
            seqlen=args.seqlen,
            model=args.model,
            tokenizer=tokenizer,
        )
        return loader[:count]

    loaders = {
        "calibration": samples(
            args.calibration_dataset, args.calibration_samples, args.data_seed
        ),
        "id": samples(args.id_dataset, args.analysis_samples, args.data_seed + 1),
    }
    loaders["ood"] = (
        mmlu_activation_loader(args, tokenizer)
        if args.ood_dataset == "mmlu"
        else samples(args.ood_dataset, args.analysis_samples, args.data_seed + 2)
    )
    return loaders


def resolve_order2_columns(args):
    """Prefer explicit mask-budget metadata stored beside the checkpoint."""
    sources = [
        args.checkpoint / "experiment_config.json",
        args.checkpoint / "config.json",
    ]
    for path in sources:
        if not path.is_file():
            continue
        try:
            metadata = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for key in ("order2_columns", "selected_columns_per_group"):
            if key in metadata:
                value = int(metadata[key])
                if 0 < value < args.group_size:
                    return value, f"{path.name}:{key}"
        for key in ("order2_ratio", "mask_ratio", "salient_ratio"):
            if key in metadata:
                value = round(float(metadata[key]) * args.group_size)
                if 0 < value < args.group_size:
                    return value, f"{path.name}:{key}"
    return args.order2_columns, "fallback --order2_columns"


@torch.inference_mode()
def collect_linear_inputs(model, loader, device, max_tokens):
    modules = linear_modules(decoder_blocks(model)[0])
    values = {name: [] for name in modules}
    counts = {name: 0 for name in modules}
    handles = []
    for name, module in modules.items():

        def hook(_module, inputs, _output, key=name):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            remaining = max_tokens - counts[key]
            if remaining > 0:
                part = x[:remaining].to("cpu", torch.float16)
                values[key].append(part)
                counts[key] += len(part)

        handles.append(module.register_forward_hook(hook))
    try:
        for batch in loader:
            ids = batch[0] if isinstance(batch, (tuple, list)) else batch
            model(input_ids=ids.to(device), use_cache=False)
            if min(counts.values()) >= max_tokens:
                break
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(chunks) for name, chunks in values.items()}


def candidate_masks(modules, num_candidates, group_size, order2_columns, seed):
    """One fixed-cardinality order-2 column mask per module and candidate."""
    result = {}
    for module_index, (name, module) in enumerate(modules.items()):
        width = module.weight.shape[1]
        masks = torch.zeros(num_candidates, width, dtype=torch.bool)
        for candidate in range(num_candidates):
            generator = torch.Generator().manual_seed(
                seed + 1000003 * module_index + candidate
            )
            for start in range(0, width, group_size):
                stop = min(start + group_size, width)
                k = min(order2_columns, stop - start)
                chosen = torch.randperm(stop - start, generator=generator)[:k]
                masks[candidate, start + chosen] = True
        if len({row.numpy().tobytes() for row in masks}) != num_candidates:
            raise RuntimeError(f"candidate masks are not distinct for {name}")
        result[name] = masks
    return result


@torch.inference_mode()
def quantize_weight(fp_weight, column_mask):
    """Use the requested existing binary residual quantizer on two masks."""
    weight = fp_weight.float()
    order2 = column_mask.to(weight.device).unsqueeze(0).expand_as(weight)
    order1 = ~order2
    return (
        high_order_residual(weight, order2, order=2)
        + high_order_residual(weight, order1, order=1)
    ).to(fp_weight.dtype)


@torch.inference_mode()
def install_candidate(modules, fp_weights, masks, candidate, device):
    candidate_weights = {}
    for name, module in modules.items():
        value = quantize_weight(
            fp_weights[name].to(device), masks[name][candidate].to(device)
        )
        module.weight.copy_(value)
        candidate_weights[name] = value.detach().cpu()
    return candidate_weights


@torch.inference_mode()
def cba_score(fp_weights, candidate_weights, fp_inputs, quant_inputs, args, device):
    """Parameter-count-weighted score from the existing CBA implementation."""
    total, count = 0.0, 0
    set_mask_search_cfg(
        objective=args.cba_objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=args.cba_projections,
        max_tokens=args.max_tokens,
        whiten_rcond=args.whiten_rcond,
        seed=args.candidate_seed,
    )
    for name, fp_cpu in fp_weights.items():
        fp = fp_cpu.to(device=device, dtype=torch.float32)
        context = prepare_mask_search_error_context(
            fp, quant_inputs[name].to(device), fp_inputs[name].to(device)
        )
        loss = error_computing_mask_search(
            fp, candidate_weights[name].to(device=device, dtype=torch.float32), context
        )
        total += float(loss) * fp.numel()
        count += fp.numel()
        del fp, context
    return total / count


def make_references(fp_calibration, fp_domains, locations, device, groups):
    """FP common directions and Eq. (3) enrichment groups for each domain."""
    refs = {}
    for location in locations:
        eigenvalues, basis = pca_basis(fp_calibration[location], device)
        cal_trace = covariance_trace(fp_calibration[location], device)
        p_cal = eigenvalues / cal_trace.clamp_min(EPS)
        for domain, activations in fp_domains.items():
            fp_var = directional_variance(activations[location], basis, device)
            fp_trace = covariance_trace(activations[location], device)
            p_domain = fp_var / fp_trace.clamp_min(EPS)
            enrichment = (p_domain + EPS) / (p_cal + EPS)
            ordered = torch.argsort(enrichment, descending=True).cpu().numpy()
            bins = [
                torch.as_tensor(x.copy(), device=device)
                for x in np.array_split(ordered, groups)
            ]
            refs[(location, domain)] = dict(
                basis=basis,
                fp_variance=fp_var,
                fp_trace=fp_trace,
                enrichment=enrichment,
                bins=bins,
            )
    return refs


@torch.inference_mode()
def directional_rows(candidate, quant_domains, references, locations, device):
    """Eq. (4)/(6) survivor rate and Eq. (7) RMS deviation by group."""
    rows = []
    for location in locations:
        for domain, activations in quant_domains.items():
            ref = references[(location, domain)]
            q_var = directional_variance(activations[location], ref["basis"], device)
            q_trace = covariance_trace(activations[location], device)
            survival = (q_var / q_trace.clamp_min(EPS)) / (
                ref["fp_variance"] / ref["fp_trace"].clamp_min(EPS)
            ).clamp_min(EPS)
            deviation = (survival.clamp_min(0).sqrt() - 1).square()
            for group_index, indices in enumerate(ref["bins"], 1):
                s = survival[indices]
                d = deviation[indices]
                e = ref["enrichment"][indices]
                rows.append(
                    {
                        "candidate_id": candidate,
                        "location": location,
                        "domain": domain,
                        "enrichment_group": group_index,
                        "num_directions": int(indices.numel()),
                        "enrichment_mean": float(e.mean()),
                        "enrichment_median": float(e.median()),
                        "survivor_mean": float(s.mean()),
                        "survivor_median": float(s.median()),
                        "survivor_std": float(s.std(unbiased=False)),
                        "survivor_deviation_mean": float(d.mean()),
                        "survivor_deviation_sum": float(d.sum()),
                    }
                )
    return rows


def evaluate_tasks(model, tokenizer, tasks, limit, device, seed):
    """Run the installed lm-eval API directly, avoiding checkpoint copies."""
    if not tasks:
        return {}, {}
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(
        pretrained=model, tokenizer=tokenizer, device=str(device), batch_size="auto"
    )
    output = simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=limit,
        num_fewshot=5,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
        log_samples=False,
    )
    results = output.get("results", {})

    def accuracy(task):
        row = results.get(task, {})
        preferred = (
            "acc,none",
            "exact_match,strict-match",
            "exact_match,none",
            "acc_norm,none",
        )
        for key in preferred:
            if key in row:
                return float(row[key])
        for key, value in row.items():
            if not key.endswith("_stderr,none") and isinstance(value, (int, float)):
                return float(value)
        return None

    return {task: accuracy(task) for task in tasks}, results


def write_csv(path, rows, fieldnames=None):
    if not rows and not fieldnames:
        return
    fieldnames = fieldnames or list(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def correlation(x, y):
    from scipy.stats import pearsonr, spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result = {"n": int(len(x))}
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        result.update(pearson=None, pearson_p=None, spearman=None, spearman_p=None)
        return result
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    result.update(
        pearson=float(pearson.statistic),
        pearson_p=float(pearson.pvalue),
        spearman=float(spearman.statistic),
        spearman_p=float(spearman.pvalue),
    )
    return result


def build_correlations(figure1, figure2):
    output = {
        "cba_vs_survivor_deviation": {},
        "enriched_survivor_deviation_vs_accuracy": {},
    }
    keys = sorted(
        {(r["location"], r["domain"], r["enrichment_group"]) for r in figure1}
    )
    for location, domain, group in keys:
        rows = [
            r
            for r in figure1
            if (r["location"], r["domain"], r["enrichment_group"])
            == (location, domain, group)
        ]
        output["cba_vs_survivor_deviation"][
            f"{location}/{domain}/group_{group}"
        ] = correlation(
            [r["cba_loss"] for r in rows], [r["survivor_deviation_sum"] for r in rows]
        )
    # Primary Figure 1 statistic: Eq. (7) deviation summed over the top 50%
    # cross-domain-enriched directions, matching the paper's Figure 3 setup.
    for location, domain in sorted({(r["location"], r["domain"]) for r in figure1}):
        rows = [
            r
            for r in figure1
            if r["location"] == location
            and r["domain"] == domain
            and int(r["enrichment_group"]) <= 5
        ]
        by_candidate = {}
        for row in rows:
            by_candidate.setdefault(row["candidate_id"], []).append(row)
        cba, deviation = [], []
        for candidate_rows in by_candidate.values():
            cba.append(float(candidate_rows[0]["cba_loss"]))
            deviation.append(
                sum(float(r["survivor_deviation_sum"]) for r in candidate_rows)
            )
        output["cba_vs_survivor_deviation"][
            f"{location}/{domain}/top5_deviation_sum"
        ] = correlation(cba, deviation)
    for metric in ("mmlu_accuracy", "gsm8k_accuracy"):
        for location in sorted({r["location"] for r in figure2}):
            rows = [
                r
                for r in figure2
                if r["location"] == location
                and r["domain"] == "ood"
                and int(r["enrichment_group"]) <= 5
                and r.get(metric) not in (None, "")
            ]
            by_candidate = {}
            for row in rows:
                by_candidate.setdefault(row["candidate_id"], []).append(row)
            deviation, accuracy = [], []
            for candidate_rows in by_candidate.values():
                # Figure 3 uses the top 50% enriched directions.  The bins are
                # disjoint, so summing their group sums is exactly
                # sum_i (1 - sqrt(s_i))^2 over those directions.
                deviation.append(
                    sum(float(r["survivor_deviation_sum"]) for r in candidate_rows)
                )
                accuracy.append(float(candidate_rows[0][metric]))
            output["enriched_survivor_deviation_vs_accuracy"][
                f"{location}/ood/top5_deviation_sum_vs_{metric}"
            ] = correlation(deviation, accuracy)
    return output


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="FP model/tokenizer name or path"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="existing fully quantized HF checkpoint",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--num_candidates", type=int, default=20)
    parser.add_argument(
        "--tasks",
        default=DEFAULT_TASKS,
        help="comma-separated lm-eval tasks; empty skips evaluation",
    )
    parser.add_argument("--limit", type=float, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke_only", action="store_true", help="run exactly the first two candidates"
    )
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument(
        "--order2_columns",
        type=int,
        default=8,
        help="fallback k when checkpoint mask metadata is unavailable",
    )
    parser.add_argument("--calibration_dataset", default="c4")
    parser.add_argument("--id_dataset", default="c4")
    parser.add_argument("--ood_dataset", default="wikitext2")
    parser.add_argument("--calibration_samples", type=int, default=8)
    parser.add_argument("--analysis_samples", type=int, default=8)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--enrichment_groups", type=int, default=10)
    parser.add_argument("--cba_objective", default="cba_mse_diag_all")
    parser.add_argument("--cba_projections", type=int, default=128)
    parser.add_argument("--whiten_rcond", type=float, default=1e-6)
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--candidate_seed", type=int, default=20261108)
    parser.add_argument("--eval_seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--analysis_device", default=None)
    parser.add_argument("--cache_dir", type=Path, default=None)
    parser.add_argument(
        "--datautils_path",
        type=Path,
        default=None,
        help="optional existing datautils.py with OOD loaders",
    )
    parser.add_argument("--save_candidate_weights", action="store_true")
    return parser.parse_args()


def validate_args(args):
    if args.num_candidates < 2:
        raise SystemExit("--num_candidates must be at least 2 for the smoke test")
    if args.group_size < 1 or not 0 < args.order2_columns < args.group_size:
        raise SystemExit("require 0 < --order2_columns < --group_size")
    if min(args.calibration_samples, args.analysis_samples, args.max_tokens) < 1:
        raise SystemExit("sample and token counts must be positive")
    if not args.checkpoint.joinpath("config.json").is_file():
        raise SystemExit(f"invalid HF checkpoint: {args.checkpoint}")


def main():
    args = parse_args()
    validate_args(args)
    args.order2_columns, mask_ratio_source = resolve_order2_columns(args)
    total_candidates = 2 if args.smoke_only else args.num_candidates
    args.outdir.mkdir(parents=True, exist_ok=True)
    figure1_path = args.outdir / "figure1_results.csv"
    figure2_path = args.outdir / "figure2_results.csv"
    masks_path = args.outdir / "candidate_masks.pt"
    config_path = args.outdir / "experiment_config.json"
    if not args.resume and any(
        p.exists() for p in (figure1_path, figure2_path, masks_path, config_path)
    ):
        raise SystemExit("outputs exist; pass --resume or choose another --outdir")

    random.seed(args.data_seed)
    np.random.seed(args.data_seed)
    torch.manual_seed(args.data_seed)
    device = torch.device(args.device)
    analysis_device = torch.device(args.analysis_device or args.device)
    tokenizer = load_tokenizer(args.model, args.checkpoint, args.cache_dir)
    loaders = get_loaders(args, tokenizer)

    print("Loading FP model and caching fixed references", flush=True)
    fp_model = load_model(args.model, device, cache_dir=args.cache_dir)
    fp_blocks = decoder_blocks(fp_model)
    locations = [0] if len(fp_blocks) == 1 else [0, len(fp_blocks) - 1]
    fp_modules = linear_modules(fp_blocks[0])
    fp_weights = {
        name: module.weight.detach().cpu().clone()
        for name, module in fp_modules.items()
    }
    fp_inputs = collect_linear_inputs(
        fp_model, loaders["calibration"], device, args.max_tokens
    )
    fp_calibration = collect_activations(
        fp_model,
        loaders["calibration"],
        locations,
        device,
        args.max_tokens,
        "FP/calibration",
    )
    fp_domains = {
        domain: collect_activations(
            fp_model,
            loaders[domain],
            locations,
            device,
            args.max_tokens,
            f"FP/{domain}",
        )
        for domain in ("id", "ood")
    }
    del fp_model, fp_modules, fp_blocks
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    references = make_references(
        fp_calibration, fp_domains, locations, analysis_device, args.enrichment_groups
    )
    print("Loading fully quantized checkpoint once", flush=True)
    model = load_model(args.checkpoint, device, cache_dir=args.cache_dir)
    modules = linear_modules(decoder_blocks(model)[0])
    if set(modules) != set(fp_weights):
        raise RuntimeError("FP and checkpoint first-block linear modules differ")
    if masks_path.exists():
        masks = torch.load(masks_path, map_location="cpu")
        if any(value.shape[0] < total_candidates for value in masks.values()):
            raise RuntimeError("saved candidate masks contain too few candidates")
    else:
        masks = candidate_masks(
            modules,
            args.num_candidates,
            args.group_size,
            args.order2_columns,
            args.candidate_seed,
        )
        torch.save(masks, masks_path)

    config = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    config.update(
        {
            "first_block_linear_modules": {
                name: list(weight.shape) for name, weight in fp_weights.items()
            },
            "analysis_locations": locations,
            "effective_num_candidates": total_candidates,
            "mask_ratio_source": mask_ratio_source,
            "average_order2_fraction": args.order2_columns / args.group_size,
            "quantizer": "binary_arb.high_order_residual: order=2 selected, order=1 complement",
            "survivor_rate": "(v^T C_Q v / Tr(C_Q)) / (v^T C_FP v / Tr(C_FP))",
            "survivor_deviation": "(sqrt(s)-1)^2 (Eq. 7)",
            "enrichment": "(p_domain(v)+eps)/(p_calibration(v)+eps), FP basis",
            "smoke_test": "candidates 0 and 1 are completed and flushed before later candidates",
            "evaluation_protocol": {
                "mmlu_num_fewshot": 5,
                "batch_size": "auto",
                "fixed_seed": args.eval_seed,
                "limit_per_task": args.limit,
                "survivor_activation_pool": (
                    "same lm-eval MMLU test documents and 5-shot contexts"
                    if args.ood_dataset == "mmlu"
                    else args.ood_dataset
                ),
            },
        }
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    figure1 = read_csv(figure1_path) if args.resume else []
    figure2 = read_csv(figure2_path) if args.resume else []
    completed = {int(row["candidate_id"]) for row in figure2}
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]

    for candidate in range(total_candidates):
        if candidate in completed:
            print(f"Skipping completed candidate {candidate}", flush=True)
            continue
        candidate_weights = install_candidate(
            modules, fp_weights, masks, candidate, device
        )
        # Inputs to later projections inside block zero depend on this candidate.
        # Capture them once and pass them through the existing layer-wise CBA path.
        candidate_inputs = collect_linear_inputs(
            model, loaders["calibration"], device, args.max_tokens
        )
        cba_loss = cba_score(
            fp_weights, candidate_weights, fp_inputs, candidate_inputs, args, device
        )
        quant_domains = {
            domain: collect_activations(
                model,
                loaders[domain],
                locations,
                device,
                args.max_tokens,
                f"candidate {candidate}/{domain}",
            )
            for domain in ("id", "ood")
        }
        metrics = directional_rows(
            candidate, quant_domains, references, locations, analysis_device
        )
        for row in metrics:
            row["cba_loss"] = cba_loss
        task_scores, raw_results = evaluate_tasks(
            model, tokenizer, tasks, args.limit, device, args.eval_seed
        )
        mmlu = task_scores.get("mmlu")
        gsm8k = task_scores.get("gsm8k")
        figure1.extend(metrics)
        figure2.extend(
            [{**row, "mmlu_accuracy": mmlu, "gsm8k_accuracy": gsm8k} for row in metrics]
        )
        write_csv(figure1_path, figure1)
        write_csv(figure2_path, figure2)
        (args.outdir / f"candidate_{candidate:03d}_eval.json").write_text(
            json.dumps({"scores": task_scores, "results": raw_results}, indent=2) + "\n"
        )
        if args.save_candidate_weights:
            torch.save(
                candidate_weights, args.outdir / f"candidate_{candidate:03d}_block0.pt"
            )
        print(
            f"Completed candidate {candidate}: CBA={cba_loss:.6g}, "
            f"MMLU={mmlu}, GSM8K={gsm8k}",
            flush=True,
        )
        if candidate == 1 and total_candidates > 2:
            print("Two-candidate smoke test completed; continuing full run", flush=True)
        del candidate_weights, candidate_inputs, quant_domains
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Normalize values read through CSV before correlation computation.
    for rows in (figure1, figure2):
        for row in rows:
            for key in ("candidate_id", "enrichment_group"):
                row[key] = int(row[key])
            for key in (
                "cba_loss",
                "survivor_deviation_mean",
                "survivor_deviation_sum",
            ):
                row[key] = float(row[key])
    correlations = build_correlations(figure1, figure2)
    (args.outdir / "correlations.json").write_text(
        json.dumps(correlations, indent=2) + "\n"
    )
    print(f"Results saved under {args.outdir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
