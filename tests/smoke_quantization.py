"""Offline CPU smoke test for one randomly initialized Hugging Face decoder."""

import argparse
import io
import json
import math
import os
from contextlib import redirect_stdout
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / "cache" / "smoke")
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from cli import build_parser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(8))
    parser.add_argument(
        "--method",
        choices=["arb-rc", "arb-x", "our-x-whiten-mask-all"],
        default="our-x-whiten-mask-all",
    )
    parser.add_argument("--arb_iterations", type=int, default=1)
    options = parser.parse_args()
    if options.arb_iterations < 1:
        parser.error("Iterations must be positive")
    task = options.task
    commands = json.loads((ROOT / "tests/reference_commands.json").read_text())
    args = build_parser().parse_args(shlex.split(commands[task])[2:])
    if options.method != "our-x-whiten-mask-all":
        args = build_parser().parse_args(
            [
                args.model,
                args.dataset,
                options.method,
                "--seed",
                str(args.seed),
                "--salient_metric",
                "hessian",
                "--order2_group",
            ]
        )
    args.arb_iterations = options.arb_iterations
    print(
        f"CPU smoke test: {options.method}, {args.arb_iterations} iterations, {args.model}, {args.dataset} settings, seed {args.seed}",
        flush=True,
    )

    import torch
    import transformers
    import run_arb
    import eval_ppl_utils
    from modelutils import find_layers
    from utils import autosearch_arb as search

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    print(f"torch {torch.__version__}, transformers {transformers.__version__}")
    if "qwen" in args.model.lower():
        config_cls = transformers.Qwen3Config
        model_cls = transformers.Qwen3ForCausalLM
        evaluate = eval_ppl_utils.qwen_eval
    else:
        config_cls = transformers.LlamaConfig
        model_cls = transformers.LlamaForCausalLM
        evaluate = eval_ppl_utils.llama_eval

    config = config_cls(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        vocab_size=256,
        max_position_embeddings=128,
    )
    model = model_cls(config).eval()
    model.seqlen = 80
    args.nsamples = 2
    args.device = "cpu"
    args.save = False
    run_arb.args = args
    run_arb.groupsize = args.blocksize
    tokens = torch.randint(config.vocab_size, (args.nsamples, model.seqlen))
    batches = [(row.unsqueeze(0), None) for row in tokens]
    layers = find_layers(model.model.layers[0])
    before = {name: layer.weight.detach().clone() for name, layer in layers.items()}
    if len(before) != 7:
        raise AssertionError(f"Unexpected projections: {list(before)}")

    # Redirect only explicit CUDA transfers and synchronization in this process.
    original_to = torch.Tensor.to

    def cpu_to(tensor, *pos, **kw):
        if pos and isinstance(pos[0], str) and pos[0].startswith("cuda"):
            pos = ("cpu", *pos[1:])
        return original_to(tensor, *pos, **kw)

    metric = {
        "arb-rc": "error_computing",
        "arb-x": "error_computing_x_all_accelerate",
    }.get(options.method, "error_computing_mask_search")
    score = getattr(search, metric)
    calls = 0

    def checked_score(weight, candidate, *extra):
        nonlocal calls
        if (
            metric == "error_computing_mask_search"
            and extra[0]["objective"] != "signed_surprisal_self_cosine"
        ):
            raise AssertionError("Unexpected mask objective")
        loss = score(weight, candidate, *extra)
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite mask loss")
        calls += 1
        return loss

    with (
        patch.object(torch.Tensor, "to", cpu_to),
        patch.object(torch.Tensor, "cuda", torch.Tensor.cpu),
        patch.object(torch.cuda, "synchronize", lambda: None),
        patch.object(search, metric, checked_score),
    ):
        stats = run_arb.quant_sequential(model, batches, args.device)

    total = sum(w.numel() for w in before.values())
    counts = stats["mask_bit_counts"]
    if (
        not calls
        or stats["mask_weight_count"] != total
        or sum(counts.values()) != total
    ):
        raise AssertionError((calls, stats, total))
    for name, layer in layers.items():
        if not torch.isfinite(layer.weight).all() or torch.equal(
            before[name], layer.weight
        ):
            raise AssertionError(f"Invalid or unchanged weights in {name}")
    output = io.StringIO()
    with redirect_stdout(output):
        evaluate(
            model, SimpleNamespace(input_ids=tokens.reshape(1, -1)), "cpu", "synthetic"
        )
    ppl = float(output.getvalue().split("Perplexity: ")[1].splitlines()[0])
    if not math.isfinite(ppl) or ppl <= 0:
        raise AssertionError(f"Invalid perplexity {ppl}")
    print(
        f"PASS: {calls} candidate scores, {total} weights, synthetic perplexity {ppl}"
    )


if __name__ == "__main__":
    main()
