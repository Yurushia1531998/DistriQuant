import argparse


def build_parser():
    def list_of_ints(arg):
        return list(map(int, arg.split(",")))

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model",
        type=str,
        choices=[
            "meta-llama/Llama-2-7b-hf",
            "meta-llama/Meta-Llama-3-8B",
            "Qwen/Qwen3-8B",
            "Qwen/Qwen2-1.5B",
            "Qwen/Qwen2-7B",
            "facebook/opt-1.3b",
        ],
    )
    parser.add_argument("dataset", type=str, choices=["c4", "wikitext2"])
    parser.add_argument(
        "low_quant_method",
        type=str,
        choices=["arb-rc", "arb-x", "our-x-whiten-mask-all"],
    )
    parser.add_argument("--order2_group", action="store_true", default=True)
    parser.add_argument("--our_x_projected_projections", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--num_p", type=int, default=1)
    parser.add_argument(
        "--salient_metric",
        type=str,
        choices=["magnitude", "hessian"],
        default="hessian",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--using_hessian", type=int, choices=[0], default=0)
    parser.add_argument("--using_AMP", type=int, choices=[0, 5], default=0)
    parser.add_argument("--amp_hessian_scale", type=float, default=1.0)
    parser.add_argument("--using_cos_sign", type=int, default=2)
    parser.add_argument("--using_gptq", type=int, choices=[0], default=0)
    parser.add_argument("--up_lim", type=int, default=50)
    parser.add_argument(
        "--fine_grained_scheme", type=str, choices=["arb-rc"], default="arb-rc"
    )
    parser.add_argument("--layer_index_list", type=str, choices=["99"], default="99")
    parser.add_argument("--our_gptq", type=int, default=1)
    parser.add_argument("--matrix_matching", type=int, default=2)
    parser.add_argument(
        "--mask_search_objective",
        choices=[
            "none",
            "cba_mse_diag_all",
            "signed_surprisal_self_cosine_all",
            "signed_surprisal_self_all",
            "signed_surprisal_self_cosine_no_white_all",
            "signed_surprisal_self_cosine_no_project_all",
            "signed_surprisal_self_cosine_all_no_white",
            "signed_surprisal_self_cosine_all_no_project",
        ],
        default="signed_surprisal_self_cosine_all",
    )
    parser.add_argument("--mask_search_weight_mse", type=float, default=0.0)
    parser.add_argument("--mask_search_output_mse", type=float, default=0.0)
    parser.add_argument("--mask_search_objective_weight", type=float, default=1.0)
    parser.add_argument("--mask_search_projections", type=int, default=32)
    parser.add_argument("--mask_search_max_tokens", type=int, default=4096)
    parser.add_argument("--mask_search_enforce_max_tokens", action="store_true")
    parser.add_argument("--mask_search_whiten_rcond", type=float, default=1e-06)
    parser.add_argument("--mask_search_signed_power", type=float, default=4.0)
    parser.add_argument("--mask_search_independent_column_swap", action="store_true")
    parser.add_argument(
        "--mask_search_independent_column_swap_k", type=int, default=None
    )
    parser.add_argument(
        "--mask_search_layer_index_list", type=list_of_ints, default=None
    )
    parser.add_argument("--save_name", type=str, default="")
    parser.add_argument(
        "--arb_iterations",
        type=int,
        default=15,
        help="Alternating updates per stage (use 1 for smoke tests).",
    )
    return parser
