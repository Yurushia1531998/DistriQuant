"""DistriQuant candidate scoring and structural mask search adapted from ARB-LLM."""
import numpy as np
import torch
import torch.nn.functional as F
from binary_arb import (
    high_order_residual,
    high_order_residual_alternating_order1,
    high_order_residual_alternating_mean,
    high_order_residual_alternating_order1_rc_nomean,
    high_order_residual_alternating_order2_rc_nomean,
)
from utils.mask import generate_structural_mask

MASK_SEARCH_CFG = {
    "objective": "none",
    "weight_mse": 1.0,
    "output_mse": 0.0,
    "objective_weight": 0.0,
    "mean_weight": 1.0,
    "projections": 32,
    "max_tokens": 4096,
    "enforce_max_tokens": False,
    "whiten_rcond": 1e-06,
    "signed_power": 2.0,
    "seed": 0,
    "independent_column_swap": False,
    "independent_column_swap_k": None,
}


def set_mask_search_cfg(**kwargs):
    MASK_SEARCH_CFG.update(kwargs)


def error_computing(origin_matrix, quantized_matrix):
    mse = torch.mean((origin_matrix - quantized_matrix) ** 2)
    return mse


_MASK_SEARCH_PROJECTIONS = {}
_CBA_MSE_OBJECTIVES = {
    "cba_mse_diag",
    "cba_mse_no_white",
    "cba_mse_diag_no_project",
    "cba_mse_no_white_no_project",
}
_CBA_NO_PROJECT_OBJECTIVES = {"cba_mse_diag_no_project", "cba_mse_no_white_no_project"}
_CBA_PEARSON_OBJECTIVES = {"cba_pearson"}
_CBA_COSINE_OBJECTIVES = {"cba_cosine"}
_SIGNED_SURPRISAL_OBJECTIVES = {
    "signed_surprisal_self",
    "signed_surprisal_self_cosine",
}
_SIGNED_SURPRISAL_NO_WHITE_OBJECTIVES = {"signed_surprisal_self_cosine_no_white"}
_SIGNED_SURPRISAL_NO_PROJECT_OBJECTIVES = {"signed_surprisal_self_cosine_no_project"}
_ALL_SIGNED_SURPRISAL_OBJECTIVES = (
    _SIGNED_SURPRISAL_OBJECTIVES
    | _SIGNED_SURPRISAL_NO_WHITE_OBJECTIVES
    | _SIGNED_SURPRISAL_NO_PROJECT_OBJECTIVES
)


def _canonical_mask_search_objective(name):
    """Strip layer-scope suffixes; map ..._all_no_* aliases."""
    name = str(name)
    if name.endswith("_all_no_white"):
        return name[: -len("_all_no_white")] + "_no_white"
    if name.endswith("_all_no_project"):
        return name[: -len("_all_no_project")] + "_no_project"
    return name.removesuffix("_all")


def _standardize_output(values, eps=1e-08):
    """Normalize every projected output using its own token statistics."""
    variance, mean = torch.var_mean(values, dim=0, correction=0, keepdim=True)
    return (values - mean) * torch.rsqrt(variance + eps)


def _covariance_whitener(values, rcond, eps=1e-08):
    """Return the mean and a regularized symmetric covariance whitener."""
    mean = values.mean(0, keepdim=True)
    centered = values - mean
    covariance = centered.T @ centered / max(values.shape[0], 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    floor = eigenvalues.max().clamp_min(eps) * max(float(rcond), eps)
    inverse_sqrt = (
        eigenvectors @ torch.diag(eigenvalues.clamp_min(floor).rsqrt()) @ eigenvectors.T
    )
    return (mean, inverse_sqrt)


def _diagonal_whiten(values, rcond, eps=1e-08):
    """Center and whiten with diag(C) only (per-column scaling)."""
    variance, mean = torch.var_mean(values, dim=0, correction=0, keepdim=True)
    floor = variance.max().clamp_min(eps) * max(float(rcond), eps)
    return (values - mean) * variance.clamp_min(floor).rsqrt()


def _signed_power_transform(values, power, clip=5.0):
    if power <= 0:
        raise ValueError("mask-search signed power must be positive")
    values = values.clamp(-clip, clip)
    return values.sign() * values.abs().pow(power)


@torch.no_grad()
def signed_surprisal_self_cosine_loss(
    quant_output,
    fp_output,
    *,
    projections=None,
    seed=None,
    signed_power=None,
    whiten_rcond=None,
    eps=1e-08,
):
    """Mask-search ``signed_surprisal_self_cosine`` loss ``1 - mean_cos``.

    Uses the same projection / whitening / signed-power pipeline as mask search
    (self whitener on the quantized projected scores).
    """
    cfg = MASK_SEARCH_CFG
    n_proj = int(cfg["projections"] if projections is None else projections)
    seed = int(cfg["seed"] if seed is None else seed)
    power = float(cfg["signed_power"] if signed_power is None else signed_power)
    rcond = float(cfg["whiten_rcond"] if whiten_rcond is None else whiten_rcond)
    y_q = quant_output.reshape(-1, quant_output.shape[-1]).float()
    y_fp = fp_output.reshape(-1, fp_output.shape[-1]).to(
        device=y_q.device, dtype=torch.float32
    )
    rank = min(n_proj, y_q.shape[1]) if n_proj > 0 else y_q.shape[1]
    if rank >= y_q.shape[1]:
        scores_q, scores_fp = (y_q, y_fp)
    else:
        projection = _fixed_mask_search_projection(y_q.shape[1], rank, seed, y_q.device)
        scores_q = y_q @ projection
        scores_fp = y_fp @ projection
    fp_mean, fp_whitener = _covariance_whitener(scores_fp, rcond, eps)
    q_mean, q_whitener = _covariance_whitener(scores_q, rcond, eps)
    fp_signed = _signed_power_transform((scores_fp - fp_mean) @ fp_whitener, power)
    q_signed = _signed_power_transform((scores_q - q_mean) @ q_whitener, power)
    cosine = F.cosine_similarity(q_signed, fp_signed, dim=0, eps=eps).mean()
    return (1 - cosine, cosine)


def _fixed_mask_search_projection(rows, rank, seed, device):
    key = (rows, rank, seed, str(device))
    if key not in _MASK_SEARCH_PROJECTIONS:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        projection = torch.randn(rows, rank, generator=generator)
        _MASK_SEARCH_PROJECTIONS[key] = torch.linalg.qr(projection, mode="reduced")[
            0
        ].to(device)
    return _MASK_SEARCH_PROJECTIONS[key]


@torch.no_grad()
def prepare_mask_search_error_context(origin_matrix, quant_inputs=None, fp_inputs=None):
    """Cache data shared by every mask candidate in one search."""
    cfg = MASK_SEARCH_CFG
    objective = _canonical_mask_search_objective(cfg["objective"])
    valid_objectives = (
        {"none"}
        | _ALL_SIGNED_SURPRISAL_OBJECTIVES
        | _CBA_MSE_OBJECTIVES
        | _CBA_COSINE_OBJECTIVES
        | _CBA_PEARSON_OBJECTIVES
    )
    if objective not in valid_objectives:
        raise ValueError(f"unknown mask-search objective: {objective}")
    context = {
        "objective": objective,
        "weight_mse": float(cfg["weight_mse"]),
        "output_mse": float(cfg["output_mse"]),
        "objective_weight": float(cfg["objective_weight"]),
        "mean_weight": float(cfg["mean_weight"]),
    }
    needs_output = context["output_mse"] != 0 or (
        objective != "none" and context["objective_weight"] != 0
    )
    if not needs_output:
        return context
    if quant_inputs is None or fp_inputs is None:
        raise ValueError("mask-search output losses require quantized and FP inputs")
    if isinstance(quant_inputs, (list, tuple)):
        quant_inputs = torch.cat(quant_inputs)
    if isinstance(fp_inputs, (list, tuple)):
        fp_inputs = torch.cat(fp_inputs)
    sample_shape = None
    xq = quant_inputs.reshape(-1, quant_inputs.shape[-1]).float()
    xfp = fp_inputs.reshape(-1, fp_inputs.shape[-1]).float()
    if xq.shape != xfp.shape:
        raise ValueError(
            f"quantized/FP mask-search inputs differ: {tuple(xq.shape)} != {tuple(xfp.shape)}"
        )
    if xq.shape[1] != origin_matrix.shape[1]:
        raise ValueError("mask-search input width does not match weight width")
    max_tokens = int(cfg["max_tokens"])
    use_full_output = (
        objective
        in _SIGNED_SURPRISAL_NO_PROJECT_OBJECTIVES | _CBA_NO_PROJECT_OBJECTIVES
    )
    rank = (
        origin_matrix.shape[0]
        if use_full_output
        else min(int(cfg["projections"]), origin_matrix.shape[0])
    )
    if max_tokens < 1 or rank < 1:
        raise ValueError("mask-search token and output dimensions must be positive")
    # The reference objective uses all tokens unless the cap is explicitly enforced.
    use_all_tokens = not bool(cfg["enforce_max_tokens"]) and (
        objective in _ALL_SIGNED_SURPRISAL_OBJECTIVES
        or objective in _CBA_MSE_OBJECTIVES - _CBA_NO_PROJECT_OBJECTIVES
        or objective in _CBA_PEARSON_OBJECTIVES
    )
    if not use_all_tokens and sample_shape is None and (xq.shape[0] > max_tokens):
        indices = torch.linspace(
            0, xq.shape[0] - 1, max_tokens, device=xq.device
        ).long()
        xq, xfp = (xq[indices], xfp[indices])
    device = origin_matrix.device
    xq, xfp = (xq.to(device), xfp.to(device))
    eps = 1e-08
    projection = None
    if use_full_output:
        yfp = xfp @ origin_matrix.float().T
    else:
        projection = _fixed_mask_search_projection(
            origin_matrix.shape[0], rank, int(cfg["seed"]), device
        )
        yfp = xfp @ (origin_matrix.float().T @ projection)
    context.update(
        xq=xq,
        projection=projection,
        yfp=yfp,
        output_norm=yfp.square().sum().clamp_min(eps),
    )
    if (
        objective
        in _CBA_MSE_OBJECTIVES | _CBA_PEARSON_OBJECTIVES | _CBA_COSINE_OBJECTIVES
    ):
        fp_z = (
            yfp - yfp.mean(0, keepdim=True)
            if objective
            in {
                "cba_mse_no_white",
                "cba_mse_no_white_no_project",
                "cba_pearson",
                "cba_cosine",
            }
            else _diagonal_whiten(yfp, cfg["whiten_rcond"], eps)
        )
        context.update(fp_z=fp_z, whiten_rcond=float(cfg["whiten_rcond"]))
    elif objective in _SIGNED_SURPRISAL_NO_WHITE_OBJECTIVES:
        signed_power = float(cfg["signed_power"])
        fp_signed = _signed_power_transform(_standardize_output(yfp, eps), signed_power)
        context.update(
            fp_signed=fp_signed,
            fp_signed_norm=fp_signed.square().sum().clamp_min(eps),
            signed_power=signed_power,
        )
    elif (
        objective
        in _SIGNED_SURPRISAL_OBJECTIVES | _SIGNED_SURPRISAL_NO_PROJECT_OBJECTIVES
    ):
        signed_power = float(cfg["signed_power"])
        fp_mean, fp_whitener = _covariance_whitener(yfp, cfg["whiten_rcond"], eps)
        fp_signed = _signed_power_transform((yfp - fp_mean) @ fp_whitener, signed_power)
        context.update(
            fp_mean=fp_mean,
            fp_whitener=fp_whitener,
            fp_signed=fp_signed,
            fp_signed_norm=fp_signed.square().sum().clamp_min(eps),
            whiten_rcond=float(cfg["whiten_rcond"]),
            signed_power=signed_power,
        )
    return context


@torch.no_grad()
def error_computing_mask_search(origin_matrix, quantized_matrix, context):
    """Evaluate one candidate with the configured reconstruction/output loss."""
    # Self-whitening estimates each covariance separately. Cosines run over tokens.
    loss = origin_matrix.new_zeros(())
    if context["weight_mse"]:
        loss = loss + context["weight_mse"] * error_computing(
            origin_matrix, quantized_matrix
        )
    objective = context["objective"]
    if not context["output_mse"] and (
        objective == "none" or not context["objective_weight"]
    ):
        return loss
    if context["projection"] is None:
        yq = context["xq"] @ quantized_matrix.float().T
    else:
        yq = context["xq"] @ (quantized_matrix.float().T @ context["projection"])
    if context["output_mse"]:
        loss = (
            loss
            + context["output_mse"]
            * (yq - context["yfp"]).square().sum()
            / context["output_norm"]
        )
    if objective == "none" or not context["objective_weight"]:
        return loss
    if objective in _CBA_PEARSON_OBJECTIVES:
        q_z = yq - yq.mean(0, keepdim=True)
        value = 1 - F.cosine_similarity(q_z, context["fp_z"], dim=0, eps=1e-08).mean()
    elif objective in _CBA_COSINE_OBJECTIVES:
        q_z = yq - yq.mean(0, keepdim=True)
        value = 1 - F.cosine_similarity(
            q_z.flatten(), context["fp_z"].flatten(), dim=0, eps=1e-08
        )
    elif objective in _CBA_MSE_OBJECTIVES:
        q_z = (
            yq - yq.mean(0, keepdim=True)
            if objective in {"cba_mse_no_white", "cba_mse_no_white_no_project"}
            else _diagonal_whiten(yq, context["whiten_rcond"])
        )
        value = (q_z - context["fp_z"]).square().mean() / 2
    elif objective in _SIGNED_SURPRISAL_NO_WHITE_OBJECTIVES:
        q_signed = _signed_power_transform(
            _standardize_output(yq), context["signed_power"]
        )
        value = (
            1
            - F.cosine_similarity(
                q_signed, context["fp_signed"], dim=0, eps=1e-08
            ).mean()
        )
    elif (
        objective
        in _SIGNED_SURPRISAL_OBJECTIVES | _SIGNED_SURPRISAL_NO_PROJECT_OBJECTIVES
    ):
        mean, whitener = _covariance_whitener(yq, context["whiten_rcond"])
        q_signed = _signed_power_transform(
            (yq - mean) @ whitener, context["signed_power"]
        )
        if objective.endswith("_cosine") or objective.endswith("_no_project"):
            value = (
                1
                - F.cosine_similarity(
                    q_signed, context["fp_signed"], dim=0, eps=1e-08
                ).mean()
            )
        else:
            value = (q_signed - context["fp_signed"]).square().sum() / context[
                "fp_signed_norm"
            ]
    return loss + context["objective_weight"] * value


@torch.no_grad()
def select_salient_columns_by_independent_swap(
    origin_matrix, top_columns, context, max_selected
):
    """Rank independent A-to-B pseudo-weight swaps by loss reduction.

    A quantizes every column as one order-2 group. B quantizes only the
    candidate columns as a second order-2 group. Each score changes exactly
    one candidate column from A to B; interactions between swaps are
    intentionally not re-evaluated.
    """
    if max_selected < 1 or top_columns.numel() == 0:
        return (top_columns[:0], origin_matrix.new_empty((0,)))
    all_mask = torch.ones_like(origin_matrix, dtype=torch.bool)
    candidate_mask = torch.zeros_like(all_mask)
    candidate_mask[:, top_columns] = True
    pseudo_a = high_order_residual(origin_matrix, all_mask, order=2)
    pseudo_b = high_order_residual(origin_matrix, candidate_mask, order=2)
    old_loss = error_computing_mask_search(origin_matrix, pseudo_a, context)
    improvements = []
    for column in top_columns:
        candidate = pseudo_a.clone()
        candidate[:, column] = pseudo_b[:, column]
        new_loss = error_computing_mask_search(origin_matrix, candidate, context)
        improvements.append(old_loss - new_loss)
    improvements = torch.stack(improvements)
    positive_indices = torch.nonzero(improvements > 0, as_tuple=False).flatten()
    count = min(int(max_selected), positive_indices.numel())
    if count == 0:
        return (top_columns[:0], improvements)
    best = torch.topk(improvements[positive_indices], k=count).indices
    return (top_columns[positive_indices[best]], improvements)


# Original ARB-X normalization for the activation-weighted residual.
error_N = 2048 * 4096 * 128


def error_computing_x_all_accelerate(origin_matrix, quantized_matrix, S):
    """Compute the activation-weighted error tr(R R^T S) with R = (W - Q)^T."""
    R = (origin_matrix - quantized_matrix).T
    P = torch.einsum("ik,jk->ij", R, R)
    return torch.sum(P * S) / error_N


def search_x_masks(
    origin_matrix,
    up_lim=30,
    num_p=1,
    inp=None,
    iter=0,
    order2_group=False,
    iterations=15,
):
    """Use MSE for the salient prefix and S-weighted error for the remaining split."""
    minimal_value = float("inf")
    minimal_value_0 = float("inf")
    true_counts = origin_matrix.abs().sum(dim=0)
    _, top_braq_2_columns = torch.topk(true_counts, up_lim)
    for i in range(1, up_lim):
        mask3 = torch.full((origin_matrix.shape[0], origin_matrix.shape[1]), False).to(
            origin_matrix.device
        )
        mask3[:, top_braq_2_columns[:i]] = True
        group3 = high_order_residual(origin_matrix, mask3, order=2)
        group4 = high_order_residual(origin_matrix, ~mask3, order=2)
        quantize_error_0 = error_computing(origin_matrix, group4 + group3)
        if quantize_error_0 < minimal_value_0:
            minimal_value_0 = quantize_error_0
            optimal_split_0 = i
    _, top_braq_2_columns = torch.topk(true_counts, optimal_split_0)
    mask3 = torch.full((origin_matrix.shape[0], origin_matrix.shape[1]), False).to(
        origin_matrix.device
    )
    mask3[:, top_braq_2_columns] = True
    group3 = high_order_residual_alternating_mean(
        origin_matrix, mask3, order=2, num_iters=iterations
    )
    mask_list = []
    optimal_split_list = []
    if order2_group:
        mask0 = mask3.clone()
        minimal_value2 = float("inf")
        group0 = torch.zeros(origin_matrix.shape, device=origin_matrix.device)
        for i in range(num_p):
            search_matrix = origin_matrix * mask0
            flat_abs_tensor = torch.abs(search_matrix).view(-1)
            flat_abs_tensor_nonzero = flat_abs_tensor[flat_abs_tensor != 0]
            percentiles = torch.linspace(0.1, 0.9, 81).to(origin_matrix.device)
            percentile_values = torch.tensor(
                np.quantile(
                    flat_abs_tensor_nonzero.detach().cpu().numpy(),
                    q=percentiles.cpu().numpy(),
                    axis=None,
                    keepdims=False,
                )
            ).to(origin_matrix.device)
            flag = False
            for split_value in percentile_values:
                mask4, mask5 = generate_structural_mask(
                    origin_matrix, ~mask0, split_value
                )
                group1 = high_order_residual(origin_matrix, mask4, order=2)
                group2 = high_order_residual(origin_matrix, mask5, order=2)
                quantize_error = error_computing(
                    origin_matrix, group1 + group2 + group0
                )
                if quantize_error < minimal_value2:
                    minimal_value2 = quantize_error
                    optimal_split = split_value
                    optimal_group2 = group2
                    best_mask4 = mask4
                    best_mask5 = mask5
                    flag = True
            if not flag:
                optimal_split = percentile_values[0]
                best_mask4, best_mask5 = generate_structural_mask(
                    origin_matrix, ~mask0, optimal_split
                )
            mask0 = mask0 & ~best_mask5
            mask_list.append(best_mask5)
            group0 = group0 + optimal_group2
        mask_list.append(best_mask4)
    else:
        mask_list.append(mask3)
    for i in range(num_p):
        search_matrix = origin_matrix * ~mask3
        flat_abs_tensor = torch.abs(search_matrix).view(-1)
        percentiles = torch.linspace(0.1, 0.9, 81).to(origin_matrix.device)
        percentile_values = torch.tensor(
            np.quantile(
                flat_abs_tensor.detach().cpu().numpy(),
                q=percentiles.cpu().numpy(),
                axis=None,
                keepdims=False,
            )
        ).to(origin_matrix.device)
        flag = False
        for split_value in percentile_values:
            mask1, mask2 = generate_structural_mask(origin_matrix, mask3, split_value)
            group1 = high_order_residual(origin_matrix, mask1, order=1)
            group2 = high_order_residual(origin_matrix, mask2, order=1)
            quantize_error = error_computing_x_all_accelerate(
                origin_matrix, group1 + group2 + group3, inp
            )
            if quantize_error < minimal_value:
                minimal_value = quantize_error
                optimal_split = split_value
                best_mask2 = mask2
                best_mask1 = mask1
                flag = True
        if not flag:
            optimal_split = percentile_values[0]
            best_mask1, best_mask2 = generate_structural_mask(
                origin_matrix, mask3, optimal_split
            )
        optimal_group2 = high_order_residual_alternating_order1(
            origin_matrix, best_mask2, order=1, iter=iterations
        )
        mask_list.append(best_mask2)
        optimal_split_list.append(optimal_split)
        group3 = group3 + optimal_group2
        mask3 = mask3 | best_mask2
    mask_list.append(best_mask1)
    return (optimal_split_list, mask_list)


def search_rc_masks(
    origin_matrix,
    up_lim=30,
    num_p=1,
    inp=None,
    iter=0,
    order2_group=False,
    iterations=15,
    original_weight=None,
    quant_inputs=None,
    fp_inputs=None,
):
    """Search ranked column prefixes, then refine groups with percentile splits."""
    minimal_value = float("inf")
    minimal_value_0 = float("inf")
    all_search = str(MASK_SEARCH_CFG["objective"]).endswith("_all")
    search_weight = original_weight if original_weight is not None else origin_matrix
    mask_search_context = prepare_mask_search_error_context(
        search_weight, quant_inputs, fp_inputs
    )
    new_search_enabled = float(MASK_SEARCH_CFG["output_mse"]) != 0 or (
        str(MASK_SEARCH_CFG["objective"]) != "none"
        and float(MASK_SEARCH_CFG["objective_weight"]) != 0
    )
    true_counts = origin_matrix.abs().sum(dim=0)
    candidate_count = min(int(up_lim), origin_matrix.shape[1])
    _, top_braq_2_columns = torch.topk(true_counts, candidate_count)
    if MASK_SEARCH_CFG["independent_column_swap"]:
        configured_k = MASK_SEARCH_CFG["independent_column_swap_k"]
        max_selected = (
            max(1, origin_matrix.shape[1] // 10)
            if configured_k is None
            else int(configured_k)
        )
        top_braq_2_columns, _ = select_salient_columns_by_independent_swap(
            search_weight, top_braq_2_columns, mask_search_context, max_selected
        )
    else:
        for i in range(1, candidate_count):
            mask3 = torch.full(
                (origin_matrix.shape[0], origin_matrix.shape[1]), False
            ).to(origin_matrix.device)
            mask3[:, top_braq_2_columns[:i]] = True
            group3 = high_order_residual(origin_matrix, mask3, order=2)
            group4 = high_order_residual(origin_matrix, ~mask3, order=2)
            quantized_matrix = group4 + group3
            if new_search_enabled:
                candidate = high_order_residual(
                    search_weight, mask3, order=2
                ) + high_order_residual(search_weight, ~mask3, order=2)
                quantize_error_0 = error_computing_mask_search(
                    search_weight, candidate, mask_search_context
                )
            else:
                quantize_error_0 = error_computing(origin_matrix, quantized_matrix)
            if quantize_error_0 < minimal_value_0:
                minimal_value_0 = quantize_error_0
                optimal_split_0 = i
        optimal_split_0 = optimal_split_0 if candidate_count > 1 else 1
        top_braq_2_columns = top_braq_2_columns[:optimal_split_0]
    mask3 = torch.full((origin_matrix.shape[0], origin_matrix.shape[1]), False).to(
        origin_matrix.device
    )
    mask3[:, top_braq_2_columns] = True
    group3 = (
        high_order_residual_alternating_order2_rc_nomean(
            origin_matrix, mask3, order=2, iter=iterations
        )
        if mask3.any()
        else torch.zeros_like(origin_matrix)
    )
    mask_list = []
    optimal_split_list = []
    if order2_group and (not mask3.any()):
        mask_list.extend([mask3.clone() for _ in range(num_p + 1)])
    elif order2_group:
        mask0 = mask3.clone()
        minimal_value2 = float("inf")
        group0 = torch.zeros(origin_matrix.shape, device=origin_matrix.device)
        group0_weight = torch.zeros_like(search_weight)
        for i in range(num_p):
            search_matrix = origin_matrix * mask0
            flat_abs_tensor = torch.abs(search_matrix).view(-1)
            flat_abs_tensor_nonzero = flat_abs_tensor[flat_abs_tensor != 0]
            if flat_abs_tensor_nonzero.numel() == 0:
                flat_abs_tensor_nonzero = flat_abs_tensor
            percentiles = torch.linspace(0.1, 0.9, 81).to(origin_matrix.device)
            percentile_values = torch.tensor(
                np.quantile(
                    flat_abs_tensor_nonzero.detach().cpu().numpy(),
                    q=percentiles.cpu().numpy(),
                    axis=None,
                    keepdims=False,
                )
            ).to(origin_matrix.device)
            flag = False
            for split_value in percentile_values:
                mask4, mask5 = generate_structural_mask(
                    origin_matrix, ~mask0, split_value
                )
                group1 = high_order_residual(origin_matrix, mask4, order=2)
                group2 = high_order_residual(origin_matrix, mask5, order=2)
                quantized_matrix = group1 + group2 + group0
                if all_search:
                    candidate = (
                        high_order_residual(search_weight, mask4, order=2)
                        + high_order_residual(search_weight, mask5, order=2)
                        + group0_weight
                    )
                    quantize_error = error_computing_mask_search(
                        search_weight, candidate, mask_search_context
                    )
                else:
                    quantize_error = error_computing(origin_matrix, quantized_matrix)
                if quantize_error < minimal_value2:
                    minimal_value2 = quantize_error
                    optimal_split = split_value
                    optimal_group2 = group2
                    best_mask4 = mask4
                    best_mask5 = mask5
                    flag = True
            if not flag:
                optimal_split = percentile_values[0]
                best_mask4, best_mask5 = generate_structural_mask(
                    origin_matrix, ~mask0, optimal_split
                )
            mask0 = mask0 & ~best_mask5
            mask_list.append(best_mask5)
            group0 = group0 + optimal_group2
            if all_search:
                group0_weight = group0_weight + high_order_residual(
                    search_weight, best_mask5, order=2
                )
        mask_list.append(best_mask4)
    else:
        mask_list.append(mask3)
    if all_search:
        group3_weight = (
            high_order_residual_alternating_order2_rc_nomean(
                search_weight, mask3, order=2, iter=iterations
            )
            if mask3.any()
            else torch.zeros_like(search_weight)
        )
    for i in range(num_p):
        search_matrix = origin_matrix * ~mask3
        flat_abs_tensor = torch.abs(search_matrix).view(-1)
        percentiles = torch.linspace(0.1, 0.9, 81).to(origin_matrix.device)
        percentile_values = torch.tensor(
            np.quantile(
                flat_abs_tensor.detach().cpu().numpy(),
                q=percentiles.cpu().numpy(),
                axis=None,
                keepdims=False,
            )
        ).to(origin_matrix.device)
        flag = False
        for split_value in percentile_values:
            mask1, mask2 = generate_structural_mask(origin_matrix, mask3, split_value)
            group1 = high_order_residual(origin_matrix, mask1, order=1)
            group2 = high_order_residual(origin_matrix, mask2, order=1)
            quantized_matrix = group1 + group2 + group3
            if all_search:
                candidate = (
                    high_order_residual(search_weight, mask1, order=1)
                    + high_order_residual(search_weight, mask2, order=1)
                    + group3_weight
                )
                quantize_error = error_computing_mask_search(
                    search_weight, candidate, mask_search_context
                )
            elif new_search_enabled:
                quantize_error = error_computing(origin_matrix, quantized_matrix)
            else:
                quantize_error = error_computing(origin_matrix, quantized_matrix)
            if quantize_error < minimal_value:
                minimal_value = quantize_error
                optimal_split = split_value
                best_mask2 = mask2
                best_mask1 = mask1
                flag = True
        if not flag:
            optimal_split = percentile_values[0]
            best_mask1, best_mask2 = generate_structural_mask(
                origin_matrix, mask3, optimal_split
            )
        optimal_group2 = high_order_residual_alternating_order1_rc_nomean(
            origin_matrix, best_mask2, order=1, iter=0
        )
        mask_list.append(best_mask2)
        optimal_split_list.append(optimal_split)
        group3 = group3 + optimal_group2
        if all_search:
            group3_weight = (
                group3_weight
                + high_order_residual_alternating_order1_rc_nomean(
                    search_weight, best_mask2, order=1, iter=0
                )
            )
        mask3 = mask3 | best_mask2
    mask_list.append(best_mask1)
    return (optimal_split_list, mask_list)
