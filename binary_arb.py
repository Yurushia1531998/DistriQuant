"""ARB-LLM residual binarization and the optional whitened update ablation."""
from utils.projected_reconstruction import fixed_projection
from utils.whitened_reconstruction import (
    prepare_whitened_dot_cache,
    whitened_dot_metrics_from_cache,
    centered_full_mse_from_grams,
)


import torch
import torch.nn as nn
import math

index = 0


@torch.no_grad()
def high_order_residual(x, mask, order=2):
    """Approximate the masked weight as a sum of scaled binary residuals."""
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))

        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all = torch.where(
            torch.isnan(scale_tensor_all),
            torch.zeros_like(scale_tensor_all),
            scale_tensor_all,
        )

        binary = torch.sign(masked_x_tensor)
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask

    return sum_order


@torch.no_grad()
def high_order_residual_alternating_order2_rc_nomean(x, mask, order=2, iter=15):
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    binary_list = []
    alpha_list_r = []
    alpha_list_c = []
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))

        # alpha row
        scale_tensor_all_r = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all_r = torch.where(
            torch.isnan(scale_tensor_all_r),
            torch.zeros_like(scale_tensor_all_r),
            scale_tensor_all_r,
        )
        alpha_list_r.append(scale_tensor_all_r.clone())
        # alpha column
        scale_tensor_all_c = torch.nanmean(
            torch.abs(masked_x_tensor / scale_tensor_all_r[:, None]), dim=0
        )
        scale_tensor_all_c = torch.where(
            torch.isnan(scale_tensor_all_c),
            torch.zeros_like(scale_tensor_all_c),
            scale_tensor_all_c,
        )
        alpha_list_c.append(scale_tensor_all_c.clone())

        binary = torch.sign(masked_x_tensor)
        binary_list.append(binary.clone())
        binary *= scale_tensor_all_r[:, None]
        binary *= scale_tensor_all_c[None, :]
        sum_order = sum_order + binary * mask

    # Alternating update
    sum_order_alternating = sum_order.clone()

    for k in range(iter):
        # 2-1. Fix mean, alpha column, and B, update alpha row 0
        W_tilde = (
            new_matrix
            - (alpha_list_c[1][None, :] * alpha_list_r[1][:, None] * binary_list[1])
            * mask
        )
        alpha_c_B = alpha_list_c[0][None, :] * binary_list[0] * mask
        alpha_list_r[0] = torch.sum(alpha_c_B * W_tilde, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-8
        )

        # 2-2. Fix mean, alpha row, and B, update alpha column 0
        alpha_r_B = alpha_list_r[0][:, None] * binary_list[0] * mask
        alpha_list_c[0] = torch.sum(alpha_r_B * W_tilde, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-8
        )

        # 2-3. Fix mean, alpha column, and B, update alpha row 1
        W_tilde = (
            new_matrix
            - (alpha_list_c[0][None, :] * alpha_list_r[0][:, None] * binary_list[0])
            * mask
        )
        alpha_c_B = alpha_list_c[1][None, :] * binary_list[1] * mask
        alpha_list_r[1] = torch.sum(alpha_c_B * W_tilde, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-8
        )

        # 2-4. Fix mean, alpha row, and B, update alpha column 1
        alpha_r_B = alpha_list_r[1][:, None] * binary_list[1] * mask
        alpha_list_c[1] = torch.sum(alpha_r_B * W_tilde, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-8
        )

        # 3. Fix mean and alpha, update B
        new_matrix_expanded = new_matrix.unsqueeze(-1)
        comb0 = alpha_list_r[0].reshape(-1, 1) @ alpha_list_c[0].reshape(1, -1)
        comb1 = alpha_list_r[1].reshape(-1, 1) @ alpha_list_c[1].reshape(1, -1)
        v = torch.stack(
            [-comb0 - comb1, -comb0 + comb1, comb0 - comb1, comb0 + comb1], dim=2
        )

        min_indices = torch.argmin(torch.abs(new_matrix_expanded - v), dim=-1)

        binary_list[0] = torch.ones_like(min_indices)
        binary_list[0][(min_indices == 0) | (min_indices == 1)] = -1
        binary_list[1] = torch.ones_like(min_indices)
        binary_list[1][(min_indices == 0) | (min_indices == 2)] = -1

        # Final refine results
        sum_order_alternating = (
            torch.zeros_like(x)
            + (
                alpha_list_c[0][None, :] * alpha_list_r[0][:, None] * binary_list[0]
                + alpha_list_c[1][None, :] * alpha_list_r[1][:, None] * binary_list[1]
            )
            * mask
        )

    return sum_order_alternating


@torch.no_grad()
def high_order_residual_alternating_order1_rc_nomean(x, mask, order=2, iter=15):
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))

        # alpha row
        scale_tensor_all_r = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all_r = torch.where(
            torch.isnan(scale_tensor_all_r),
            torch.zeros_like(scale_tensor_all_r),
            scale_tensor_all_r,
        )
        # alpha column
        scale_tensor_all_c = torch.nanmean(
            torch.abs(masked_x_tensor / scale_tensor_all_r[:, None]), dim=0
        )
        scale_tensor_all_c = torch.where(
            torch.isnan(scale_tensor_all_c),
            torch.zeros_like(scale_tensor_all_c),
            scale_tensor_all_c,
        )

        binary = torch.sign(masked_x_tensor)
        new_binary = binary.clone()
        binary *= scale_tensor_all_r[:, None]
        binary *= scale_tensor_all_c[None, :]
        sum_order = sum_order + binary * mask

    # Alternating update
    sum_order_alternating = sum_order.clone()
    new_alpha_r = scale_tensor_all_r.clone()
    new_alpha_c = scale_tensor_all_c.clone()
    for k in range(iter):
        # 1-1. Fix mean, alpha column, and B, update alpha row
        alpha_c_B = new_alpha_c[None, :] * new_binary * mask
        new_alpha_r = torch.sum(alpha_c_B * new_matrix, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-8
        )

        # 1-2. Fix mean, alpha row, and B, update alpha column
        alpha_r_B = new_alpha_r[:, None] * new_binary * mask
        new_alpha_c = torch.sum(alpha_r_B * new_matrix, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-8
        )

        # Final refine results
        sum_order_alternating = (
            torch.zeros_like(x)
            + new_alpha_c[None, :] * new_alpha_r[:, None] * new_binary * mask
        )

    return sum_order_alternating


def amp_blend(current, proposed, gradient, mode=1, beta=0.0):
    """Accept only parameter changes with a positive directional derivative."""
    if mode != 1:
        raise ValueError("Only first-order filtering is used in the ablation")
    delta = proposed - current
    keep = ((gradient * delta) > 0).to(proposed.dtype)
    return proposed * keep + current * (1 - keep)


@torch.no_grad()
def high_order_residual_alternating_order2_rc_nomean_AMP(
    x,
    mask,
    order=2,
    iter=15,
    XX_FP=None,
    hessian_cos=None,
    amp_mode=1,
    amp_beta=0.0,
    amp_projection=None,
    X=None,
    X_FP=None,
    amp_geometry="projected_dot",
    whiten_rcond=1e-06,
):
    """Filter alternating updates with the whitened alignment gradient."""
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone() * mask
    global index
    index += 1
    binary_list = []
    alpha_list_r = []
    alpha_list_c = []
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        scale_tensor_all_r = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all_r = torch.where(
            torch.isnan(scale_tensor_all_r),
            torch.zeros_like(scale_tensor_all_r),
            scale_tensor_all_r,
        )
        alpha_list_r.append(scale_tensor_all_r.clone())
        scale_tensor_all_c = torch.nanmean(
            torch.abs(masked_x_tensor / scale_tensor_all_r[:, None]), dim=0
        )
        scale_tensor_all_c = torch.where(
            torch.isnan(scale_tensor_all_c),
            torch.zeros_like(scale_tensor_all_c),
            scale_tensor_all_c,
        )
        alpha_list_c.append(scale_tensor_all_c.clone())
        binary = torch.sign(masked_x_tensor)
        binary_list.append(binary.clone())
        binary *= scale_tensor_all_r[:, None]
        binary *= scale_tensor_all_c[None, :]
        sum_order = sum_order + binary * mask
    sum_order_alternating = sum_order.clone()
    whitened_cache = _maybe_whitened_dot_cache(
        amp_geometry, amp_projection, X, X_FP, new_matrix, whiten_rcond
    )
    amp_grad_w, amp_mode = _prepare_projected_dot_amp(
        amp_projection,
        amp_mode,
        X,
        X_FP,
        new_matrix,
        amp_geometry=amp_geometry,
        whiten_rcond=whiten_rcond,
        quant_weight=_current_quant_weight_order2(
            0, alpha_list_r, binary_list, alpha_list_c, mask
        ),
        whitened_cache=whitened_cache,
    )
    use_amp = amp_grad_w is not None or (XX_FP is not None and int(amp_mode) != 0)
    for k in range(iter):
        if amp_geometry == "whitened_dot" and amp_projection is not None:
            amp_grad_w, amp_mode = _prepare_projected_dot_amp(
                amp_projection,
                amp_mode,
                X,
                X_FP,
                new_matrix,
                amp_geometry=amp_geometry,
                whiten_rcond=whiten_rcond,
                quant_weight=_current_quant_weight_order2(
                    0, alpha_list_r, binary_list, alpha_list_c, mask
                ),
                whitened_cache=whitened_cache,
            )
        W_tilde = (
            new_matrix
            - alpha_list_c[1][None, :]
            * alpha_list_r[1][:, None]
            * binary_list[1]
            * mask
        )
        alpha_c_B = alpha_list_c[0][None, :] * binary_list[0] * mask
        temp_r = torch.sum(alpha_c_B * W_tilde, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-08
        )
        if use_amp:
            gradient_r = gradient_sign_projected_dot_alpha_r(
                amp_grad_w, binary_list[0], alpha_list_r[0], alpha_list_c[0], mask
            )
            alpha_list_r[0] = amp_blend(
                alpha_list_r[0], temp_r, gradient_r, amp_mode, beta=amp_beta
            )
        else:
            alpha_list_r[0] = temp_r
        alpha_r_B = alpha_list_r[0][:, None] * binary_list[0] * mask
        temp_c = torch.sum(alpha_r_B * W_tilde, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-08
        )
        if use_amp:
            gradient_c = gradient_sign_projected_dot_alpha_c(
                amp_grad_w, binary_list[0], alpha_list_r[0], alpha_list_c[0], mask
            )
            alpha_list_c[0] = amp_blend(
                alpha_list_c[0], temp_c, gradient_c, amp_mode, beta=amp_beta
            )
        else:
            alpha_list_c[0] = temp_c
        W_tilde = (
            new_matrix
            - alpha_list_c[0][None, :]
            * alpha_list_r[0][:, None]
            * binary_list[0]
            * mask
        )
        alpha_c_B = alpha_list_c[1][None, :] * binary_list[1] * mask
        temp_r = torch.sum(alpha_c_B * W_tilde, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-08
        )
        if use_amp:
            gradient_r = gradient_sign_projected_dot_alpha_r(
                amp_grad_w, binary_list[1], alpha_list_r[1], alpha_list_c[1], mask
            )
            alpha_list_r[1] = amp_blend(
                alpha_list_r[1], temp_r, gradient_r, amp_mode, beta=amp_beta
            )
        else:
            alpha_list_r[1] = temp_r
        alpha_r_B = alpha_list_r[1][:, None] * binary_list[1] * mask
        temp_c = torch.sum(alpha_r_B * W_tilde, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-08
        )
        if use_amp:
            gradient_c = gradient_sign_projected_dot_alpha_c(
                amp_grad_w, binary_list[1], alpha_list_r[1], alpha_list_c[1], mask
            )
            alpha_list_c[1] = amp_blend(
                alpha_list_c[1], temp_c, gradient_c, amp_mode, beta=amp_beta
            )
        else:
            alpha_list_c[1] = temp_c
        new_matrix_expanded = new_matrix.unsqueeze(-1)
        comb0 = alpha_list_r[0].reshape(-1, 1) @ alpha_list_c[0].reshape(1, -1)
        comb1 = alpha_list_r[1].reshape(-1, 1) @ alpha_list_c[1].reshape(1, -1)
        v = torch.stack(
            [-comb0 - comb1, -comb0 + comb1, comb0 - comb1, comb0 + comb1], dim=2
        )
        min_indices = torch.argmin(torch.abs(new_matrix_expanded - v), dim=-1)
        proposed_0 = torch.ones_like(min_indices, dtype=binary_list[0].dtype)
        proposed_0[(min_indices == 0) | (min_indices == 1)] = -1
        proposed_1 = torch.ones_like(min_indices, dtype=binary_list[1].dtype)
        proposed_1[(min_indices == 0) | (min_indices == 2)] = -1
        if use_amp:
            gradient_B0 = gradient_sign_projected_dot_B(
                amp_grad_w, binary_list[0], alpha_list_r[0], alpha_list_c[0], mask
            )
            gradient_B1 = gradient_sign_projected_dot_B(
                amp_grad_w, binary_list[1], alpha_list_r[1], alpha_list_c[1], mask
            )
            binary_list[0] = amp_blend(
                binary_list[0], proposed_0, gradient_B0, amp_mode, beta=amp_beta
            )
            binary_list[1] = amp_blend(
                binary_list[1], proposed_1, gradient_B1, amp_mode, beta=amp_beta
            )
        else:
            binary_list[0] = proposed_0
            binary_list[1] = proposed_1
        sum_order_alternating = (
            alpha_list_c[0][None, :] * alpha_list_r[0][:, None] * binary_list[0]
            + alpha_list_c[1][None, :] * alpha_list_r[1][:, None] * binary_list[1]
        ) * mask
        _log_amp_geometry_metrics(
            f"arb-rc order2 AMP iter {k + 1}/{iter}",
            X,
            X_FP,
            sum_order_alternating,
            new_matrix,
            amp_projection,
            amp_geometry=amp_geometry,
            whiten_rcond=whiten_rcond,
            whitened_cache=whitened_cache,
        )
    return sum_order_alternating


@torch.no_grad()
def high_order_residual_alternating_order1_rc_nomean_AMP(
    x,
    mask,
    order=1,
    iter=15,
    XX_FP=None,
    hessian_cos=None,
    amp_mode=1,
    amp_beta=0.0,
    amp_projection=None,
    X=None,
    X_FP=None,
    amp_geometry="projected_dot",
    whiten_rcond=1e-06,
):
    """Filter alternating updates with the whitened alignment gradient."""
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone() * mask
    global index
    index += 1
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(
            mask, residual, torch.tensor(float("nan"), device=x.device, dtype=x.dtype)
        )
        scale_tensor_all_r = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all_r = torch.where(
            torch.isnan(scale_tensor_all_r),
            torch.zeros_like(scale_tensor_all_r),
            scale_tensor_all_r,
        )
        scale_tensor_all_c = torch.nanmean(
            torch.abs(masked_x_tensor / scale_tensor_all_r[:, None]), dim=0
        )
        scale_tensor_all_c = torch.where(
            torch.isnan(scale_tensor_all_c),
            torch.zeros_like(scale_tensor_all_c),
            scale_tensor_all_c,
        )
        binary = torch.sign(masked_x_tensor)
        new_binary = binary.clone()
        binary *= scale_tensor_all_r[:, None]
        binary *= scale_tensor_all_c[None, :]
        sum_order = sum_order + binary * mask
    sum_order_alternating = sum_order.clone()
    new_alpha_r = scale_tensor_all_r.clone()
    new_alpha_c = scale_tensor_all_c.clone()
    whitened_cache = _maybe_whitened_dot_cache(
        amp_geometry, amp_projection, X, X_FP, new_matrix, whiten_rcond
    )
    amp_grad_w, amp_mode = _prepare_projected_dot_amp(
        amp_projection,
        amp_mode,
        X,
        X_FP,
        new_matrix,
        amp_geometry=amp_geometry,
        whiten_rcond=whiten_rcond,
        quant_weight=_current_quant_weight_order1(
            0, new_alpha_r, new_binary, new_alpha_c, mask
        ),
        whitened_cache=whitened_cache,
    )
    use_amp = amp_grad_w is not None or (XX_FP is not None and int(amp_mode) != 0)
    for k in range(iter):
        if amp_geometry == "whitened_dot" and amp_projection is not None:
            amp_grad_w, amp_mode = _prepare_projected_dot_amp(
                amp_projection,
                amp_mode,
                X,
                X_FP,
                new_matrix,
                amp_geometry=amp_geometry,
                whiten_rcond=whiten_rcond,
                quant_weight=_current_quant_weight_order1(
                    0, new_alpha_r, new_binary, new_alpha_c, mask
                ),
                whitened_cache=whitened_cache,
            )
        alpha_c_B = new_alpha_c[None, :] * new_binary * mask
        temp_r = torch.sum(alpha_c_B * new_matrix, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-08
        )
        if use_amp:
            gradient_r = gradient_sign_projected_dot_alpha_r(
                amp_grad_w, new_binary, new_alpha_r, new_alpha_c, mask
            )
            new_alpha_r = amp_blend(
                new_alpha_r, temp_r, gradient_r, amp_mode, beta=amp_beta
            )
        else:
            new_alpha_r = temp_r
        alpha_r_B = new_alpha_r[:, None] * new_binary * mask
        temp_c = torch.sum(alpha_r_B * new_matrix, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-08
        )
        if use_amp:
            gradient_c = gradient_sign_projected_dot_alpha_c(
                amp_grad_w, new_binary, new_alpha_r, new_alpha_c, mask
            )
            new_alpha_c = amp_blend(
                new_alpha_c, temp_c, gradient_c, amp_mode, beta=amp_beta
            )
        else:
            new_alpha_c = temp_c
        sum_order_alternating = (
            new_alpha_c[None, :] * new_alpha_r[:, None] * new_binary * mask
        )
        _log_amp_geometry_metrics(
            f"arb-rc order1 AMP iter {k + 1}/{iter}",
            X,
            X_FP,
            sum_order_alternating,
            new_matrix,
            amp_projection,
            amp_geometry=amp_geometry,
            whiten_rcond=whiten_rcond,
            whitened_cache=whitened_cache,
        )
    return sum_order_alternating


@torch.no_grad()
def gradient_sign_projected_dot_alpha_r(grad_w, binary, alpha_r, alpha_c, mask):
    """Factorize ``dL/dW`` into row-scale ascent for projected sum-of-dots."""
    return torch.diag(grad_w * mask @ (binary * alpha_c[None, :]).T)


@torch.no_grad()
def gradient_sign_projected_dot_alpha_c(grad_w, binary, alpha_r, alpha_c, mask):
    """Factorize ``dL/dW`` into column-scale ascent for projected sum-of-dots."""
    return torch.diag((alpha_r[:, None] * binary).T @ (grad_w * mask))


@torch.no_grad()
def gradient_sign_projected_dot_B(grad_w, binary, alpha_r, alpha_c, mask):
    """Factorize ``dL/dW`` into binary ascent for projected sum-of-dots."""
    return alpha_r[:, None] * (grad_w * mask) * alpha_c[None, :]


def _prepare_projected_dot_amp(
    amp_projection,
    amp_mode,
    X,
    X_FP,
    reference_weight,
    amp_geometry="projected_dot",
    whiten_rcond=1e-06,
    quant_weight=None,
    whitened_cache=None,
):
    """Build ``dL/dW`` for projected/white-mask AMP; force first-order mode.

    ``whitened_dot`` (white mask) uses frozen ``C_Q`` from ``quant_weight``
    and ``C_fp`` from ``reference_weight``.  Call again each outer ALS
    iteration with the updated quant weight to refresh ``C_Q``.

    Pass a ``whitened_cache`` from ``prepare_whitened_dot_cache`` to avoid
    rebuilding ``Xc.T Xc`` / ``Zc.T Xc`` / ``R_fp`` every iteration.
    """
    if amp_projection is None:
        return (None, amp_mode)
    if X is None or X_FP is None:
        raise ValueError("projected-dot AMP requires X and X_FP activations")
    if amp_mode in (5, 6):
        amp_mode = 1
    if whitened_cache is None:
        whitened_cache = prepare_whitened_dot_cache(
            X, X_FP, reference_weight, amp_projection, rcond=whiten_rcond
        )
    w_q = reference_weight if quant_weight is None else quant_weight
    grad_w, _ = whitened_dot_metrics_from_cache(whitened_cache, w_q)
    return (grad_w, amp_mode)


@torch.no_grad()
def _log_amp_geometry_metrics(
    tag,
    X,
    X_FP,
    quant_weight,
    reference_weight,
    amp_projection,
    amp_geometry="projected_dot",
    whiten_rcond=1e-06,
    whitened_cache=None,
):
    """Print intended mask objective + full MSE (and skip if no projection)."""
    if amp_projection is None or X is None or X_FP is None:
        return
    if whitened_cache is None:
        whitened_cache = prepare_whitened_dot_cache(
            X, X_FP, reference_weight, amp_projection, rcond=whiten_rcond
        )
    _, intended = whitened_dot_metrics_from_cache(whitened_cache, quant_weight)
    full = centered_full_mse_from_grams(
        whitened_cache["gx"],
        whitened_cache["gz"],
        whitened_cache["zx"],
        quant_weight,
        reference_weight,
    )
    name = "white_mask_L"
    print(f"{tag} {name}={float(intended):.6g} full_mse={float(full):.6g}")


def _maybe_whitened_dot_cache(
    amp_geometry, amp_projection, X, X_FP, reference_weight, whiten_rcond
):
    if (
        amp_geometry != "whitened_dot"
        or amp_projection is None
        or X is None
        or (X_FP is None)
    ):
        return None
    return prepare_whitened_dot_cache(
        X, X_FP, reference_weight, amp_projection, rcond=whiten_rcond
    )


def _current_quant_weight_order1(curr_weight, alpha_r, binary, alpha_c, mask):
    component = alpha_r[:, None] * binary * mask * alpha_c[None, :]
    if torch.is_tensor(curr_weight):
        return curr_weight.float() + component.float()
    return component.float()


def _current_quant_weight_order2(curr_weight, alpha_rs, binaries, alpha_cs, mask):
    component = (
        alpha_rs[0][:, None] * binaries[0] * mask * alpha_cs[0][None, :]
        + alpha_rs[1][:, None] * binaries[1] * mask * alpha_cs[1][None, :]
    )
    if torch.is_tensor(curr_weight):
        return curr_weight.float() + component.float()
    return component.float()


@torch.no_grad()
def high_order_residual_alternating_order1(x, mask, order=2, iter=15):
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all = torch.where(
            torch.isnan(scale_tensor_all),
            torch.zeros_like(scale_tensor_all),
            scale_tensor_all,
        )
        binary = torch.sign(masked_x_tensor)
        new_binary = binary.clone()
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask
    refine_mean = mean_tensor_all.clone()
    sum_order_alternating = sum_order.clone()
    for k in range(iter):
        residual = new_matrix - sum_order_alternating
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        refine_mean += mean_tensor_all.clone()
        new_alpha = (
            1.0
            / (torch.sum(new_binary * mask * new_binary * mask, dim=1) + 1e-08)
            * torch.sum(
                new_binary * mask * (new_matrix - refine_mean[:, None] * mask), dim=1
            )
        )
        new_binary = torch.sign(new_matrix - refine_mean[:, None] * mask)
        sum_order_alternating = (
            torch.zeros_like(x)
            + (new_alpha[:, None] * new_binary + refine_mean[:, None]) * mask
        )
    return sum_order_alternating


@torch.no_grad()
def high_order_residual_alternating_mean(x, mask, order=2, num_iters=15):
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    binary_list = []
    alpha_list = []
    refine_mean = torch.zeros(x.shape[0], device=x.device)
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        refine_mean += mean_tensor_all.clone()
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all = torch.where(
            torch.isnan(scale_tensor_all),
            torch.zeros_like(scale_tensor_all),
            scale_tensor_all,
        )
        alpha_list.append(scale_tensor_all.clone())
        binary = torch.sign(masked_x_tensor)
        binary_list.append(binary.clone())
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask
    new_matrix = x.clone() * mask
    sum_order_alternating = sum_order.clone()
    for k in range(num_iters):
        residual = new_matrix - sum_order_alternating
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        refine_mean += mean_tensor_all.clone()
        alpha_list[0] = (
            1.0
            / (torch.sum(binary_list[0] * mask * binary_list[0] * mask, dim=1) + 1e-08)
            * torch.sum(
                binary_list[0]
                * mask
                * (
                    new_matrix
                    - refine_mean[:, None] * mask
                    - alpha_list[1][:, None] * binary_list[1] * mask
                ),
                dim=1,
            )
        )
        alpha_list[1] = (
            1.0
            / (torch.sum(binary_list[1] * mask * binary_list[1] * mask, dim=1) + 1e-08)
            * torch.sum(
                binary_list[1]
                * mask
                * (
                    new_matrix
                    - refine_mean[:, None] * mask
                    - alpha_list[0][:, None] * binary_list[0] * mask
                ),
                dim=1,
            )
        )
        new_matrix_expanded = (new_matrix - refine_mean[:, None] * mask).unsqueeze(-1)
        v = torch.stack(
            [
                -alpha_list[0] - alpha_list[1],
                -alpha_list[0] + alpha_list[1],
                alpha_list[0] - alpha_list[1],
                alpha_list[0] + alpha_list[1],
            ],
            dim=1,
        ).unsqueeze(1)
        min_indices = torch.argmin(torch.abs(new_matrix_expanded - v), dim=-1)
        binary_list[0] = torch.ones_like(min_indices)
        binary_list[0][(min_indices == 0) | (min_indices == 1)] = -1
        binary_list[1] = torch.ones_like(min_indices)
        binary_list[1][(min_indices == 0) | (min_indices == 2)] = -1
        sum_order_alternating = (
            torch.zeros_like(x)
            + (
                alpha_list[0][:, None] * binary_list[0]
                + alpha_list[1][:, None] * binary_list[1]
                + refine_mean[:, None]
            )
            * mask
        )
    return sum_order_alternating


@torch.no_grad()
def high_order_residual_alternating_order1_x(
    x, mask, order=2, S=None, iter=15, iter2=15
):
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all = torch.where(
            torch.isnan(scale_tensor_all),
            torch.zeros_like(scale_tensor_all),
            scale_tensor_all,
        )
        binary = torch.sign(masked_x_tensor)
        new_binary = binary.clone()
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask
    refine_mean = mean_tensor_all.clone()
    sum_order_alternating = sum_order.clone()
    new_alpha = scale_tensor_all.clone()
    for k in range(iter):
        residual = new_matrix - sum_order_alternating
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        refine_mean += mean_tensor_all.clone()
        new_alpha = (
            1.0
            / (torch.sum(new_binary * mask * new_binary * mask, dim=1) + 1e-08)
            * torch.sum(
                new_binary * mask * (new_matrix - refine_mean[:, None] * mask), dim=1
            )
        )
        new_binary = torch.sign(new_matrix - refine_mean[:, None] * mask)
        sum_order_alternating = (
            torch.zeros_like(x)
            + (new_alpha[:, None] * new_binary + refine_mean[:, None]) * mask
        )
    MM = mask[:, :, None] * mask[:, None, :]
    refine_mean_den = torch.sum(S * MM, dim=(1, 2), dtype=torch.float32) + 1e-10
    masked_B = new_binary * mask
    new_alpha_den = (
        torch.sum(S * masked_B[:, :, None] * masked_B[:, None, :], dim=(1, 2)) + 1e-10
    )
    for kk in range(iter2):
        refine_mean = (
            torch.sum(
                S
                * (new_matrix - new_alpha[:, None] * new_binary * mask)[:, :, None]
                * MM,
                dim=(1, 2),
            )
            / refine_mean_den
        )
        new_alpha = (
            torch.sum(
                S
                * masked_B[:, :, None]
                * (new_matrix - refine_mean[:, None] * mask)[:, None, :],
                dim=(1, 2),
            )
            / new_alpha_den
        )
    sum_order_alternating = (
        torch.zeros_like(x)
        + (new_alpha[:, None] * new_binary + refine_mean[:, None]) * mask
    )
    return sum_order_alternating


@torch.no_grad()
def high_order_residual_alternating_mean_x(
    x, mask, order=2, S=None, num_iters=15, iter2=15
):
    sum_order = torch.zeros_like(x)
    new_matrix = x.clone()
    new_matrix = new_matrix * mask
    global index
    index += 1
    binary_list = []
    alpha_list = []
    refine_mean = torch.zeros(x.shape[0], device=x.device)
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        refine_mean += mean_tensor_all.clone()
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all = torch.where(
            torch.isnan(scale_tensor_all),
            torch.zeros_like(scale_tensor_all),
            scale_tensor_all,
        )
        alpha_list.append(scale_tensor_all.clone())
        binary = torch.sign(masked_x_tensor)
        binary_list.append(binary.clone())
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask
    new_matrix = x.clone() * mask
    sum_order_alternating = sum_order.clone()
    for k in range(num_iters):
        residual = new_matrix - sum_order_alternating
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float("nan")))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        refine_mean += mean_tensor_all.clone()
        alpha_list[0] = (
            1.0
            / (torch.sum(binary_list[0] * mask * binary_list[0] * mask, dim=1) + 1e-08)
            * torch.sum(
                binary_list[0]
                * mask
                * (
                    new_matrix
                    - refine_mean[:, None] * mask
                    - alpha_list[1][:, None] * binary_list[1] * mask
                ),
                dim=1,
            )
        )
        alpha_list[1] = (
            1.0
            / (torch.sum(binary_list[1] * mask * binary_list[1] * mask, dim=1) + 1e-08)
            * torch.sum(
                binary_list[1]
                * mask
                * (
                    new_matrix
                    - refine_mean[:, None] * mask
                    - alpha_list[0][:, None] * binary_list[0] * mask
                ),
                dim=1,
            )
        )
        new_matrix_expanded = (new_matrix - refine_mean[:, None] * mask).unsqueeze(-1)
        v = torch.stack(
            [
                -alpha_list[0] - alpha_list[1],
                -alpha_list[0] + alpha_list[1],
                alpha_list[0] - alpha_list[1],
                alpha_list[0] + alpha_list[1],
            ],
            dim=1,
        ).unsqueeze(1)
        min_indices = torch.argmin(torch.abs(new_matrix_expanded - v), dim=-1)
        binary_list[0] = torch.ones_like(min_indices)
        binary_list[0][(min_indices == 0) | (min_indices == 1)] = -1
        binary_list[1] = torch.ones_like(min_indices)
        binary_list[1][(min_indices == 0) | (min_indices == 2)] = -1
        sum_order_alternating = (
            torch.zeros_like(x)
            + (
                alpha_list[0][:, None] * binary_list[0]
                + alpha_list[1][:, None] * binary_list[1]
                + refine_mean[:, None]
            )
            * mask
        )
    MM = mask[:, :, None] * mask[:, None, :]
    refine_mean_den = torch.sum(S * MM, dim=(1, 2)) + 1e-10
    masked_B0 = binary_list[0] * mask
    new_alpha0_den = (
        torch.sum(S * masked_B0[:, :, None] * masked_B0[:, None, :], dim=(1, 2)) + 1e-10
    )
    masked_B1 = binary_list[1] * mask
    new_alpha1_den = (
        torch.sum(S * masked_B1[:, :, None] * masked_B1[:, None, :], dim=(1, 2)) + 1e-10
    )
    for kk in range(iter2):
        refine_mean = (
            torch.sum(
                S
                * (
                    new_matrix
                    - (
                        alpha_list[0][:, None] * binary_list[0]
                        + alpha_list[1][:, None] * binary_list[1]
                    )
                    * mask
                )[:, :, None]
                * MM,
                dim=(1, 2),
            )
            / refine_mean_den
        )
        masked_W_mu = new_matrix - refine_mean[:, None] * mask
        alpha_list[0] = (
            torch.sum(
                S
                * masked_B0[:, :, None]
                * (
                    masked_W_mu[:, None, :]
                    - (alpha_list[1][:, None] * masked_B1)[:, None, :]
                ),
                dim=(1, 2),
            )
            / new_alpha0_den
        )
        alpha_list[1] = (
            torch.sum(
                S
                * masked_B1[:, :, None]
                * (
                    masked_W_mu[:, None, :]
                    - (alpha_list[0][:, None] * masked_B0)[:, None, :]
                ),
                dim=(1, 2),
            )
            / new_alpha1_den
        )
    sum_order_alternating = (
        torch.zeros_like(x)
        + (
            alpha_list[0][:, None] * binary_list[0]
            + alpha_list[1][:, None] * binary_list[1]
            + refine_mean[:, None]
        )
        * mask
    )
    return sum_order_alternating


class Binarization(nn.Module):
    def __init__(self, weight, method="arb-rc", groupsize=-1, iterations=15):
        super().__init__()
        oc, ic = weight.shape
        if groupsize == -1:
            groupsize = ic
        self.groupsize = groupsize
        self.n_groups = math.ceil(ic / groupsize)
        self.method = method
        self.iterations = iterations

    def quantize(
        self,
        w,
        mask,
        order=2,
        curr_mask=None,
        curr_weight=None,
        using_AMP=0,
        XX_FP=None,
        hessian_cos=None,
        X=None,
        X_FP=None,
        amp_beta=0.0,
        S=None,
    ):
        if not mask.any():
            # Independent mask scoring can legitimately find no positive
            # salient-column swaps. Keep empty groups finite and transparent.
            self.last_rc_factors = None
            return torch.zeros_like(w), curr_mask, curr_weight
        backup_weight = w.clone()
        return_mask, return_weight = None, None
        if self.method == "arb-x":
            # ARB-X refines the weight-space fit with the activation Gram matrix S.
            if order == 2:
                w = high_order_residual_alternating_mean_x(
                    w,
                    mask,
                    order=order,
                    S=S,
                    num_iters=self.iterations,
                    iter2=self.iterations,
                )
            else:
                w = high_order_residual_alternating_order1_x(
                    w,
                    mask,
                    order=order,
                    S=S,
                    iter=self.iterations,
                    iter2=self.iterations,
                )
        elif using_AMP:
            amp_mode = int(using_AMP)
            if X is None or X_FP is None:
                raise ValueError("our-x-whiten-mask-all arb-rc AMP requires X and X_FP")
            amp_projection = fixed_projection(
                w.shape[0],
                self.our_x_projected_projections,
                seed=int(self.our_x_projected_seed),
                device=w.device,
                dtype=torch.float32,
            )
            amp_geometry = "whitened_dot"
            amp_kwargs = dict(
                order=order,
                XX_FP=XX_FP,
                hessian_cos=hessian_cos,
                amp_mode=amp_mode,
                iter=self.iterations,
                amp_beta=amp_beta,
                amp_projection=amp_projection,
                X=X,
                X_FP=X_FP,
                amp_geometry=amp_geometry,
                whiten_rcond=getattr(self, "whiten_rcond", 1e-6),
            )
            if order == 2:
                w = high_order_residual_alternating_order2_rc_nomean_AMP(
                    w,
                    mask,
                    **amp_kwargs,
                )
            else:
                w = high_order_residual_alternating_order1_rc_nomean_AMP(
                    w,
                    mask,
                    **amp_kwargs,
                )
        elif order == 2:
            w = high_order_residual_alternating_order2_rc_nomean(
                w, mask, order=order, iter=self.iterations
            )
        else:
            w = high_order_residual_alternating_order1_rc_nomean(
                w, mask, order=order, iter=self.iterations
            )

        return w, return_mask, return_weight
