import torch


def covariance_inverse_sqrt(values, rcond=1e-06, eps=1e-08):
    """Return regularized symmetric ``Cov^{-1/2}`` of token rows."""
    mean = values.mean(0, keepdim=True)
    centered = values - mean
    covariance = centered.T @ centered / max(values.shape[0], 1)
    return _symmetric_inverse_sqrt(covariance, rcond=rcond, eps=eps)


def _symmetric_inverse_sqrt(matrix, rcond=1e-06, eps=1e-08):
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    floor = eigenvalues.max().clamp_min(eps) * max(float(rcond), eps)
    return (
        eigenvectors @ torch.diag(eigenvalues.clamp_min(floor).rsqrt()) @ eigenvectors.T
    )


def whitening_factor_from_gram(
    activation_gram, weight, projection, num_tokens, rcond=1e-06, eps=1e-08
):
    """Same ``R`` using precomputed ``G = Xc.T @ Xc`` (avoids ``Xc @ W.T``).

    ``C = (W.T P).T G (W.T P) / N`` with ``N = num_tokens``.
    """
    wp = weight.T @ projection
    covariance = wp.T @ activation_gram @ wp / max(int(num_tokens), 1)
    return projection @ _symmetric_inverse_sqrt(covariance, rcond=rcond, eps=eps)


def prepare_whitened_dot_cache(
    quant_inputs, fp_inputs, reference_weight, projection, rcond=1e-06
):
    """Precompute activation grams and frozen ``R_fp`` for white-mask AMP."""
    if quant_inputs.ndim != 2 or fp_inputs.ndim != 2:
        raise ValueError("whitened mask expects 2-D flattened activations")
    if quant_inputs.shape != fp_inputs.shape:
        raise ValueError("X and X_FP must have the same shape")
    work_dtype = torch.float32
    device = reference_weight.device
    x = quant_inputs.to(device=device, dtype=work_dtype)
    z = fp_inputs.to(device=device, dtype=work_dtype)
    w_fp = reference_weight.to(dtype=work_dtype)
    p = projection.to(device=device, dtype=work_dtype)
    if x.shape[1] != w_fp.shape[1]:
        raise ValueError("activation width must match the weight input width")
    if p.shape[0] != w_fp.shape[0]:
        raise ValueError("projection rows must match the weight output width")
    x = x - x.mean(dim=0, keepdim=True)
    z = z - z.mean(dim=0, keepdim=True)
    num_tokens = x.shape[0]
    gx = x.T @ x
    gz = z.T @ z
    zx = z.T @ x
    r_fp = whitening_factor_from_gram(gz, w_fp, p, num_tokens, rcond=rcond)
    return {
        "gx": gx,
        "gz": gz,
        "zx": zx,
        "num_tokens": num_tokens,
        "w_fp": w_fp,
        "p": p,
        "r_fp": r_fp,
        "rcond": float(rcond),
    }


def centered_full_mse_from_grams(gx, gz, zx, quant_weight, reference_weight):
    """``||Xc Q.T - Zc W_fp.T||_F^2`` from precomputed activation grams."""
    q = quant_weight.to(dtype=torch.float32)
    w = reference_weight.to(device=q.device, dtype=torch.float32)
    gx = gx.to(device=q.device, dtype=torch.float32)
    gz = gz.to(device=q.device, dtype=torch.float32)
    zx = zx.to(device=q.device, dtype=torch.float32)
    return (q * (q @ gx)).sum() + (w * (w @ gz)).sum() - 2.0 * (q * (w @ zx)).sum()


def whitened_dot_metrics_from_cache(cache, quant_weight):
    """Return ``(dL/dWq, L)`` using cached grams / frozen ``R_fp``."""
    w_q = quant_weight.to(device=cache["w_fp"].device, dtype=torch.float32)
    if w_q.shape != cache["w_fp"].shape:
        raise ValueError("quant_weight must match reference_weight shape")
    r_q = whitening_factor_from_gram(
        cache["gx"], w_q, cache["p"], cache["num_tokens"], rcond=cache["rcond"]
    )
    grad_w = r_q @ cache["r_fp"].T @ cache["w_fp"] @ cache["zx"]
    loss = (w_q * grad_w).sum()
    return (grad_w, loss)


def whitened_dot_sum_from_outputs(quant_output, fp_output, projection, rcond=1e-06):
    """Same ``L`` from layer outputs ``Y = X W.T`` (centered, projected, whitened)."""
    work_dtype = torch.float32
    y_q = quant_output.reshape(-1, quant_output.shape[-1]).to(dtype=work_dtype)
    y_fp = fp_output.reshape(-1, fp_output.shape[-1]).to(
        device=y_q.device, dtype=work_dtype
    )
    p = projection.to(device=y_q.device, dtype=work_dtype)
    y_q = y_q - y_q.mean(dim=0, keepdim=True)
    y_fp = y_fp - y_fp.mean(dim=0, keepdim=True)
    scores_q = y_q @ p
    scores_fp = y_fp @ p
    f_q = covariance_inverse_sqrt(scores_q, rcond=rcond)
    f_fp = covariance_inverse_sqrt(scores_fp, rcond=rcond)
    return (scores_q @ f_q * (scores_fp @ f_fp)).sum()
