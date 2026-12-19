import torch


def fixed_projection(output_dim, num_projections, *, seed, device, dtype):
    """Return a deterministic orthonormal ``[output, projection]`` matrix.

    A non-positive projection count, or one at least as large as the output
    dimension, selects the identity.  This also provides the exact ``P = I``
    reference case used by the tests.
    """
    if num_projections <= 0 or num_projections >= output_dim:
        return torch.eye(output_dim, device=device, dtype=dtype)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (
        torch.randint(
            0, 2, (output_dim, num_projections), generator=generator, dtype=torch.int8
        )
        .to(device=device, dtype=dtype)
        .mul_(2)
        .sub_(1)
    )
    return torch.linalg.qr(signs, mode="reduced")[0]


def centered_projected_alignment(quant_output, fp_output, projection, eps=1e-12):
    """MSE and mean cosine of mean-0 projected token scores.

    For each projection column ``p_k`` the token scores are
    ``v = (Y - mean_tokens(Y)) @ p_k``.  MSE is ``||V_q - V_fp||_F^2``.
    Cosine is the average over ``k`` of
    ``<v_q_k, v_fp_k> / (||v_q_k|| ||v_fp_k||)``.
    """
    y_q = quant_output.reshape(-1, quant_output.shape[-1]).to(dtype=torch.float32)
    y_fp = fp_output.reshape(-1, fp_output.shape[-1]).to(
        device=y_q.device, dtype=torch.float32
    )
    if y_q.shape != y_fp.shape:
        raise ValueError("quantized and FP outputs must have the same shape")
    projection = projection.to(device=y_q.device, dtype=y_q.dtype)
    quant_scores = (y_q - y_q.mean(dim=0, keepdim=True)) @ projection
    fp_scores = (y_fp - y_fp.mean(dim=0, keepdim=True)) @ projection
    mse = (quant_scores - fp_scores).square().sum()
    cosine = (quant_scores * fp_scores).sum(dim=0) / (
        quant_scores.norm(dim=0) * fp_scores.norm(dim=0)
    ).clamp_min(eps)
    return (mse, cosine.mean())
