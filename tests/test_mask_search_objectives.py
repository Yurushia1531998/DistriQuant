import pytest
import torch
import torch.nn.functional as F
from unittest.mock import patch
import utils.autosearch_arb as autosearch_arb
from utils.autosearch_arb import (
    error_computing_mask_search,
    prepare_mask_search_error_context,
    select_salient_columns_by_independent_swap,
    set_mask_search_cfg,
)


def test_default_configuration_needs_no_activations():
    weight = torch.randn(5, 3)
    quantized = torch.randn(5, 3)
    set_mask_search_cfg(
        objective="none", weight_mse=1.0, output_mse=0.0, objective_weight=0.0
    )
    context = prepare_mask_search_error_context(weight)
    loss = error_computing_mask_search(weight, quantized, context)
    assert torch.equal(loss, torch.mean((weight - quantized) ** 2))


@pytest.mark.parametrize("objective", ["cba_mse_diag", "cba_mse_diag_all"])
def test_cba_mse_diag_matches_equation_9_with_diagonal_covariance(objective):
    torch.manual_seed(14)
    weight = torch.randn(7, 4)
    quantized = weight * 0.8 + 0.2
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.1
    rcond = 0.0001
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=2,
        whiten_rcond=rcond,
        seed=6,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    projection = context["projection"]
    yfp = fp_inputs.reshape(-1, 4) @ weight.T @ projection
    yq = quant_inputs.reshape(-1, 4) @ quantized.T @ projection

    def diagonal_whiten(values):
        variance, mean = torch.var_mean(values, dim=0, correction=0, keepdim=True)
        floor = variance.max().clamp_min(1e-08) * rcond
        return (values - mean) * variance.clamp_min(floor).rsqrt()

    expected = (diagonal_whiten(yq) - diagonal_whiten(yfp)).square().mean() / 2
    assert context["xq"].shape[0] == quant_inputs.numel() // 4
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize("objective", ["cba_mse_no_white", "cba_mse_no_white_all"])
def test_cba_mse_no_white_matches_centered_equation_9(objective):
    torch.manual_seed(15)
    weight = torch.randn(7, 4)
    quantized = weight * 0.8 + 0.2
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.1
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=2,
        seed=6,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    projection = context["projection"]
    yfp = fp_inputs.reshape(-1, 4) @ weight.T @ projection
    yq = quant_inputs.reshape(-1, 4) @ quantized.T @ projection
    zfp = yfp - yfp.mean(0, keepdim=True)
    zq = yq - yq.mean(0, keepdim=True)
    expected = (zq - zfp).square().mean() / 2
    assert context["xq"].shape[0] == quant_inputs.numel() // 4
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize("objective", ["cba_pearson", "cba_pearson_all"])
def test_cba_pearson_matches_columnwise_correlation(objective):
    torch.manual_seed(16)
    weight = torch.randn(7, 4)
    quantized = weight * 0.8 + 0.2
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.1
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=2,
        seed=6,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    projection = context["projection"]
    yfp = fp_inputs.reshape(-1, 4) @ weight.T @ projection
    yq = quant_inputs.reshape(-1, 4) @ quantized.T @ projection
    zfp = yfp - yfp.mean(0, keepdim=True)
    zq = yq - yq.mean(0, keepdim=True)
    expected = 1 - F.cosine_similarity(zq, zfp, dim=0).mean()
    assert context["xq"].shape[0] == quant_inputs.numel() // 4
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize("objective", ["cba_cosine", "cba_cosine_all"])
def test_cba_cosine_matches_centered_output_cosine(objective):
    torch.manual_seed(17)
    weight = torch.randn(7, 4)
    quantized = weight * 0.7 + 0.3
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.2
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=20,
        seed=6,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    projection = context["projection"]
    yfp = fp_inputs.reshape(-1, 4) @ weight.T @ projection
    yq = quant_inputs.reshape(-1, 4) @ quantized.T @ projection
    zfp = yfp - yfp.mean(0, keepdim=True)
    zq = yq - yq.mean(0, keepdim=True)
    expected = 1 - F.cosine_similarity(zq.flatten(), zfp.flatten(), dim=0)
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize(
    "objective",
    [
        "cba_mse_diag_no_project",
        "cba_mse_diag_no_project_all",
        "cba_mse_no_white_no_project",
        "cba_mse_no_white_no_project_all",
    ],
)
def test_cba_no_project_uses_full_output(objective):
    torch.manual_seed(18)
    weight = torch.randn(7, 4)
    quantized = weight * 0.8 + 0.1
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.1
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=20,
        seed=6,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    yfp = fp_inputs.reshape(-1, 4) @ weight.T
    yq = quant_inputs.reshape(-1, 4) @ quantized.T
    if "no_white" in objective:
        zfp = yfp - yfp.mean(0, keepdim=True)
        zq = yq - yq.mean(0, keepdim=True)
    else:
        zfp = autosearch_arb._diagonal_whiten(yfp, 1e-06)
        zq = autosearch_arb._diagonal_whiten(yq, 1e-06)
    expected = (zq - zfp).square().mean() / 2
    assert context["projection"] is None
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize(
    "objective",
    [
        "signed_surprisal_self",
        "signed_surprisal_self_cosine",
    ],
)
def test_signed_surprisal_matches_full_data_covariance_definition(objective):
    torch.manual_seed(17)
    weight = torch.randn(7, 4)
    quantized = weight * 0.7 - 0.1
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.2
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=2,
        whiten_rcond=0.0001,
        signed_power=1.5,
        seed=9,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    projection = context["projection"]
    yfp = fp_inputs.reshape(-1, 4) @ weight.T @ projection
    yq = quant_inputs.reshape(-1, 4) @ quantized.T @ projection

    def whiten(values):
        mean = values.mean(0, keepdim=True)
        centered = values - mean
        covariance = centered.T @ centered / values.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        floor = eigenvalues.max().clamp_min(1e-08) * 0.0001
        matrix = (
            eigenvectors
            @ torch.diag(eigenvalues.clamp_min(floor).rsqrt())
            @ eigenvectors.T
        )
        return (mean, matrix)

    fp_mean, fp_whitener = whiten(yfp)
    q_mean, q_whitener = whiten(yq)
    fp_z = ((yfp - fp_mean) @ fp_whitener).clamp(-5, 5)
    q_z = ((yq - q_mean) @ q_whitener).clamp(-5, 5)
    fp_signed = fp_z.sign() * fp_z.abs().pow(1.5)
    q_signed = q_z.sign() * q_z.abs().pow(1.5)
    if objective.endswith("_cosine"):
        expected = 1 - F.cosine_similarity(q_signed, fp_signed, dim=0, eps=1e-08).mean()
    else:
        expected = (
            q_signed - fp_signed
        ).square().sum() / fp_signed.square().sum().clamp_min(1e-08)
    assert context["xq"].shape[0] == quant_inputs.numel() // 4
    assert torch.allclose(actual, expected)


def test_signed_surprisal_can_enforce_max_tokens_without_changing_default():
    torch.manual_seed(29)
    weight = torch.randn(7, 4)
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.2
    common = dict(
        objective="signed_surprisal_self_cosine_all",
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=2,
        whiten_rcond=0.0001,
        signed_power=1.5,
        seed=9,
    )
    set_mask_search_cfg(**common, enforce_max_tokens=False)
    default_context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    assert default_context["xq"].shape[0] == 15
    set_mask_search_cfg(**common, enforce_max_tokens=True)
    limited_context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    assert limited_context["xq"].shape[0] == 2
    set_mask_search_cfg(enforce_max_tokens=False)


@pytest.mark.parametrize(
    "objective",
    [
        "signed_surprisal_self_cosine_no_white",
        "signed_surprisal_self_cosine_all_no_white",
        "signed_surprisal_self_cosine_no_white_all",
    ],
)
def test_signed_surprisal_no_white_uses_per_dim_standardize(objective):
    torch.manual_seed(19)
    weight = torch.randn(7, 4)
    quantized = weight * 0.7 - 0.1
    quant_inputs = torch.randn(3, 5, 4)
    fp_inputs = quant_inputs + 0.2
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=3,
        max_tokens=2,
        signed_power=1.5,
        seed=9,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    projection = context["projection"]
    yfp = fp_inputs.reshape(-1, 4) @ weight.T @ projection
    yq = quant_inputs.reshape(-1, 4) @ quantized.T @ projection

    def standardize(values):
        variance, mean = torch.var_mean(values, dim=0, correction=0, keepdim=True)
        return (values - mean) * torch.rsqrt(variance + 1e-08)

    def signed_power(values, power=1.5):
        values = values.clamp(-5, 5)
        return values.sign() * values.abs().pow(power)

    fp_signed = signed_power(standardize(yfp))
    q_signed = signed_power(standardize(yq))
    expected = 1 - F.cosine_similarity(q_signed, fp_signed, dim=0, eps=1e-08).mean()
    assert "fp_whitener" not in context
    assert context["xq"].shape[0] == quant_inputs.numel() // 4
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize(
    "objective",
    [
        "signed_surprisal_self_cosine_no_project",
        "signed_surprisal_self_cosine_all_no_project",
        "signed_surprisal_self_cosine_no_project_all",
    ],
)
def test_signed_surprisal_no_project_uses_full_output(objective):
    torch.manual_seed(23)
    weight = torch.randn(5, 4)
    quantized = weight * 0.75 + 0.05
    quant_inputs = torch.randn(2, 6, 4)
    fp_inputs = quant_inputs + 0.15
    set_mask_search_cfg(
        objective=objective,
        weight_mse=0.0,
        output_mse=0.0,
        objective_weight=1.0,
        projections=2,
        max_tokens=3,
        whiten_rcond=0.0001,
        signed_power=1.5,
        seed=5,
    )
    context = prepare_mask_search_error_context(weight, quant_inputs, fp_inputs)
    actual = error_computing_mask_search(weight, quantized, context)
    assert context["projection"] is None
    yfp = fp_inputs.reshape(-1, 4) @ weight.T
    yq = quant_inputs.reshape(-1, 4) @ quantized.T

    def whiten(values):
        mean = values.mean(0, keepdim=True)
        centered = values - mean
        covariance = centered.T @ centered / values.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        floor = eigenvalues.max().clamp_min(1e-08) * 0.0001
        matrix = (
            eigenvectors
            @ torch.diag(eigenvalues.clamp_min(floor).rsqrt())
            @ eigenvectors.T
        )
        return (mean, matrix)

    def signed_power(values, power=1.5):
        values = values.clamp(-5, 5)
        return values.sign() * values.abs().pow(power)

    fp_mean, fp_whitener = whiten(yfp)
    q_mean, q_whitener = whiten(yq)
    expected = (
        1
        - F.cosine_similarity(
            signed_power((yq - q_mean) @ q_whitener),
            signed_power((yfp - fp_mean) @ fp_whitener),
            dim=0,
            eps=1e-08,
        ).mean()
    )
    assert context["xq"].shape[0] == quant_inputs.numel() // 4
    assert torch.allclose(actual, expected)


def test_independent_column_swap_keeps_only_best_positive_changes():
    weight = torch.zeros(2, 4)
    pseudo_a = torch.tensor([[3.0, 2.0, 1.0, 1.0], [3.0, 2.0, 1.0, 1.0]])
    pseudo_b = torch.tensor([[1.0, 3.0, 0.0, 2.0], [1.0, 3.0, 0.0, 2.0]])
    top_columns = torch.tensor([2, 0, 1, 3])
    set_mask_search_cfg(
        objective="none", weight_mse=1.0, output_mse=0.0, objective_weight=0.0
    )
    context = prepare_mask_search_error_context(weight)
    quantizations = iter((pseudo_a, pseudo_b))
    with patch.object(
        autosearch_arb,
        "high_order_residual",
        side_effect=lambda *args, **kwargs: next(quantizations),
    ):
        selected, improvements = select_salient_columns_by_independent_swap(
            weight, top_columns, context, max_selected=2
        )
    assert selected.tolist() == [0, 2]
    assert torch.equal(improvements > 0, torch.tensor([True, True, False, False]))
