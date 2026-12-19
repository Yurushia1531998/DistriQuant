import math
from types import SimpleNamespace

import torch

import rebuttal_distriquant_experiments as experiment


class TinyLinear(torch.nn.Module):
    def __init__(self, rows=7, columns=260):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(rows, columns))


def test_candidate_masks_preserve_group_budget_and_are_distinct():
    masks = experiment.candidate_masks(
        {"projection": TinyLinear()},
        20,
        group_size=128,
        order2_columns=8,
        seed=11,
    )["projection"]
    assert masks.shape == (20, 260)
    for mask in masks:
        assert [
            int(mask[start : start + 128].sum()) for start in range(0, 260, 128)
        ] == [8, 8, 4]
    assert len({mask.numpy().tobytes() for mask in masks}) == 20


def test_identical_activations_have_unit_exact_survival():
    torch.manual_seed(3)
    calibration = {0: torch.randn(50, 12)}
    domains = {
        "id": {0: torch.randn(50, 12)},
        "ood": {0: torch.randn(50, 12)},
    }
    references = experiment.make_references(
        calibration, domains, [0], torch.device("cpu"), groups=5
    )
    rows = experiment.directional_rows(0, domains, references, [0], torch.device("cpu"))
    assert len(rows) == 10
    assert max(abs(row["survivor_mean"] - 1) for row in rows) < 2e-5
    assert max(abs(row["survivor_deviation_mean"]) for row in rows) < 1e-9


def test_cba_score_reuses_existing_objective():
    torch.manual_seed(4)
    fp = {"projection": torch.randn(7, 5)}
    candidate = {"projection": fp["projection"] * 0.8 + 0.1}
    inputs = {"projection": torch.randn(30, 5)}
    args = SimpleNamespace(
        cba_objective="cba_mse_diag_all",
        cba_projections=4,
        max_tokens=20,
        whiten_rcond=1e-6,
        candidate_seed=3,
    )
    score = experiment.cba_score(
        fp, candidate, inputs, inputs, args, torch.device("cpu")
    )
    assert score > 0
    assert math.isfinite(score)


def test_correlations_use_equation7_deviation_sum():
    figure1, figure2 = [], []
    for candidate in range(4):
        row = {
            "candidate_id": candidate,
            "location": 0,
            "domain": "ood",
            "enrichment_group": 1,
            "cba_loss": float(candidate),
            # Deliberately reverse the mean so this test detects use of mean.
            "survivor_deviation_mean": float(3 - candidate),
            "survivor_deviation_sum": float(candidate),
        }
        figure1.append(row)
        figure2.append(
            {**row, "mmlu_accuracy": float(3 - candidate), "gsm8k_accuracy": ""}
        )
    correlations = experiment.build_correlations(figure1, figure2)
    first = correlations["cba_vs_survivor_deviation"]["0/ood/group_1"]
    first_top5 = correlations["cba_vs_survivor_deviation"]["0/ood/top5_deviation_sum"]
    second = correlations["enriched_survivor_deviation_vs_accuracy"][
        "0/ood/top5_deviation_sum_vs_mmlu_accuracy"
    ]
    assert first["pearson"] == 1.0
    assert first_top5["pearson"] == 1.0
    assert second["pearson"] == -1.0
