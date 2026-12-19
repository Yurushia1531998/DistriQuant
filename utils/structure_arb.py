"""Compute Hessian salience scores for structural mask search."""
from utils.autosearch_arb import search_rc_masks, search_x_masks
import torch
import logging

logger = logging.getLogger()


def build_structural_masks(
    tmp,
    H=None,
    metric="magnitude",
    up_lim=30,
    up_col=0.11,
    num_p=1,
    inp=None,
    method="arb",
    order2_group=False,
    quant_inputs=None,
    fp_inputs=None,
    iterations=15,
):
    if metric == "hessian":
        target_weights = tmp**2 / torch.diag(H).reshape((1, -1)) ** 2
    elif metric == "magnitude":
        target_weights = tmp
    else:
        raise NotImplementedError
    if method == "arb-x":
        _, mask_list = search_x_masks(
            target_weights,
            up_lim,
            num_p,
            inp,
            order2_group=order2_group,
            iterations=iterations,
        )
    else:
        _, mask_list = search_rc_masks(
            target_weights,
            up_lim,
            num_p,
            inp,
            order2_group=order2_group,
            original_weight=tmp,
            quant_inputs=quant_inputs,
            fp_inputs=fp_inputs,
            iterations=iterations,
        )
    mask_ratio = []
    for i in range(len(mask_list)):
        mask_ratio.append(mask_list[i].sum() / mask_list[i].numel())
    ratios_info = ", ".join(
        [f"mask{idx + 1} ratio: {ratio:.2f}" for idx, ratio in enumerate(mask_ratio)]
    )
    logger.info(ratios_info)
    return mask_list
