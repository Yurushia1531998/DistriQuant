import torch


def generate_structural_mask(origin_matrix, mask3, braq1_border):
    mask1_2 = ~mask3
    binary_group = torch.abs(origin_matrix * mask1_2)
    mask2 = binary_group >= braq1_border
    mask1 = binary_group < braq1_border
    mask1 = mask1 * mask1_2
    mask2 = mask2 * mask1_2
    return (mask1, mask2)
