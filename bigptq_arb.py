"""Activation collection and GPTQ error propagation adapted from ARB-LLM."""
import math
import time
import torch
import torch.nn as nn
import transformers
from utils.structure_arb import build_structural_masks
import logging

logger = logging.getLogger()


def _cholesky_with_jitter(matrix):
    """Factor a numerically near-PSD Hessian, repairing it only on failure."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    if not torch.any(info):
        return factor
    matrix = (matrix + matrix.T) * 0.5
    if not torch.isfinite(matrix).all():
        raise RuntimeError("Hessian contains NaN or Inf before Cholesky")
    scale = torch.diag(matrix).abs().mean().clamp_min(1.0)
    diagonal = torch.diag(matrix)
    off_diagonal_radius = matrix.abs().sum(dim=1) - diagonal.abs()
    lower_bound = (diagonal - off_diagonal_radius).amin()
    jitter = (-lower_bound).clamp_min(0) + scale * 1e-06
    logger.warning(
        "Hessian was not positive-definite; adding %.3e diagonal jitter", jitter.item()
    )
    repaired = matrix.clone()
    repaired.diagonal().add_(jitter)
    return torch.linalg.cholesky(repaired)


TRACK_LAYER_ERROR = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def accumulate_subblocks(accum_list, update_part, block_size):
    """
    Split update_part into diagonal subblocks of size [block_size, block_size].
    Append them into accum_list, stacking along dim=0.

    accum_list: list of tensors (each of shape [k, block_size, block_size]) or []
    update_part: square tensor [d_out, d_out]
    block_size: int
    """
    d_out = update_part.size(0)
    assert update_part.size(0) == update_part.size(1), "Matrix must be square"
    assert d_out % block_size == 0, "d_out must be divisible by block_size"
    num_blocks = d_out // block_size
    new_blocks = []
    for i in range(num_blocks):
        start = i * block_size
        end = (i + 1) * block_size
        sub = update_part[start:end, start:end].unsqueeze(0).cpu()
        new_blocks.append(sub)
    if len(accum_list) == 0:
        accum_list.extend(new_blocks)
    else:
        for i in range(num_blocks):
            accum_list[i] = torch.cat([accum_list[i], new_blocks[i]], dim=0)
    return accum_list


class BRAGPTQ:
    def __init__(
        self,
        layer,
        braq_quantizer,
        salient_metric,
        disable_gptq=False,
        method="arb",
        order2_group=False,
        block_size=128,
        using_hessian=0,
        model=None,
        using_weighted_XX=None,
        using_cos_sign=False,
        matrix_matching=None,
        using_AMP=0,
        amp_beta=0.0,
        amp_hessian_scale=1.0,
        our_x_projected_projections=32,
        our_x_projected_seed=0,
        our_x_whiten_amp_all=False,
    ):
        self.method = method
        self.order2_group = order2_group
        self.layer = layer
        self.dev = self.layer.weight.device
        self.using_AMP = using_AMP
        self.amp_beta = float(amp_beta)
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.XX_FP = torch.zeros((self.columns, self.columns), device=self.dev)
        self.matrix_matching_XX = []
        self.matrix_matching_XX_FP = []
        self.using_weighted_XX = using_weighted_XX
        self.using_cos_sign = using_cos_sign
        self.XX_llama = None
        self.XX_FP_llama = None
        self.Hessian = None
        self.all_hessian = []
        self.matrix_matching = matrix_matching
        self.nsamples = 0
        self.nsamples_fp = 0
        self.v1, self.u1 = (None, None)
        self.braq_quantizer = braq_quantizer
        self.braq_quantizer.our_x_projected_projections = int(
            our_x_projected_projections
        )
        self.braq_quantizer.our_x_projected_seed = int(our_x_projected_seed)
        self.braq_quantizer.our_x_whiten_amp_all = bool(our_x_whiten_amp_all)
        self.braq_quantizer.our_x_projected_groupi = 0
        self.salient_metric = salient_metric
        self.disable_gptq = disable_gptq
        self.model = model
        self.ZZ = []
        self.ZZ_llama = []
        self.amp_hessian_scale = amp_hessian_scale
        self.inp = []
        self.output = []
        self.fp_outs = []
        self.fp_inps = []
        self.all_XX, self.all_XX_FP, self.all_ZZ = ([], [], None)
        self.all_inp = []
        self.all_gradient = []
        self.all_fp_inps = []
        self.all_fp_outs = []
        self.all_fp_grad_norm = []
        self.num_batch = 0
        self.block_size = block_size
        self.curr_input_index = 0

    def add_batch(self, inp, out, sample_weight=None, blocksize=1024):
        if TRACK_LAYER_ERROR:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        self.all_inp.append(inp.detach().cpu())
        self.inp = inp
        self.inp_original = inp

        def rmsnorm_like(x, eps=1e-08):
            rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
            return x / (rms + eps)

        self.all_fp_inps[self.curr_input_index] = self.all_fp_inps[
            self.curr_input_index
        ].to("cuda")
        fp_inp_flatten = (
            self.all_fp_inps[self.curr_input_index].reshape((-1, inp.shape[-1])).float()
        )
        inp_flatten = inp.reshape((-1, inp.shape[-1])).t().float()
        self.XX_FP += inp_flatten.float().matmul(fp_inp_flatten)
        if self.using_cos_sign >= 2:
            assert self.using_weighted_XX == 0
            if "llama" in self.model:
                norm_per_dim = (
                    1.0
                    / self.all_fp_inps[self.curr_input_index]
                    .pow(2)
                    .mean(dim=-1, keepdim=True)
                    .sqrt()
                )
            else:
                norm_per_dim = (
                    1.0
                    / self.all_fp_inps[self.curr_input_index]
                    .pow(2)
                    .mean(dim=-1, keepdim=True)
                    .sqrt()
                )
            curr_inp = inp.to(torch.float32) * norm_per_dim
            curr_fp_inp = (
                self.all_fp_inps[self.curr_input_index].to(torch.float32) * norm_per_dim
            )
            update_part = torch.matmul(curr_inp.transpose(1, 2), curr_fp_inp).mean(
                dim=0
            )
            if self.XX_FP_llama is None:
                self.XX_FP_llama = update_part
            else:
                self.XX_FP_llama += update_part
            update_part_2 = torch.matmul(curr_inp.transpose(1, 2), curr_inp).mean(dim=0)
            if self.XX_llama is None:
                self.XX_llama = update_part_2
            else:
                self.XX_llama += update_part_2
            if self.matrix_matching:
                self.matrix_matching_XX_FP = accumulate_subblocks(
                    self.matrix_matching_XX_FP, update_part, block_size=self.block_size
                )
                self.matrix_matching_XX = accumulate_subblocks(
                    self.matrix_matching_XX, update_part_2, block_size=self.block_size
                )
        self.all_fp_inps[self.curr_input_index] = self.all_fp_inps[
            self.curr_input_index
        ].to("cpu")
        if isinstance(self.layer, nn.Linear) or isinstance(
            self.layer, transformers.Conv1D
        ):
            if len(inp.shape) == 3:
                self.inp = self.inp.reshape((-1, self.inp.shape[-1]))
            self.inp = self.inp.t().float()
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(
            self.layer, transformers.Conv1D
        ):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.curr_input_index += 1
        # Online Hessian estimate H = (2 / n) sum_i X_i^T X_i.
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        scale = math.sqrt(2 / self.nsamples)
        inp = scale * inp.float()
        self.H += inp.matmul(inp.t())
        self.num_batch += 1

    def add_batch_fp(self, inp, out, sample_weight=None, blocksize=1024):
        inp = inp.float()
        if sample_weight is not None:
            inp = inp * sample_weight
            out = out * sample_weight
        if TRACK_LAYER_ERROR:
            self.out2 = out
            self.inp2 = inp
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        self.all_fp_outs.append(out.detach().cpu())
        num_sample = out.size()[0]
        if len(out.shape) == 3:
            out = out.reshape((-1, out.shape[-1]))
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        self.all_fp_inps.append(inp.detach().cpu())
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(
            self.layer, transformers.Conv1D
        ):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
        self.nsamples_fp += tmp

    def evaluate_error(self, W, col_ed):
        def rmsnorm_like(x, eps=1e-08):
            rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
            return x / (rms + eps)

        backup_weight = self.layer.weight.data.clone()
        self.layer.weight.data[:, :col_ed] = W[:, :col_ed]
        self.layer.weight.data[:, col_ed:] = W[:, col_ed:]
        our_output = self.layer(self.inp1).float()
        normalized_our = rmsnorm_like(our_output)
        normalized_out1 = rmsnorm_like(self.out1)
        normalized_out2 = rmsnorm_like(self.out2)
        q_error = (our_output - self.out1.float()).pow(2).sum()
        fp_error = (our_output - self.out2.float()).pow(2).sum()
        q_error_normalized = (normalized_our - normalized_out1.float()).pow(2).sum()
        fp_error_normalized = (normalized_our - normalized_out2.float()).pow(2).sum()
        logger.info(
            f"evaluate q_error  and fp_error {q_error.item()} {fp_error.item()}"
        )
        logger.info(
            f"evaluate q_error  and fp_error normalized {q_error_normalized.item()} {fp_error_normalized.item()}"
        )
        if getattr(self, "out2", None) is not None:
            from utils.projected_reconstruction import (
                centered_projected_alignment,
                fixed_projection,
            )

            n_proj = int(
                getattr(self.braq_quantizer, "our_x_projected_projections", 32)
            )
            seed = int(getattr(self.braq_quantizer, "our_x_projected_seed", 0))
            projection = fixed_projection(
                our_output.shape[-1],
                n_proj,
                seed=seed,
                device=our_output.device,
                dtype=torch.float32,
            )
            mse_fp, cos_fp = centered_projected_alignment(
                our_output, self.out2, projection
            )
            mse_rec, cos_rec = centered_projected_alignment(
                our_output, self.out1, projection
            )
            logger.info(
                "evaluate after group projected n=%s mse_fp=%s cos_fp=%s cos_err_fp=%s mse_rec=%s cos_rec=%s",
                projection.shape[1],
                mse_fp.item(),
                cos_fp.item(),
                1.0 - cos_fp.item(),
                mse_rec.item(),
                cos_rec.item(),
            )
            from utils.whitened_reconstruction import whitened_dot_sum_from_outputs
            from utils.autosearch_arb import signed_surprisal_self_cosine_loss

            white_L = whitened_dot_sum_from_outputs(
                our_output,
                self.out2,
                projection,
                rcond=float(getattr(self.braq_quantizer, "whiten_rcond", 1e-06)),
            )
            surprisal_loss, surprisal_cos = signed_surprisal_self_cosine_loss(
                our_output, self.out2
            )
            logger.info(
                "evaluate after group white_mask_L=%s signed_surprisal_self_cosine_loss=%s signed_surprisal_self_cosine=%s",
                white_L.item(),
                surprisal_loss.item(),
                surprisal_cos.item(),
            )
        self.layer.weight.data[:, :col_ed] = backup_weight[:, :col_ed]
        self.layer.weight.data[:, col_ed:] = backup_weight[:, col_ed:]

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        orders=(1, 1, 2),
        num_p=1,
        using_hessian=1,
        using_gptq=False,
        BOA_matrix=None,
        up_lim=50,
    ):
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()
        tick = time.time()
        W_original = self.layer.weight.data.clone().float()
        mask_bit_counts = {1: 0, 2: 0}
        mask_weight_count = 0
        H_original = self.H * 0.5
        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        if BOA_matrix is None:
            Hessian = torch.ones(W.size()[0]).float().to("cuda")
        else:
            Hessian = BOA_matrix.to("cuda")
        hessian_cos = Hessian
        Losses = torch.zeros(self.rows, device=self.dev)
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = _cholesky_with_jitter(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
        self.all_inp = torch.concat(self.all_inp).float()
        self.all_fp_inps = torch.concat(self.all_fp_inps).float()
        B = self.num_batch
        self.XX_FP = self.XX_FP / B
        output_cross_gram = self.XX_FP
        if self.using_cos_sign >= 2:
            self.XX_llama = self.XX_llama / B
            self.XX_FP_llama = self.XX_FP_llama / B
        our_XX = H_original
        self.curr_input_index = 0
        comp_Hinv = Hinv

        def build_compensation_update(err_block, col_st, col_ed, block_weight):
            """Propagate scaled block errors to the remaining columns using GPTQ."""
            update = -err_block.matmul(comp_Hinv[col_st:col_ed, col_ed:])
            return update

        for blocki, col_st in enumerate(range(0, self.columns, blocksize)):
            self.braq_quantizer.our_x_projected_groupi = int(blocki)
            col_ed = min(col_st + blocksize, self.columns)
            n_cols = col_ed - col_st
            st = col_st
            ed = col_ed
            self.evaluate_error(W, col_ed)
            if self.method == "arb-x":
                S = H_original[st:ed, st:ed]
                XX_FP = self.XX_FP[st:ed, st:ed]
            elif self.method == "arb-rc" and self.using_AMP:
                S = None
                XX_FP = self.XX_FP[st:ed, st:ed]
            else:
                S = None
                XX_FP = None
            if self.order2_group:
                num_mask = 2 * (num_p + 1)
                orders = [2 for _ in range(num_p + 1)] + [1 for _ in range(num_p + 1)]
            else:
                num_mask = 1 + num_p + 1
                orders = [2] + [1 for _ in range(num_p + 1)]
            mask = (
                torch.zeros_like(W[:, st:ed], dtype=torch.bool)
                .unsqueeze(0)
                .repeat_interleave(num_mask, dim=0)
            )
            selected_XX_FP = XX_FP
            mask_list = build_structural_masks(
                W[:, st:ed],
                H[st:ed, st:ed],
                self.salient_metric,
                up_lim,
                0.11,
                num_p,
                S,
                self.method,
                self.order2_group,
                quant_inputs=self.all_inp[..., st:ed],
                fp_inputs=self.all_fp_inps[..., st:ed],
                iterations=self.braq_quantizer.iterations,
            )
            for i in range(num_mask):
                mask[i] = mask_list[i]
                mask_bit_counts[orders[i]] += int(mask[i].sum().item())
            mask_weight_count += mask[0].numel()
            assert self.braq_quantizer.groupsize % blocksize == 0
            extra_data = None
            if self.using_cos_sign >= 2:
                extra_data = [
                    self.XX_llama[st:ed, st:ed],
                    self.XX_FP_llama[st:ed, st:ed],
                ]
            if self.matrix_matching:
                selected_matrix_matching_XX = (
                    self.matrix_matching_XX[blocki].cuda(),
                    self.matrix_matching_XX_FP[blocki].cuda(),
                )
            else:
                selected_matrix_matching_XX = None
            W1 = W[:, col_st:col_ed].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[col_st:col_ed, col_st:col_ed]
            q_part_groups = []
            curr_mask, curr_weight = (
                None,
                torch.zeros_like(mask[0]).to("cuda").float(),
            )
            amp_x = amp_x_fp = None
            if self.using_AMP and isinstance(self.all_inp, torch.Tensor):
                amp_x = self.all_inp[:, :, st:ed].reshape(-1, blocksize)
                amp_x_fp = self.all_fp_inps[:, :, st:ed].reshape(-1, blocksize)
            for i in range(mask.shape[0]):
                group_weight, curr_mask, curr_weight = self.braq_quantizer.quantize(
                    W1,
                    mask[i],
                    order=orders[i],
                    S=S,
                    XX_FP=selected_XX_FP,
                    curr_mask=curr_mask,
                    curr_weight=curr_weight,
                    hessian_cos=hessian_cos,
                    using_AMP=self.using_AMP,
                    X_FP=amp_x_fp,
                    X=amp_x,
                    amp_beta=self.amp_beta,
                )
                q_part_groups.append(group_weight)
            del curr_mask, curr_weight
            for i in range(n_cols):
                w = W1[:, i]
                d = Hinv1[i, i]
                q = torch.zeros_like(w)
                for j in range(mask.shape[0]):
                    q += q_part_groups[j][:, i] * mask[j, :, i]
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d**2
                err1 = (w - q) / d
                Err1[:, i] = err1
            W[:, col_st:col_ed] = Q1
            Losses += torch.sum(Losses1, 1) / 2
            self.evaluate_error(W, col_ed)
            block_weight = Q1
            W[:, col_ed:] += build_compensation_update(
                Err1, col_st, col_ed, block_weight
            )
            if TRACK_LAYER_ERROR:
                self.layer.weight.data[:, :col_ed] = W[:, :col_ed]
                self.layer.weight.data[:, col_ed:] = W[:, col_ed:]
                self.evaluate_error(W, col_ed)
                x_error = torch.sum((self.layer(self.inp1) - self.out1) ** 2)
        torch.cuda.synchronize()
        times = time.time() - tick
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
        if TRACK_LAYER_ERROR:
            print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))
        del mask
        del mask_list
        del self.v1, self.u1
        del self.all_fp_inps, self.all_inp
        if not self.disable_gptq:
            del W1, Q1, W, Err1, Losses1, Hinv1
        del H, Hinv, self.inp, S, q_part_groups
        del self.all_XX, self.all_XX_FP, self.Hessian, self.all_ZZ, self.ZZ
        del self.XX_llama, self.XX_FP_llama, self.XX_FP
        del self.all_gradient
        self.all_ZZ = None
        self.num_batch = 0
        torch.cuda.empty_cache()
        return {
            "error": torch.sum(Losses).item(),
            "mask_bit_counts": mask_bit_counts,
            "mask_weight_count": mask_weight_count,
        }

    def free(self):
        if TRACK_LAYER_ERROR:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()
