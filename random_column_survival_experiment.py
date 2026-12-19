import torch

EPS = 1e-12


def decoder_blocks(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise TypeError("Expected a Llama-style model with decoder blocks at model.layers")


@torch.inference_mode()
def collect_activations(model, loader, block_indices, device, max_tokens, label):
    blocks = decoder_blocks(model)
    chunks = {index: [] for index in block_indices}
    counts = {index: 0 for index in block_indices}
    handles = []
    for index in block_indices:

        def hook(_module, _inputs, output, block_index=index):
            value = output[0] if isinstance(output, tuple) else output
            value = value.detach().reshape(-1, value.shape[-1])
            remaining = max_tokens - counts[block_index]
            if remaining > 0:
                part = value[:remaining].to(device="cpu", dtype=torch.float16)
                chunks[block_index].append(part)
                counts[block_index] += part.shape[0]

        handles.append(blocks[index].register_forward_hook(hook))
    try:
        for sample_index, batch in enumerate(loader):
            input_ids = batch[0] if isinstance(batch, (tuple, list)) else batch
            model(input_ids=input_ids.to(device), use_cache=False)
            if min(counts.values()) >= max_tokens:
                break
            if (sample_index + 1) % 8 == 0:
                print(
                    f"  {label}: {sample_index + 1}/{len(loader)} samples", flush=True
                )
    finally:
        for handle in handles:
            handle.remove()
    missing = [index for index, values in chunks.items() if not values]
    if missing:
        raise RuntimeError(f"No activations collected for {label}, blocks {missing}")
    return {index: torch.cat(values) for index, values in chunks.items()}


def centered(values, device):
    values = values.to(device=device, dtype=torch.float32)
    return values - values.mean(dim=0, keepdim=True)


@torch.inference_mode()
def covariance_trace(values, device):
    values = centered(values, device)
    return values.square().sum() / max(values.shape[0] - 1, 1)


@torch.inference_mode()
def pca_basis(values, device):
    """Exact nonzero FP covariance basis through the token Gram matrix."""
    values = centered(values, device)
    denominator = max(values.shape[0] - 1, 1)
    gram = values @ values.T / denominator
    eigenvalues, left = torch.linalg.eigh((gram + gram.T) * 0.5)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues, left = (eigenvalues[order], left[:, order])
    keep = eigenvalues > eigenvalues[0].clamp_min(EPS) * 1e-07
    eigenvalues, left = (eigenvalues[keep], left[:, keep])
    basis = values.T @ left
    basis /= (denominator * eigenvalues).sqrt().unsqueeze(0).clamp_min(EPS)
    basis /= basis.norm(dim=0, keepdim=True).clamp_min(EPS)
    return (eigenvalues, basis)


@torch.inference_mode()
def directional_variance(values, basis, device):
    values = centered(values, device)
    return (values @ basis).var(dim=0, unbiased=values.shape[0] > 1).clamp_min(0)
