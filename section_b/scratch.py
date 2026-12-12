import torch

def apply_rope(x, positions, base=10000):
    """Apply rotate-half RoPE to (batch, heads, seq, head_dim)."""
    head_dim = x.shape[-1]
    if head_dim == 0:
        return x
    half = head_dim // 2
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    dimensions = torch.arange(half, device=x.device, dtype=dtype)
    frequencies = base ** (-2 * dimensions / head_dim)
    positions = positions.to(device=x.device, dtype=dtype)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)

    angles = positions[:, None, :, None] * frequencies
    cosine, sine = angles.cos(), angles.sin()
    first, second = x.to(dtype).split(half, dim=-1)
    return torch.cat(
        (first * cosine - second * sine, second * cosine + first * sine), dim=-1
    ).to(x.dtype)
