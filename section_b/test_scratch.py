import torch
from scratch import apply_rope

def test_shape_dtype():
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(2, 3, 5, 8).to(dt)
        y = apply_rope(x, torch.arange(5)); assert y.shape == x.shape and y.dtype == dt

def test_position_zero_is_identity():
    x = torch.randn(2, 4, 3, 16)
    assert torch.allclose(apply_rope(x, torch.zeros(3, dtype=torch.long)), x)

def test_norm_preserved():
    x = torch.randn(2, 4, 6, 64)
    assert torch.allclose(apply_rope(x, torch.arange(6)).norm(dim=-1), x.norm(dim=-1), atol=1e-5)

def test_matches_complex_reference():
    d, base = 8, 10000; x = torch.randn(1, 1, 4, d); pos = torch.arange(4)
    z = torch.complex(x[..., :d//2], x[..., d//2:])
    freqs = base ** (-2 * torch.arange(d//2).float() / d)
    z = z * torch.polar(torch.ones(4, d//2), pos[:, None] * freqs)
    ref = torch.cat([z.real, z.imag], -1)
    assert torch.allclose(apply_rope(x, pos, base), ref, atol=1e-5)

def test_relative_position_property():
    q, k = torch.randn(1, 1, 1, 32), torch.randn(1, 1, 1, 32)
    dot = lambda m, n: (apply_rope(q, torch.tensor([m])) * apply_rope(k, torch.tensor([n]))).sum()
    assert torch.allclose(dot(3, 1), dot(10, 8), atol=1e-4)

def test_batched_positions():
    x = torch.randn(2, 2, 4, 8); p = torch.tensor([[0,1,2,3],[5,6,7,8]])
    out = apply_rope(x, p)
    assert torch.allclose(out[1], apply_rope(x[1:], p[1])[0], atol=1e-6)


def test_float64_preserves_precision_at_zero_position():
    x = torch.tensor([[[[1.0000000001, 1.0000000002]]]], dtype=torch.float64)
    actual = apply_rope(x, torch.tensor([0]))
    torch.testing.assert_close(actual, x, atol=0, rtol=0)
