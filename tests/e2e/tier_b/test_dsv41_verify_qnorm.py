# SPDX-License-Identifier: Apache-2.0
import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("rows", [1, 64, 128])
def test_qnorm_bf16_and_fp8(rows):
    import torch

    from vllm_sail.models.deepseek_v41.verify_qnorm import fused

    # An explicit row pitch exercises the split projection view.
    raw = torch.randn((rows, 1808), device="cuda", dtype=torch.bfloat16)[:, :1792]
    raw[0].zero_()
    qw = torch.randn(1280, device=raw.device, dtype=raw.dtype)
    kw = torch.randn(512, device=raw.device, dtype=raw.dtype)
    eps = 1e-6
    q, kv, q8, sf = fused(raw, qw, kw, eps)
    for x, w, y in zip(raw.split((1280, 512), -1), (qw, kw), (q, kv), strict=True):
        f = x.float()
        ref = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps) * w.float()
        torch.testing.assert_close(y, ref.bfloat16(), rtol=0.01, atol=1e-5)
    torch.testing.assert_close(sf, q.float().abs().amax(-1, keepdim=True) / 448.0)
    inv = torch.where(sf == 0, 0.0, 1.0 / sf)
    ref8 = (q.float() * inv).clamp(-448, 448).to(q8.dtype)
    assert torch.equal(q8.view(torch.uint8), ref8.view(torch.uint8))
    assert sf[0].item() == 0
