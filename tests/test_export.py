"""The loop-free SSD scan used for ONNX export."""

import pytest
import torch


@pytest.mark.parametrize("d_has_hdim", [False, True])
def test_quadratic_scan_matches_recurrence(d_has_hdim):
    from attentive_mamba.mamba2_reference import ssd_quadratic, ssd_recurrence

    torch.manual_seed(0)
    b, t, h, p, g, n = 2, 37, 4, 8, 2, 16
    x = torch.randn(b, t, h, p, dtype=torch.float64)
    dt = torch.nn.functional.softplus(torch.randn(b, t, h, dtype=torch.float64))
    A = -torch.rand(h, dtype=torch.float64) * 8
    B, C = torch.randn(2, b, t, g, n, dtype=torch.float64).unbind(0)
    D = torch.randn(h * p if d_has_hdim else h, dtype=torch.float64)
    D = D.unflatten(0, (h, p)) if d_has_hdim else D
    torch.testing.assert_close(ssd_quadratic(x, dt, A, B, C, D), ssd_recurrence(x, dt, A, B, C, D))
