"""Triton's tl.dot computes float32 matmuls in TF32 (10-bit mantissa) by default, which puts a
~1e-3 relative error into the official SSD kernel itself. Parity tests therefore run the kernels
in IEEE float32. ATTMAMBA_TEST_TF32=1 tests the default mode used in training, with looser bounds.
"""

import os

TF32 = os.environ.get("ATTMAMBA_TEST_TF32") == "1"
if not TF32:
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

import pytest  # noqa: E402
import torch  # noqa: E402


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def grad(t: torch.Tensor) -> torch.Tensor:
    """The gradient of a tensor, failing clearly if backward never reached it."""
    assert t.grad is not None, "no gradient"
    return t.grad
