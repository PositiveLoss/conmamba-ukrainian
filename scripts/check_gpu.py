"""Verify GPUs, precision support, and that the official Mamba2 kernels run."""

import torch
from torch.version import cuda as cuda_version

print("torch", torch.__version__, "cuda", cuda_version, "nccl", torch.distributed.is_nccl_available())
assert torch.cuda.is_available(), "no CUDA device"
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i} {p.name} {p.total_memory / 2**30:.1f} GiB cc{p.major}.{p.minor}")
print("native bf16:", torch.cuda.is_bf16_supported(including_emulation=False))
from mamba_ssm import Mamba2  # noqa: E402

for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)  # Triton launches on the *current* device
    m = Mamba2(256, d_state=64).to(f"cuda:{i}")
    x = torch.randn(2, 300, 256, device=f"cuda:{i}")
    a = m(x)
    m.use_mem_eff_path = False
    print(f"cuda:{i} fused vs unfused max diff: {(a - m(x)).abs().max().item():.2e}")
