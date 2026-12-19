"""Two-process NCCL checks. Each launches torchrun, so they need two GPUs."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
WORKER = """
import torch, torch.distributed as dist, os
from torch.nn.parallel import DistributedDataParallel as DDP
from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, ctc_loss_sum
r = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(r)
dist.init_process_group("nccl", device_id=torch.device("cuda", r))
torch.manual_seed(0)
m = CTCModel(Config.from_dict({"model": dict(n_layers=2, dropout=0.0)}), 60).cuda()
m.eval()
wav, n = torch.randn(8, 32000).cuda(), torch.full((8,), 32000).cuda()
tgt = torch.randint(1, 60, (8, 6)).cuda(); tn = torch.tensor([6, 5, 4, 3, 6, 2, 6, 6]).cuda()
def run(net, sl, scale):
    m.zero_grad(); lp, k = net(wav[sl], n[sl])
    (ctc_loss_sum(lp, k, tgt[sl], tn[sl]) * scale / tn.sum()).backward()
    return {k: p.grad.clone() for k, p in m.named_parameters()}
whole = run(m, slice(None), 1)
split = run(DDP(m, device_ids=[r]), slice(r * 4, r * 4 + 4), 2)
for k in whole:
    rel = ((whole[k] - split[k]).norm() / whole[k].norm()).item()
    assert rel < 1e-3, (k, rel)
dist.destroy_process_group()
"""


def test_two_gpu_gradient_equals_single_gpu(tmp_path):
    f = tmp_path / "w.py"
    f.write_text(WORKER)
    exe = str(Path(sys.executable).with_name("torchrun"))
    r = subprocess.run([exe, "--standalone", "--nproc_per_node=2", str(f)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
