"""Export a trained CTC model to ONNX (waveform in, CTC log-probs out) and check it against PyTorch on CPU.

Usage: export_onnx.py RUN [--ckpt best.pt] [--out RUN/onnx] [--int8] [--split fleurs-dev] [--lang uk] [--n 100]
                       [--threads 4]

Training uses Triton kernels (mamba_ssm's SSD scan, the fused local attention), which ONNX cannot hold. The export
loads the same weights into the pure-PyTorch reference mixer (state-dict compatible; tests/test_encoder.py checks it
matches) with the loop-free SSD scan (mamba2_reference.ssd_quadratic) and the loop-free local attention ("offset"),
so the graph takes any batch size and length.

Inputs: wav float32 (batch, samples) at 16 kHz, zero-padded; wav_lengths int64 (batch,).
Outputs: log_probs float32 (batch, frames, vocab), blank = 0; lengths int64 (batch,). One frame = 40 ms.
--int8 also writes model.int8.onnx: Linear (MatMul) weights quantized to int8 per output channel, activations
quantized on the fly; checked the same way.
OUT also gets tokenizer.model and export.json (vocab layout, language tag ids, the check's numbers).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, greedy_decode, word_errors
from attentive_mamba.data import SpeechDataset, normalize_for_wer
from attentive_mamba.mamba2_reference import Mamba2Reference
from attentive_mamba.train import build_tokenizer, load_valid


def load(run: Path, ckpt: str, scan: str):
    ck = torch.load(run / ckpt, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ck["config"])
    cfg.model.implementation = "reference"
    tok = build_tokenizer(cfg, run, None)
    model = CTCModel(cfg, tok.vocab_size)
    model.load_state_dict(ck["model"])
    for m in model.modules():
        if isinstance(m, Mamba2Reference):
            m.scan = scan
            if hasattr(m, "local_attn"):
                m.local_attn.backend = "offset"
    return model.eval(), cfg, tok, ck["step"]


def wer(tok, refs, hyp_ids):
    hyps = [normalize_for_wer(tok.decode(h)) for h in hyp_ids]
    errors, words = word_errors([normalize_for_wer(r) for r in refs], hyps)
    return 100 * errors / max(words, 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="fleurs-dev")
    ap.add_argument("--lang", default="uk")
    ap.add_argument("--n", type=int, default=100, help="clips for the check")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--int8", action="store_true", help="also write model.int8.onnx (dynamic int8 Linear layers)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, tok, step = load(run, a.ckpt, "quadratic")

    wav, n = torch.randn(2, 48000), torch.tensor([48000, 30000])
    batch = samples = torch.export.Dim.DYNAMIC  # named Dims trip over guards like 2 % (2 + 2*T) != 0
    t0 = time.perf_counter()
    torch.onnx.export(
        model,
        (wav, n),
        out / "model.onnx",
        input_names=["wav", "wav_lengths"],
        output_names=["log_probs", "lengths"],
        dynamic_shapes=({0: batch, 1: samples}, {0: batch}),
        dynamo=True,
        external_data=False,
        optimize=False,  # onnxscript 0.7 optimizer fails on torch 2.7 graphs; ORT optimizes at load anyway
    )
    print(f"exported in {time.perf_counter() - t0:.0f} s: {out / 'model.onnx'}", flush=True)

    fp32, int8 = out / "model.onnx", out / "model.int8.onnx"
    if a.int8:
        pre = out / "model.pre.onnx"
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        # Linear layers only (MatMul with a weight): >95% of the weights. Not the mel filterbank (its input, the power
        # spectrum, spans ~20 orders of magnitude: per-tensor uint8 erases it, WER 100%); conv kernels stay float32.
        g = onnx.load(str(pre)).graph
        weights = {i.name for i in g.initializer} - {"features.fb"}
        linear = [n.name for n in g.node if n.op_type == "MatMul" and n.input[1] in weights]
        quantize_dynamic(str(pre), str(int8), weight_type=QuantType.QInt8, per_channel=True, nodes_to_quantize=linear)
        pre.unlink()

    items = [i for i in load_valid(cfg, a.split) if i["language"] == a.lang][: a.n]
    ds = SpeechDataset(cfg.data.root, items, tok)
    wavs = [ds[i][1] for i in range(len(items))]
    refs = [i["text"] for i in items]
    audio = sum(map(len, wavs)) / 16000
    ref_lp, ref_ids, t_torch = [], [], 0.0
    for w in wavs:
        t0 = time.perf_counter()
        lp, m = model(w[None], torch.tensor([len(w)]))
        t_torch += time.perf_counter() - t0
        ref_lp.append(lp[0].numpy())
        ref_ids += greedy_decode(lp, m)

    def check(path: Path) -> dict:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        ids, max_diff, mean_diff, t = [], 0.0, 0.0, 0.0
        for w, rlp in zip(wavs, ref_lp, strict=True):
            t0 = time.perf_counter()
            olp, om = sess.run(None, {"wav": w[None].numpy(), "wav_lengths": np.array([len(w)])})
            t += time.perf_counter() - t0
            assert olp.shape[1] == len(rlp)
            max_diff = max(max_diff, float(np.abs(olp[0] - rlp).max()))
            mean_diff += float(np.abs(olp[0] - rlp).mean()) / len(wavs)
            ids += greedy_decode(torch.from_numpy(olp), torch.from_numpy(om))
        # A padded batch must give each clip the same output as alone.
        k = min(4, len(wavs))
        pad = torch.nn.utils.rnn.pad_sequence(wavs[:k], batch_first=True)
        blp, bm = sess.run(None, {"wav": pad.numpy(), "wav_lengths": np.array([len(w) for w in wavs[:k]])})
        single = [sess.run(None, {"wav": w[None].numpy(), "wav_lengths": np.array([len(w)])})[0][0] for w in wavs[:k]]
        return dict(
            size_mb=round(path.stat().st_size / 1e6, 1),
            wer=round(wer(tok, refs, ids), 2),
            greedy_hyps_identical_to_torch=sum(r == o for r, o in zip(ref_ids, ids, strict=True)),
            max_abs_logprob_diff_vs_torch=max_diff,
            mean_abs_logprob_diff_vs_torch=mean_diff,
            max_abs_logprob_diff_padded_batch=max(float(np.abs(blp[j, : bm[j]] - single[j]).max()) for j in range(k)),
            rtf_cpu=round(t / audio, 4),
        )

    # The loop-free scan against the literal recurrence (slow; a few short clips).
    rec, *_ = load(run, a.ckpt, "recurrence")
    scan_diff = max(
        float((rec(w[None], torch.tensor([len(w)]))[0] - model(w[None], torch.tensor([len(w)]))[0]).abs().max())
        for w in sorted(wavs, key=len)[:3]
    )
    res = dict(
        run=str(run),
        ckpt=a.ckpt,
        step=step,
        opset=onnx.load(str(fp32), load_external_data=False).opset_import[0].version,
        vocab_size=tok.vocab_size,
        blank=0,
        language_tags={lang: tok.tag_id[lang] for lang in getattr(tok, "tag_id", {})},
        frame_ms=40,
        check=dict(
            split=f"{a.split} {a.lang}",
            clips=len(items),
            audio_seconds=round(audio, 1),
            cpu_threads=a.threads,
            max_abs_logprob_diff_quadratic_vs_recurrent_scan=scan_diff,
            torch=dict(wer=round(wer(tok, refs, ref_ids), 2), rtf_cpu=round(t_torch / audio, 4)),
            onnx=check(fp32),
            **({"onnx_int8": check(int8)} if a.int8 else {}),
        ),
    )
    if cfg.data.tokenizer_model:
        shutil.copy(cfg.data.tokenizer_model, out / "tokenizer.model")
    (out / "export.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
