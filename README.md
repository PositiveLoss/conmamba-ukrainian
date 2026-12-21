# ConMamba for Ukrainian (with Russian and English)

Training code and results for a CTC speech recogniser built from **Conformer blocks whose self-attention is replaced
by a bidirectional Attentive Mamba mixer** (Mamba2 with channel-wise local attention in place of its causal
convolution, after Chien et al., *Attentive Mamba: Channel-wise Local Attention for Speech Recognition*, Interspeech
2026). It is trained on YouTube speech from [YODAS](https://huggingface.co/datasets/espnet/yodas3.1) in Ukrainian,
Russian and English, and emits a **language tag** at the start of every language run, so it also marks
code-switching.

**Architecture name: Attentive ConMamba.** The layer is ConMamba (Jiang et al., [*Speech Slytherin: Examining the
Performance and Efficiency of Mamba for Speech Separation, Recognition, and Synthesis*](https://doi.org/10.1109/ICASSP49660.2025.10889391),
ICASSP 2025: a Conformer block with a Mamba mixer in place of self-attention) with the Attentive Mamba mixer of
Chien et al. ([*Attentive Mamba: Channel-wise Local Attention for Speech Recognition*](https://doi.org/10.21437/Interspeech.2026-1708),
Interspeech 2026), one mixer shared by both directions.

**Models:** [Yehor/conmamba-uk](https://huggingface.co/Yehor/conmamba-uk) (107M) and
[Yehor/conmamba-uk-37m](https://huggingface.co/Yehor/conmamba-uk-37m) (37M, 44 MB in int8, 1.8 times faster on a
CPU): PyTorch weights, ONNX fp32 and int8, a transcription script. The 1313 h controls are published the same way:
[Yehor/conformer-uk](https://huggingface.co/Yehor/conformer-uk) and
[Yehor/conmamba-mamba2-uk](https://huggingface.co/Yehor/conmamba-mamba2-uk) (plain Mamba2 mixer).

## Results

FLEURS test (2172 utterances, 6.5 h), WER % with the
[w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6) scoring rules (case folded, punctuation dropped,
ё = е, apostrophes unified). LM: `lm-wiki/` of w2v-bert-v6 (word 4-gram KenLM on Wikipedia, with every sentence
sharing an 8-word sequence with FLEURS removed), beam 64, alpha and beta chosen on FLEURS dev.

| Model | Training data | Params | uk | ru | en | uk + LM | ru + LM | en + LM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ConMamba 6 x 448 | yodas-tinyasr-50h (156 h) | 37M | 35.93 | 43.75 | 49.29 | 20.99 | 25.66 | 34.36 |
| ConMamba 6 x 448 | 50h + 650h + 820h (1313 h) | 37M | 20.61 | 26.88 | 39.34 | 12.43 | 15.28 | 26.41 |
| the same, ONNX int8 | | | 20.68 | | | 12.29 | | |
| **ConMamba 6 x 768** | 50h + 650h + 820h (1313 h) | 107M | **16.43** | **21.87** | **33.95** | **10.81** | **13.43** | **22.60** |
| the same, ONNX int8 | | | 16.85 | | | 10.92 | | |

For scale, w2v-bert-v6 (wav2vec2-BERT, ~600M parameters, self-supervised on 4.5M hours, fine-tuned on these YouTube
data) reaches 8.03 (greedy) and 6.15 (with `lm-wiki/`) for Ukrainian on FLEURS **dev**; this model is at 17.28 and
11.11 there.

More of the 107M model (greedy unless noted):

| Set | uk | ru | en | all | language ID |
|---|---:|---:|---:|---:|---:|
| FLEURS dev | 17.28 | 20.37 | 34.68 | 25.22 | 100.0 |
| FLEURS dev + LM | 11.11 | 12.77 | 23.48 | 16.58 | |
| YODAS test (held-out videos) | 15.37 | 25.44 | 22.92 | 21.84 | 98.9 |
| YODAS test, spliced into 2-3 language pieces | | | | 21.98 | 99.0 |

- **Code-switching.** On the spliced pieces (`test-cs`: consecutive test clips of different languages joined into
  up to 60 s), the predicted tag sequence is exactly right for 96.5% of the pieces. With the 37M models, tags plus
  10% synthetic splices in training gave 36.8% WER on these pieces against 50.7% for a model trained without either,
  at the same single-language WER (FLEURS uk 35.93 vs 36.23).
- **Speed.** One utterance at a time on an RTX 3090: real-time factor 0.0014 (17 ms per FLEURS clip). ONNX on 8 CPU
  threads: 0.041 (fp32), 0.039 (int8).
- **Data scaling.** 8x the data (and 3x the model) halved the WER. The 37M model trained on the 1313 h separates
  the two: of the 19.5 points (greedy, FLEURS test uk) between 37M on 156 h and 107M on 1313 h, 15.3 come from the
  data ([14.4, 16.2]) and 4.2 from the size ([3.6, 4.8]). Both 1313 h models level off from about epoch 16, so more
  data, not more epochs, is the next step.

### Compared with other encoders

Trained the same way on the same 1313 h (same tokenizer, tags, two-stage recipe, schedule and 6 x 768 block shape),
all at their last checkpoint (epoch 20; for the Conformer and the Mamba2 mixer that is also the best one by FLEURS
dev). FLEURS test WER %, uk / ru / en; YODAS test and spliced pieces (`test-cs`) greedy; training speed in seconds
of audio per second on two RTX 3090s.

| Encoder | Params | Greedy | + LM | YODAS uk | test-cs | Training speed |
|---|---:|---|---|---:|---:|---:|
| **Attentive ConMamba** | 107M | 16.43 / 21.87 / 33.95 | 10.81 / 13.43 / 22.60 | 15.37 | 21.74 | 1586 |
| Conformer ([Yehor/conformer-uk](https://huggingface.co/Yehor/conformer-uk)) | 103M | 16.52 / 22.00 / 34.02 | 10.45 / 12.72 / 22.72 | 14.70 | 21.89 | 1662 |
| [ConMamba, plain Mamba2 mixer](https://huggingface.co/Yehor/conmamba-mamba2-uk) | 107M | 15.71 / 21.08 / 33.64 | 10.69 / 12.84 / 22.91 | 15.09 | 21.36 | 1803 |
| Attentive ConMamba, no tags or switches | 107M | 16.47 / 21.40 / 34.27 | 10.84 / 13.02 / 23.02 | 15.42 | 32.17 | 1604 |

- **At this scale the attention in the mixer no longer pays.** Paired bootstrap on FLEURS test uk (difference,
  95% interval): the Conformer is as accurate greedy (+0.09 [-0.45, 0.65]) and the plain Mamba2 mixer is better
  (-0.72 [-1.25, -0.15]); with the LM all three are within 0.4 points on uk and en.
- **Tags are what makes code-switching work.** Without them the model is as accurate on single-language speech
  (FLEURS uk +0.04 [-0.52, 0.58]) but 10.4 points worse on spliced pieces ([9.65, 11.23]).
- **Long input** (`experiments/long_form_uk.py`: consecutive test clips joined into longer pieces, greedy WER %,
  Ukrainian, one piece per batch, bf16, 24 GB GPU):

  | Pieces of at least | FLEURS: Attentive | FLEURS: Mamba2 mixer | FLEURS: Conformer | YODAS: Attentive | YODAS: Conformer |
  |---|---:|---:|---:|---:|---:|
  | single clips | 16.46 | 15.72 | 16.50 | 15.28 | 14.72 |
  | 120 s | 17.31 | 16.56 | 15.84 | 16.44 | 15.86 |
  | 240 s (longest 4.3 / 7 min) | 17.62 | 16.57 | 15.89 | 16.74 | 15.65 |
  | 480 s (longest 14 / 11 min) | 17.57 | 16.95 | out of memory | 16.67 | out of memory |
  | 960 s (longest 23 / 27 min) | 17.67 | 16.87 | out of memory | 16.67 | out of memory |

  The SSM decodes 23 minutes at once in 12 GB, where the Conformer peaks at 20.8 GB on 7 minutes and runs out of
  memory beyond. Trained on clips of up to 30 s, both ConMamba models lose about a point on long pieces, while the
  Conformer does not; for accuracy, cut recordings into pieces of a minute or two.

Records: [`results/`](results) has, per run, the resolved config, the training log (`log.jsonl`: loss and every
validation), the final evaluation (`eval.json`), the LM search (`lm_lm-wiki*.json`) and the ONNX check
(`export.json`).

## Model

- **Encoder:** Conv2d subsampling (4x, 40 ms frames) of 80 log-mel features, then 6 Conformer blocks
  (`d_model` 768, FFN x4, conv kernel 31 with LayerNorm) whose attention is an Attentive Mamba2 mixer (state 64,
  expand 2, local attention window 4) run forward and on the reversed sequence with shared weights, outputs added.
- **Output:** the 1801-piece SentencePiece tokenizer of w2v-bert-v6 (cased, punctuated; `<pad>` = CTC blank) plus
  `<uk>`, `<ru>`, `<en>` (ids 1801-1803). Each transcript starts with its language tag; a mixed piece has a tag at
  every switch.

## Recipe

From scratch, CTC stays on its blank-only plateau here: the uk/ru/en mixture never left it in 9k steps, neither did
a 12-layer stack, nor any model with the 1801-piece tokenizer in 1000 steps, while one language alone, a 5-6 layer
stack and a 256-piece BPE each left it within ~400 steps. Hence two stages:

1. **Stage 1:** 2000 steps on Ukrainian only with a throwaway 256-piece BPE.
2. **Stage 2:** the full mixture from that encoder, with a fresh output layer for the SentencePiece vocabulary and
   tags; 10% of clips start a synthetic 2-3 clip piece in different languages (up to 30 s).

107M model: AdamW, peak lr 4e-4 (1e-3, which suits 448 wide, stays on the plateau at 768; so does 8 x 640 at
either lr), 2000 warmup steps then cosine, weight decay 0.01, bf16, batches of 600 s of audio per GPU on two RTX
3090s, 20 epochs (83,460 steps, about 17 hours), SpecAugment. The last checkpoint (epoch 20) is published. Until
21 December 2026 the checkpoint of epoch 16, the best by FLEURS dev uk WER, was published instead; the last one is
0.7 points better on FLEURS test (greedy uk 16.43 against 17.15).

Data: [speech-uk/yodas-tinyasr-50h](https://huggingface.co/datasets/speech-uk/yodas-tinyasr-50h),
[-650h](https://huggingface.co/datasets/speech-uk/yodas-tinyasr-650h) and
[-820h](https://huggingface.co/datasets/speech-uk/yodas-tinyasr-820h): selected clips with their transcripts,
869,105 clips / 1313 h (uk 547 h, ru 507 h, en 259 h). Videos are split into train / dev / test by a hash of the
video id (2% / 2%), the same function for all three sets, so no video crosses splits. Validation uses FLEURS dev
and the 50h set's dev.

## Install

Linux, NVIDIA GPU, [uv](https://docs.astral.sh/uv/):

```bash
scripts/setup_environment.sh   # Python 3.12, torch 2.7.1+cu126, mamba-ssm 2.3.2.post1, flashctc, onnxruntime
experiments/download_assets.sh # w2v-bert-v6 tokenizer and KenLM models -> data/w2v-bert-v6
.venv/bin/python -m pytest -q
```

Versions are pinned because the prebuilt Mamba wheels only load with torch 2.7.

## Reproduce

```bash
experiments/prepare_all.sh     # YODAS 50h + FLEURS, 650h, 820h -> data/ as FLAC + JSONL (~100 GB, a few hours)
experiments/run_yodas.sh       # 37M models on 50h: with tags, then without (2 GPUs)
experiments/run_yodas_xl.sh    # 107M model on all 1313 h: merges the manifests, both stages, evaluation
.venv/bin/python experiments/lm_eval.py runs/yodas_xl_conmamba/tags --alphas 0.2 0.3 0.4 0.5 0.6 \
    --betas -1 0 0.5 1 1.5                                       # KenLM beam search, tuned on FLEURS dev
.venv/bin/python experiments/export_onnx.py runs/yodas_xl_conmamba/tags --int8   # ONNX + checks
```

`scripts/train_ddp.sh CONFIG OUT [section.key=value ...]` trains any config on both GPUs
(`scripts/train_single_gpu.sh` on one); `scripts/evaluate.sh RUN --splits ...` scores a checkpoint.

## ONNX

Training runs the SSD scan and the local attention as Triton kernels, which ONNX cannot hold.
`experiments/export_onnx.py` loads the same weights into the pure-PyTorch mixer
(`src/attentive_mamba/mamba2_reference.py`) with a loop-free form of the scan (`ssd_quadratic`, the SSD
"attention" form), so the graph takes any batch and length: waveform in, CTC log-probs out. It checks the export
against PyTorch (on 300 FLEURS dev uk clips: identical greedy output, WER 17.46 both) and writes an int8 model
(Linear weights only: quantizing the mel filterbank erases the features). The scan is quadratic in length: fine up
to about a minute of audio; cut longer recordings.

## Layout

| Path | Content |
|---|---|
| `src/attentive_mamba/attention.py`, `causal_conv.py`, `triton_attention.py` | channel-wise local attention |
| `src/attentive_mamba/mamba2.py`, `mamba2_reference.py` | Attentive Mamba2 mixer (CUDA) / pure PyTorch |
| `src/attentive_mamba/attention_baselines.py`, `encoder.py` | Conformer block with the Mamba mixer |
| `src/attentive_mamba/{frontend,ctc,data,train,evaluate}.py` | recogniser, tags, code-switch mixing, training |
| `src/attentive_mamba/lm.py` | KenLM beam search (flashctc) |
| `experiments/` | data preparation, run queues, LM evaluation, ONNX export, long input |
| `configs/` | the trained configurations, including the 1313 h controls (Conformer, Mamba2 mixer, no tags, 37M) |
| `results/` | logs and scores of the published runs |

This repository was split from [PositiveLoss/attentive-mamba](https://github.com/PositiveLoss/attentive-mamba),
which implements the Attentive Mamba block and compares it with Mamba2 on LibriSpeech.

## Acknowledgements

The models were trained on a server provided by Dmytro Chaplynskyi ([lang-uk](https://lang.org.ua/en/)).

## License

MIT, see [LICENSE](LICENSE), except:
- `src/attentive_mamba/mamba2.py` and `mamba2_reference.py` contain portions adapted from
  [Mamba](https://github.com/state-spaces/mamba) by Tri Dao and Albert Gu, Apache 2.0
  ([copy](LICENSES/Apache-2.0-mamba.txt));
- `src/attentive_mamba/lm.py` is adapted from `lm/decode_lm.py` of
  [speech-uk/w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6), Apache 2.0.

The changes are stated at the top of each file. Training data: YODAS (CC BY 4.0) via speech-uk/yodas-tinyasr;
evaluation: [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0).
