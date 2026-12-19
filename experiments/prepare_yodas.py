"""Download a speech-uk/yodas-tinyasr-* dataset and FLEURS (uk, ru, en) and write FLAC files plus manifests.

Usage: prepare_yodas.py OUT_ROOT [REPO] [--no-fleurs]   (REPO defaults to speech-uk/yodas-tinyasr-50h)

Only ``selected`` clips are kept, with their ``transcript``. Parquet shards are downloaded one at a time and
deleted once their clips are written, so the disk never holds more than one shard. Videos are split into
train / dev / test by a hash of ``recording_id`` (2% dev, 2% test per language), never by clip, so no speaker
or recording crosses the split. FLEURS dev and test are written as an out-of-domain set.

Manifests: OUT_ROOT/{train,dev,test}.jsonl and OUT_ROOT/fleurs-{dev,test}.jsonl, one JSON object per clip:
{id, path (relative to OUT_ROOT), seconds, text, language, recording_id, start}.
Safe to re-run: finished shards are listed in OUT_ROOT/done.txt.
"""

import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

DEFAULT_REPO = "speech-uk/yodas-tinyasr-50h"
FLEURS = {"uk": "uk_ua", "ru": "ru_ru", "en": "en_us"}
COLUMNS = ["clip_id", "audio", "duration", "language", "recording_id", "start", "selected", "transcript"]


def split_of(recording_id: str) -> str:
    h = int(hashlib.sha256(recording_id.encode()).hexdigest()[:8], 16) % 100
    return "dev" if h < 2 else "test" if h < 4 else "train"


def write_flac(root: Path, rel: str, data: bytes) -> float:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr != 16000:
        raise ValueError(f"{rel}: sample rate {sr}")
    tmp = path.with_suffix(".tmp.flac")
    sf.write(tmp, wav, 16000)
    tmp.rename(path)
    return len(wav) / 16000


def yodas(root: Path, cache: Path, repo: str):
    done_file = root / "done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    shards = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    for k, shard in enumerate(shards):
        if shard in done:
            continue
        local = hf_hub_download(repo, shard, repo_type="dataset", local_dir=cache)
        rows = []
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=256, columns=COLUMNS):
            for r in batch.to_pylist():
                if not r["selected"] or not (r["transcript"] or "").strip():
                    continue
                rel = f"{r['language']}/{r['recording_id']}/{r['clip_id']}.flac"
                seconds = write_flac(root, rel, r["audio"]["bytes"])
                rows.append(
                    dict(
                        id=r["clip_id"],
                        path=rel,
                        seconds=round(seconds, 4),
                        text=r["transcript"].strip(),
                        language=r["language"],
                        recording_id=r["recording_id"],
                        start=r["start"],
                    )
                )
        by_split: dict[str, list[str]] = {}
        for r in rows:
            by_split.setdefault(split_of(r["recording_id"]), []).append(json.dumps(r, ensure_ascii=False) + "\n")
        for split, lines in by_split.items():
            with open(root / f"{split}.jsonl", "a") as f:
                f.writelines(lines)
        with open(done_file, "a") as f:
            f.write(shard + "\n")
        os.remove(local)
        print(f"{k + 1}/{len(shards)} {shard}: {len(rows)} clips", flush=True)


def fleurs(root: Path, cache: Path):
    for split, name in (("dev", "validation"), ("test", "test")):
        out = root / f"fleurs-{split}.jsonl"
        if out.exists():
            continue
        lines = []
        for lang, code in FLEURS.items():
            local = hf_hub_download(
                "google/fleurs",
                f"parquet-data/{code}/{name}-00000-of-00001.parquet",
                repo_type="dataset",
                local_dir=cache,
            )
            t = pq.read_table(local)
            for r in t.to_pylist():
                audio = r["audio"]
                cid = f"fleurs_{code}_{split}_{r['id']}_{Path(audio['path']).stem}"
                rel = f"fleurs/{code}/{split}/{cid}.flac"
                seconds = write_flac(root, rel, audio["bytes"])
                lines.append(
                    json.dumps(
                        dict(
                            id=cid,
                            path=rel,
                            seconds=round(seconds, 4),
                            text=r["raw_transcription"].strip(),
                            language=lang,
                            recording_id=cid,
                            start=0.0,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            os.remove(local)
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(lines))
        tmp.rename(out)
        print(f"fleurs {split}: {len(lines)} clips", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = Path(args[0])
    cache = root / "_download"
    root.mkdir(parents=True, exist_ok=True)
    if "--no-fleurs" not in sys.argv:
        fleurs(root, cache)
    yodas(root, cache, args[1] if len(args) > 1 else DEFAULT_REPO)
    print("done", flush=True)
