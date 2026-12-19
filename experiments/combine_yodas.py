"""Merge yodas-tinyasr roots made by prepare_yodas.py into one root of symlinks and manifests.

Usage: combine_yodas.py OUT_ROOT NAME=ROOT ...   (the first root also supplies FLEURS, dev and test)

OUT_ROOT/NAME links to each ROOT and manifest paths get the NAME/ prefix. train.jsonl joins every root's train split
(clips seen before are dropped by id); dev.jsonl, test.jsonl and fleurs-*.jsonl come from the first root only, so
scores stay comparable with models trained on it, and {dev,test}-all.jsonl join every root's. All roots share
prepare_yodas.py's split by a hash of recording_id, so no recording is in one root's train and another's dev or test.
train-{uk,ru,en}.jsonl are the per-language parts of train.jsonl.
"""

import json
import sys
from pathlib import Path


def read(root: Path, name: str, split: str) -> list[dict]:
    path = root / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [dict(r, path=f"{name}/{r['path']}") for r in rows]


def write(out: Path, split: str, rows: list[dict]):
    tmp = out / f"{split}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(out / f"{split}.jsonl")
    hours = sum(r["seconds"] for r in rows) / 3600
    print(f"{split}: {len(rows)} clips, {hours:.1f} h", flush=True)


def main():
    out = Path(sys.argv[1])
    roots = [(n, Path(p).resolve()) for n, p in (a.split("=", 1) for a in sys.argv[2:])]
    out.mkdir(parents=True, exist_ok=True)
    for name, root in roots:
        link = out / name
        if not link.is_symlink():
            link.symlink_to(root)
    for split in ("train", "dev", "test"):
        seen, rows = set(), []
        for name, root in roots:
            for r in read(root, name, split):
                if r["id"] not in seen:
                    seen.add(r["id"])
                    rows.append(r)
        write(out, split if split == "train" else f"{split}-all", rows)
        if split == "train":
            for lang in ("uk", "ru", "en"):
                write(out, f"train-{lang}", [r for r in rows if r["language"] == lang])
    name, root = roots[0]
    for split in ("dev", "test", "fleurs-dev", "fleurs-test"):
        write(out, split, read(root, name, split))


if __name__ == "__main__":
    main()
