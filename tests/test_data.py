import random

from attentive_mamba.data import pack_consecutive


def items():
    rng = random.Random(1)
    out = []
    for spk, ch in [("1", "10"), ("1", "11"), ("2", "20")]:
        for u in range(40):
            out.append(
                dict(id=f"{spk}-{ch}-{u:04d}", path=f"{spk}/{ch}/{u}.flac", seconds=rng.uniform(1, 17), text=f"W{u}")
            )
    return out


def test_packing_keeps_audio_and_order_within_chapters():
    src = items()
    out = pack_consecutive(src, 0.5, 60.0, seed=0)
    assert any("paths" in o for o in out) and any("paths" not in o for o in out)
    flat = [p for o in out for p in o.get("paths", [o.get("path")])]
    assert flat == [i["path"] for i in sorted(src, key=lambda i: i["id"])]  # every utterance once, in order
    by_path = {i["path"]: i for i in src}
    for o in out:
        parts = [by_path[p] for p in o.get("paths", [o.get("path")])]
        assert len({p["id"].rsplit("-", 1)[0] for p in parts}) == 1  # never across chapters
        assert o["text"] == " ".join(p["text"] for p in parts)
        assert abs(o["seconds"] - sum(p["seconds"] for p in parts)) < 1e-9
        assert len(parts) == 1 or o["seconds"] <= 60.0


def test_packing_is_deterministic_and_off_by_default():
    src = items()
    assert pack_consecutive(src, 0.5, 60.0, seed=3) == pack_consecutive(src, 0.5, 60.0, seed=3)
    assert pack_consecutive(src, 0.0, 60.0, seed=3) is src
