"""tools/review_dataset.py on synthetic manifests and feature files."""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import review_dataset as rd  # noqa: E402


def item(i, text, start=0.0, dur=3.0):
    def ts(x):
        return f"00:{int(x // 60):02d}:{x % 60:06.3f}"
    return {"id": f"vid{i:08d}-{ts(start)}-{ts(start + dur)}", "text": text, "num_frames": int(dur * 30)}


def args(**kw):
    import argparse
    d = dict(max_wps=5.0, min_wps=0.3, min_visible=0.3, min_moving=0.2, max_edge=0.3, move_thresh=0.004)
    d.update(kw)
    return argparse.Namespace(**d)


def test_parse_id():
    assert rd.parse_id("7xpeNMA_H30-00:00:24.740-00:00:26.420")[0] == "7xpeNMA_H30"
    assert abs(rd.parse_id("--6bmFM9wT4-00:00:11.220-00:00:14.500")[1] - 3.28) < 1e-9
    assert rd.parse_id("bad id") == (None, None)


def test_caption_flags():
    f = lambda text, dur=3.0: rd.caption_stats(item(0, text, dur=dur))["flags"]  # noqa: E731
    assert f("here are your top stories for today.") == []
    assert "very_short_caption" in f("yes.")
    assert "too_many_words_for_clip" in f("one two three four five six seven eight nine ten", dur=1.0)
    assert "too_few_words_for_clip" in f("hello there", dur=20.0)
    assert "non_speech_marker" in f("[music] playing") and "non_speech_marker" in f("♪ la la ♪")
    assert "url" in f("visit www.example.com today")
    assert "speaker_label" in f("john: hello everyone today")
    assert "masked_digits" in f("welcome to sign0news.") and "masked_digits" in f("in 0000 it happened")
    assert "non_english_characters" in f("привет как дела друзья")


def write_feats(folder, cid, T=60, visible=1.0, moving=True, start_idle=0):
    found = np.zeros((T, 5), bool)
    found[: int(T * visible), 1] = True
    found[:, 2] = True
    box = np.full((T, 4), np.nan)
    for t in range(T):
        x = 0.4 + (0.02 * np.sin(t) if moving and t >= start_idle else 0.0)
        box[t] = [x, 0.4, x + 0.1, 0.5]
    np.savez(os.path.join(folder, cid + ".npz"), found=found, left_hand_box=box, right_hand_box=box)


def test_activity():
    import tempfile
    d = tempfile.mkdtemp()
    write_feats(d, "a")
    a = rd.activity_stats(os.path.join(d, "a.npz"))
    assert a["hands_visible"] == 1.0 and a["hands_moving"] > 0.7 and rd.activity_flags(a) == []
    write_feats(d, "b", visible=0.2)
    assert "hands_mostly_not_visible" in rd.activity_flags(rd.activity_stats(os.path.join(d, "b.npz")))
    write_feats(d, "c", moving=False)
    assert "little_hand_motion" in rd.activity_flags(rd.activity_stats(os.path.join(d, "c.npz")))
    write_feats(d, "e", start_idle=30)
    assert "inactive_start" in rd.activity_flags(rd.activity_stats(os.path.join(d, "e.npz")))


def test_end_to_end(tmp_path):
    feats, ref_feats = tmp_path / "f", tmp_path / "rf"
    feats.mkdir(); ref_feats.mkdir()
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
    items = [item(i, f"sentence {words[i % 10]} {words[i // 10]} about the news today") for i in range(40)]
    items += [item(40 + i, "thank you.") for i in range(25)]               # repeated caption
    items += [item(70, "[music]"), item(71, "welcome to sign0news.")]
    for it in items:
        write_feats(str(feats), it["id"], visible=0.1 if it["text"] == "[music]" else 1.0)
    ref = [item(100 + i, "a clean reference caption here") for i in range(10)]
    for it in ref:
        write_feats(str(ref_feats), it["id"])
    for name, rows in (("m.jsonl", items), ("r.jsonl", ref)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    rd.main(["--manifest", str(tmp_path / "m.jsonl"), "--features", str(feats), "--video-dir", "/videos",
             "--reference-manifest", str(tmp_path / "r.jsonl"), "--reference-features", str(ref_feats),
             "--num-feature-clips", "all", "--spot-check", "10", "--out", str(out)])
    s = json.load(open(out / "summary.json"))["dataset"]
    assert s["clips"] == 67 and s["flags"]["repeated_caption"]["clips"] == 25
    assert s["flags"]["non_speech_marker"]["clips"] == 1 and s["flags"]["masked_digits"]["clips"] == 1
    assert s["flags"]["hands_mostly_not_visible"]["clips"] == 1
    sc = list(csv.DictReader(open(out / "spot_check.csv")))
    assert len(sc) == 10 and sum(bool(r["flags"]) for r in sc) == 5
    assert sc[0]["video_path"].startswith("/videos/") and "your_judgement" in sc[0]
    report = (out / "report.md").read_text()
    assert "OpenASL" in report and "repeated_caption" in report
