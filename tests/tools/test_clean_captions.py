import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import clean_captions as cc  # noqa: E402


@pytest.mark.parametrize("before,after", [
    ("michelle: ohhhh ok, ok! well, i have zinfandel right here.", "ohhhh ok, ok! well, i have zinfandel right here."),
    (">> magan: it will be great. we have a question from joan.", "it will be great. we have a question from joan."),
    ("king claudius: i don't mean to laertes: i said wait!", "i don't mean to laertes: i said wait!"),
    ("q: what’s the arts response initiative?", "what’s the arts response initiative?"),
    ("j: my first real experience with improv", "my first real experience with improv"),
    ("dre: introduce yourself, name and role at cymaspace.", "introduce yourself, name and role at cymaspace."),
    (">> does not mean i'm deaf.", "does not mean i'm deaf."),
    ("the biggest change: no more swimsuit competition.", "the biggest change: no more swimsuit competition."),
    ("the meeting is at 10:30 today.", "the meeting is at 10:30 today."),
    ("00:00 is midnight.", "00:00 is midnight."),
    ("here are your top stories for today.", "here are your top stories for today."),
    ("note:this has no space", "note:this has no space"),
])
def test_strip_label(before, after):
    assert cc.strip_label(before) == after


def test_manifests(tmp_path):
    rows = [{"id": "a", "text": "nora: yes!", "num_frames": 5}, {"id": "b", "text": "hello everyone.", "num_frames": 5},
            {"id": "c", "text": ">> ", "num_frames": 5}]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cc.main(["--manifest", str(tmp_path / "train.jsonl"), "--out-dir", str(tmp_path / "clean")])
    out = [json.loads(l) for l in open(tmp_path / "clean" / "train.jsonl")]
    assert [o["text"] for o in out] == ["yes!", "hello everyone."]
    assert len((tmp_path / "clean" / "changes.csv").read_text().strip().splitlines()) == 3   # header + 2 changes
