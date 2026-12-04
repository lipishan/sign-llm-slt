import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import restore_digits as rd  # noqa: E402

SRT = "﻿1\r\n00:01:02,729 --> 00:01:10,170\r\n16 states only permit certain voters to request an absentee\r\n\r\n" \
      "2\r\n00:01:10,170 --> 00:01:23,650\r\n<i>ballot by mail</i>, based on an \"excuse\" of why that voter can't make it to the polls\r\n\r\n" \
      "3\r\n00:08:19,116 --> 00:08:25,116\r\nSo these are the 2 key elements to deaf culture.\r\n\r\n" \
      "4\r\n00:09:00,000 --> 00:09:04,000\r\nWelcome to Sign1News.\r\n"


def test_restore_real_examples():
    assert rd.restore("so these are the 0 key elements to deaf culture.",
                      "So these are the 2 key elements to deaf culture.") == ("so these are the 2 key elements to deaf culture.", "restored")
    assert rd.restore("welcome to sign0news.", "Welcome to Sign1News.")[0] == "welcome to sign1news."
    assert rd.restore("in 0000 there were 00 states", "In 2020 there were 16 states")[0] == "in 2020 there were 16 states"


def test_restore_not_found_and_ambiguous():
    assert rd.restore("a totally different 0 sentence", "Nothing like it 5") == (None, "not_found")
    assert rd.restore("0 people", "1 people came, then 2 people left") == (None, "ambiguous")
    assert rd.restore("0 people", "1 people came, then 1 people left") == ("1 people", "restored")   # same digits: fine


def test_parse_srt():
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "Nd6Hu3JuOlU.en.srt")
    open(p, "w", encoding="utf-8").write(SRT)
    cues = rd.parse_srt(p)
    assert len(cues) == 4 and abs(cues[0][0] - 62.729) < 1e-6 and cues[1][2].startswith("ballot by mail,")   # tags removed


def test_youtube_asl_manifest(tmp_path):
    (tmp_path / "srt" / "sub").mkdir(parents=True)
    (tmp_path / "srt" / "sub" / "Nd6Hu3JuOlU.en.srt").write_text(SRT, encoding="utf-8")
    rows = [
        {"id": "Nd6Hu3JuOlU-00:01:02.729-00:01:23.650", "text": "00 states only permit certain voters to request an absentee ballot by mail, based on an \"excuse\" of why that voter can't make it to the polls", "num_frames": 600},
        {"id": "Nd6Hu3JuOlU-00:08:19.116-00:08:25.116", "text": "so these are the 0 key elements to deaf culture.", "num_frames": 180},
        {"id": "Nd6Hu3JuOlU-00:09:00.000-00:09:04.000", "text": "hello there.", "num_frames": 120},          # no "0": untouched
        {"id": "XXXXXXXXXXX-00:00:01.000-00:00:02.000", "text": "0 cats", "num_frames": 30},               # no .srt
    ]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rd.main(["--srt-dir", str(tmp_path / "srt"), "--manifest", str(tmp_path / "train.jsonl"), "--out-dir", str(tmp_path / "out")])
    out = [json.loads(l) for l in open(tmp_path / "out" / "train.jsonl")]
    assert out[0]["text"].startswith("16 states only permit") and out[0]["text"].endswith("make it to the polls")
    assert out[1]["text"] == "so these are the 2 key elements to deaf culture."
    assert out[2]["text"] == "hello there." and out[3]["text"] == "0 cats" and len(out) == 4
    status = {r["id"][:11] + r["id"][-6:]: r["status"] for r in csv.DictReader(open(tmp_path / "out" / "changes.csv"))}
    assert sorted(status.values()) == ["no_source", "restored", "restored"]


def test_openasl_tsv(tmp_path):
    tsv = tmp_path / "openasl-v1.0.tsv"
    tsv.write_text("vid\tyid\tstart\tend\traw-text\ttokenized-text\tgloss\tsplit\n"
                   "ddiHrN-4k3o-00:03:36.319-00:03:45.120\tddiHrN-4k3o\t00:03:36.319\t00:03:45.120\tHe was 25 years old.\the was 00 years old\t\ttest\n")
    (tmp_path / "test.jsonl").write_text(json.dumps({"id": "ddiHrN-4k3o-00:03:36.319-00:03:45.120",
                                                     "text": "he was 00 years old.", "num_frames": 9}) + "\n")
    rd.main(["--tsv", str(tsv), "--manifest", str(tmp_path / "test.jsonl"), "--out-dir", str(tmp_path / "out")])
    assert json.loads(open(tmp_path / "out" / "test.jsonl").readline())["text"] == "he was 25 years old."


def test_openasl_tokenized_text(tmp_path):
    tsv = tmp_path / "openasl-v1.0.tsv"
    tsv.write_text("vid\tyid\tstart\tend\traw-text\ttokenized-text\tgloss\tsplit\n"
                   "a-b\tx\t0\t1\tOn May 3, 1989, I sat down in the superintendent's office.\t"
                   "on may 3, 1989 i sat down in the superintendent 's office\t\ttrain\n")
    (tmp_path / "train.jsonl").write_text(json.dumps({"id": "a-b", "num_frames": 9,
                                                      "text": "on may 0, 0000 i sat down in the superintendent 's office"}) + "\n")
    rd.main(["--tsv", str(tsv), "--manifest", str(tmp_path / "train.jsonl"), "--out-dir", str(tmp_path / "out")])
    assert json.loads(open(tmp_path / "out" / "train.jsonl").readline())["text"] == \
        "on may 3, 1989 i sat down in the superintendent 's office"
