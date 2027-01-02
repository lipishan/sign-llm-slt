"""Read-only check: do our manifests and stream files give each caption the same video as ECHO's?

Control A (SHuBERT's normal one-pass use) is no better than our model, so what both share is checked first:
the caption -> clip -> stream file chain. For clips present in both (matched by id), this compares
  caption   ours vs ECHO's (lowercased, spaces normalized)
  frames    frame count of our file vs ECHO's
  values    per SHuBERT input (face, left_hand, right_hand, body_posture): same shape? max |difference|?
and for clips whose values differ, whether our file equals ECHO's file of ANOTHER clip of the same video
(a caption paired with its neighbour's video would give on-topic but wrong translations).
Nothing is written except the report (--out).

    conda activate signllm310
    python tools/compare_with_echo_data.py --ours data/llm/ytasl_fixed_merged/valid.jsonl \\
        --feat-root /mnt/pub2/features/SL/ytasl \\
        --echo-list <ECHO>/data-bin/ytasl/lists_clean/ytasl_valid.jsonl \\
        --echo-streams <ECHO>/data-bin/ytasl/ytasl/streams.csv --num-clips 300 --out feature_checks/echo_compare_ytasl.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time

import numpy as np

KEYS = ("face", "left_hand", "right_hand", "body_posture")
ECHO_NPY = {"face": "face", "left_hand": "hand1", "right_hand": "hand2", "body_posture": "body"}


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip().lower()


def read_echo_streams(path):
    """streams.csv -> {id: row with absolute paths} (relative paths are relative to the csv's folder)."""
    base = os.path.dirname(os.path.abspath(path))
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            for c in ("npz", "face", "hand1", "hand2", "body", "file"):
                if r.get(c):
                    r[c] = r[c] if os.path.isabs(r[c]) else os.path.join(base, r[c])
            out[r["id"]] = r
    return out


def load_echo(row):
    if row.get("npz"):
        with np.load(row["npz"]) as z:
            return {k: np.asarray(z[k], dtype=np.float32) for k in KEYS}
    arr = {k: np.load(row[ECHO_NPY[k]]).astype(np.float32) for k in KEYS}
    return {k: v.reshape(len(v), -1) for k, v in arr.items()}


def load_ours(feat_root, i):
    with np.load(os.path.join(feat_root, i + ".npz")) as z:
        return {k: np.asarray(z[k], dtype=np.float32) for k in KEYS if k in z.files}, list(z.files)


def compare(a, b):
    res = {}
    for k in KEYS:
        if k not in a or k not in b:
            res[k] = "missing"
        elif a[k].shape != b[k].shape:
            res[k] = f"shape {a[k].shape} vs {b[k].shape}"
        else:
            res[k] = float(np.abs(a[k] - b[k]).max())
    return res


def same(c, tol):
    return all(isinstance(v, float) and v <= tol for v in c.values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", required=True, help="our manifest (.jsonl: id, text)")
    p.add_argument("--feat-root", required=True, help="our stream files: <feat-root>/<id>.npz")
    p.add_argument("--echo-list", required=True, help="ECHO's list (.jsonl: id, text, ...)")
    p.add_argument("--echo-streams", required=True, help="ECHO's streams.csv")
    p.add_argument("--num-clips", type=int, default=300)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    ours = {}
    for l in open(a.ours):
        if l.strip():
            r = json.loads(l)
            ours.setdefault(r["id"], r)
    echo = {}
    for l in open(a.echo_list):
        if l.strip():
            r = json.loads(l)
            echo.setdefault(r["id"], r)
    es = read_echo_streams(a.echo_streams)
    both = sorted(set(ours) & set(echo) & set(es))
    print(f"ours {len(ours)} clips, ECHO list {len(echo)}, ECHO streams {len(es)}; in all three: {len(both)}", flush=True)
    print("id examples | ours:", list(ours)[:3], "| ECHO:", list(echo)[:3], flush=True)
    if not both:
        raise SystemExit("no shared ids: the two id styles differ (see the examples above); send me this output")
    random.Random(a.seed).shuffle(both)
    both = both[:a.num_clips]
    by_video = {}
    for i in es:
        by_video.setdefault(i[:11], []).append(i)

    rows, t0, last = [], time.time(), 0.0
    for n, i in enumerate(both, 1):
        r = {"id": i, "caption_same": norm(ours[i]["text"]) == norm(echo[i]["text"]),
             "ours_text": ours[i]["text"], "echo_text": echo[i]["text"]}
        try:
            mine, keys = load_ours(a.feat_root, i)
            theirs = load_echo(es[i])
        except Exception as e:  # noqa: BLE001 (report and go on)
            r["error"] = repr(e)
            rows.append(r)
            continue
        r["our_keys"] = keys
        r["frames_ours"] = int(next(iter(mine.values())).shape[0]) if mine else None
        r["frames_echo"] = int(theirs["face"].shape[0])
        r["diff"] = compare(mine, theirs)
        r["values_same"] = same(r["diff"], a.tol)
        if not r["values_same"]:                       # our file = ECHO's file of another clip of this video?
            for j in by_video.get(i[:11], []):
                if j != i:
                    try:
                        if same(compare(mine, load_echo(es[j])), a.tol):
                            r["ours_equals_echo_clip"] = j
                            break
                    except Exception:  # noqa: BLE001
                        pass
        rows.append(r)
        if time.time() - last > 15 or n == len(both):
            last = time.time()
            print(f"  {n}/{len(both)} clips ({(last - t0) / n:.2f} s/clip)", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {
        "compared": len(rows), "errors": len(rows) - len(ok),
        "caption_same": sum(r["caption_same"] for r in rows),
        "frames_same": sum(r["frames_ours"] == r["frames_echo"] for r in ok),
        "values_same": sum(r["values_same"] for r in ok),
        "ours_equals_another_echo_clip": sum("ours_equals_echo_clip" in r for r in ok),
        "max_diff_per_key": {k: max((r["diff"][k] for r in ok if isinstance(r["diff"][k], float)), default=None)
                             for k in KEYS},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"summary": summary, "clips": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))
    bad = [r for r in ok if not (r["caption_same"] and r["values_same"])][:5]
    for r in bad:
        print(json.dumps({k: r[k] for k in ("id", "caption_same", "frames_ours", "frames_echo", "diff")}
                         | ({"ours_equals_echo_clip": r["ours_equals_echo_clip"]} if "ours_equals_echo_clip" in r else {})
                         | ({"ours_text": r["ours_text"], "echo_text": r["echo_text"]} if not r["caption_same"] else {})))
    print(f"report: {a.out}")


if __name__ == "__main__":
    main()
