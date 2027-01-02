"""Read-only check: do our manifests and stream files give each caption the same video as ECHO's?

Control A (SHuBERT's normal one-pass use) is no better than our model, so what both share is checked first:
the caption -> clip -> stream file chain. ECHO's data is on another system, so each side writes a small
fingerprint file (per clip: caption, frame count, and per SHuBERT input shape, mean, std and a few values of
the first and last frame), and the comparison runs on the two fingerprint files. Only numpy is needed, so this
single file can be copied to the ECHO system as it is.

  1. here (our system):
     python tools/compare_with_echo_data.py ours --manifest data/llm/ytasl_fixed_merged/valid.jsonl \\
         --feat-root /mnt/pub2/features/SL/ytasl --num-clips 300 --out feature_checks/fp_ours_ytasl.json
  2. on the ECHO system (in the ECHO repo folder), with fp_ours_ytasl.json copied there:
     python3 compare_with_echo_data.py echo --ours-fp fp_ours_ytasl.json \\
         --echo-list data-bin/ytasl/lists_clean/ytasl_valid.jsonl --echo-streams data-bin/ytasl/ytasl/streams.csv \\
         --out fp_echo_ytasl.json
     (no streams.csv: --echo-feat-root <folder of ECHO's <id>.npz files> instead of --echo-streams)
  3. here, with fp_echo_ytasl.json copied back:
     python tools/compare_with_echo_data.py compare --ours-fp feature_checks/fp_ours_ytasl.json \\
         --echo-fp feature_checks/fp_echo_ytasl.json

Step 2 also fingerprints ECHO's other clips of the same videos, so step 3 can tell whether one of our files
equals ECHO's file of a NEIGHBOURING clip (a caption paired with another clip's video gives on-topic but
wrong translations).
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
NVAL = 6


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip().lower()


def fingerprint(arrs):
    fp = {}
    for k in KEYS:
        if k not in arrs:
            fp[k] = None
            continue
        a = np.asarray(arrs[k], dtype=np.float64)
        a = a.reshape(len(a), -1)
        fp[k] = {"shape": list(a.shape), "mean": float(a.mean()), "std": float(a.std()),
                 "first": a[0, :NVAL].tolist(), "last": a[-1, :NVAL].tolist()}
    return fp


def fp_same(a, b, tol):
    for k in KEYS:
        x, y = a.get(k), b.get(k)
        if x is None or y is None or x["shape"] != y["shape"]:
            return False
        vx = np.array([x["mean"], x["std"]] + x["first"] + x["last"])
        vy = np.array([y["mean"], y["std"]] + y["first"] + y["last"])
        if not np.allclose(vx, vy, rtol=tol, atol=tol):
            return False
    return True


def read_jsonl(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out.setdefault(r["id"], r)
    return out


def progress(n, total, t0, state, label):
    if time.time() - state[0] > 15 or n == total:
        state[0] = time.time()
        print(f"  {label}: {n}/{total} clips ({(state[0] - t0) / n:.2f} s/clip)", flush=True)


def cmd_ours(a):
    rows = read_jsonl(a.manifest)
    ids = sorted(rows)
    random.Random(a.seed).shuffle(ids)
    ids = ids[:a.num_clips]
    clips, t0, st = {}, time.time(), [0.0]
    for n, i in enumerate(ids, 1):
        r = {"text": rows[i]["text"]}
        try:
            with np.load(os.path.join(a.feat_root, i + ".npz")) as z:
                r["keys"] = list(z.files)
                r["fp"] = fingerprint({k: z[k] for k in KEYS if k in z.files})
        except Exception as e:  # noqa: BLE001 (report and go on)
            r["error"] = repr(e)
        clips[i] = r
        progress(n, len(ids), t0, st, "ours")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"side": "ours", "manifest": a.manifest, "feat_root": a.feat_root, "clips": clips},
              open(a.out, "w"), ensure_ascii=False)
    print(f"{len(clips)} clips fingerprinted -> {a.out} (copy this file to the ECHO system)")


def load_echo(row):
    if row.get("npz"):
        with np.load(row["npz"]) as z:
            return {k: z[k] for k in KEYS}
    return {k: np.load(row[ECHO_NPY[k]]) for k in KEYS}


def cmd_echo(a):
    ours = json.load(open(a.ours_fp))["clips"]
    lst = read_jsonl(a.echo_list)
    es = {}
    if a.echo_streams:
        base = os.path.dirname(os.path.abspath(a.echo_streams))
        with open(a.echo_streams) as f:
            for r in csv.DictReader(f):
                for c in ("npz", "face", "hand1", "hand2", "body"):
                    if r.get(c):
                        r[c] = r[c] if os.path.isabs(r[c]) else os.path.join(base, r[c])
                es[r["id"]] = r
    else:                                                # a folder of <id>.npz (no streams.csv)
        for i in lst:
            path = os.path.join(a.echo_feat_root, i + ".npz")
            if os.path.exists(path):
                es[i] = {"npz": path}
    shared = [i for i in ours if i in es]
    print(f"our fingerprints {len(ours)}, in ECHO's streams.csv: {len(shared)}, in ECHO's list: "
          f"{sum(i in lst for i in ours)}", flush=True)
    print("id examples | ours:", list(ours)[:3], "| ECHO:", list(es)[:3], flush=True)
    videos = {i[:11] for i in shared}
    todo = sorted(i for i in es if i[:11] in videos)     # the shared clips and their neighbours
    clips, t0, st = {}, time.time(), [0.0]
    for n, i in enumerate(todo, 1):
        r = {"text": lst[i]["text"] if i in lst else None,
             "start": lst.get(i, {}).get("start"), "end": lst.get(i, {}).get("end")}
        try:
            r["fp"] = fingerprint(load_echo(es[i]))
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)
        clips[i] = r
        progress(n, len(todo), t0, st, "ECHO")
    json.dump({"side": "echo", "list": a.echo_list, "streams": a.echo_streams, "clips": clips},
              open(a.out, "w"), ensure_ascii=False)
    print(f"{len(clips)} ECHO clips fingerprinted ({len(shared)} shared + neighbours) -> {a.out} (copy it back)")


def cmd_compare(a):
    ours = json.load(open(a.ours_fp))["clips"]
    echo = json.load(open(a.echo_fp))["clips"]
    by_video = {}
    for i in echo:
        by_video.setdefault(i[:11], []).append(i)
    res = []
    for i, o in ours.items():
        if i not in echo or "fp" not in o or "fp" not in echo[i]:
            continue
        e = echo[i]
        r = {"id": i, "caption_same": e["text"] is not None and norm(o["text"]) == norm(e["text"]),
             "frames_ours": o["fp"]["face"]["shape"][0] if o["fp"].get("face") else None,
             "frames_echo": e["fp"]["face"]["shape"][0], "values_same": fp_same(o["fp"], e["fp"], a.tol),
             "ours_text": o["text"], "echo_text": e["text"]}
        try:                                             # frames per second of the clip's time span in ECHO's list
            r["frames_per_s"] = round(r["frames_ours"] / (float(e["end"]) - float(e["start"])), 2)
        except (TypeError, ValueError, ZeroDivisionError, KeyError):
            pass
        if not r["values_same"]:
            r["ours_equals_echo_clip"] = next((j for j in by_video.get(i[:11], [])
                                               if j != i and "fp" in echo[j] and fp_same(o["fp"], echo[j]["fp"], a.tol)),
                                              None)
        res.append(r)
    summary = {"our_clips": len(ours), "compared": len(res),
               "caption_same": sum(r["caption_same"] for r in res),
               "frames_same": sum(r["frames_ours"] == r["frames_echo"] for r in res),
               "values_same": sum(r["values_same"] for r in res),
               "ours_equals_another_echo_clip": sum(bool(r.get("ours_equals_echo_clip")) for r in res)}
    fps = [r["frames_per_s"] for r in res if "frames_per_s" in r]
    if fps:                                              # same for every clip if files and time spans agree
        summary["our_frames_per_second_of_echo_span"] = {"clips": len(fps), "min": min(fps),
                                                         "median": float(np.median(fps)), "max": max(fps)}
    print(json.dumps(summary, indent=1))
    for r in [r for r in res if not (r["caption_same"] and r["values_same"])][:8]:
        show = {k: r[k] for k in r if k not in ("ours_text", "echo_text")}
        if not r["caption_same"]:
            show.update(ours_text=r["ours_text"], echo_text=r["echo_text"])
        print(json.dumps(show, ensure_ascii=False))
    if a.out:
        json.dump({"summary": summary, "clips": res}, open(a.out, "w"), indent=1, ensure_ascii=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ours")
    o.add_argument("--manifest", required=True)
    o.add_argument("--feat-root", required=True)
    o.add_argument("--num-clips", type=int, default=300)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--out", required=True)
    e = sub.add_parser("echo")
    e.add_argument("--ours-fp", required=True)
    e.add_argument("--echo-list", required=True)
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--echo-streams", help="ECHO's streams.csv")
    g.add_argument("--echo-feat-root", help="or: the folder of ECHO's <id>.npz stream files")
    e.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--ours-fp", required=True)
    c.add_argument("--echo-fp", required=True)
    c.add_argument("--tol", type=float, default=1e-4)
    c.add_argument("--out", default=None)
    a = p.parse_args(argv)
    {"ours": cmd_ours, "echo": cmd_echo, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
