"""Review a sign language translation dataset's segments and captions (e.g. YouTube-ASL).

Four checks, using only the manifest (clip id + caption) and the extracted feature files:
  1. captions: clip duration, caption length, words per second; flags for captions too
     long / too short for the clip, very short captions, non-speech markers ([music], ♪),
     URLs, speaker labels, non-English characters, masked digits ("sign0news"), and
     captions repeated across many clips;
  2. signing activity (from the feature files' detection flags and hand boxes): share of
     frames with a hand visible, share with a hand moving, and inactive time at the start
     and end of the clip (a sign that the caption's time range does not match the signing);
  3. the same numbers for a reference dataset (e.g. OpenASL), side by side;
  4. a spot-check list: random clips, half without flags and half with, to watch.

Writes <out>/report.md, <out>/clip_flags.csv and <out>/spot_check.csv.

Example:
    python tools/review_dataset.py \\
        --manifest data/llm/ytasl/train.jsonl --features /mnt/pub2/features/SL/ytasl \\
        --video-dir /mnt/pub/sign_language_datasets/original_datasets/YouTube-ASL/video-clips \\
        --reference-manifest data/llm/openasl/train.jsonl --reference-features /mnt/pub2/features/SL/openasl \\
        --out review_ytasl
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re

import numpy as np

ID_RE = re.compile(r"^(.{11})-(\d+):(\d\d):(\d\d(?:\.\d+)?)-(\d+):(\d\d):(\d\d(?:\.\d+)?)$")
NON_SPEECH_RE = re.compile(r"[\[\(]\s*(music|applause|laughter|laughs|silence|inaudible|no audio|sound)[^\]\)]*[\]\)]|♪|♫")
URL_RE = re.compile(r"https?://|www\.|\.com\b|\.org\b")
SPEAKER_RE = re.compile(r"^\s*[\w .'-]{1,25}:\s|^\s*>>")
MASKED_DIGIT_RE = re.compile(r"[a-z]0|0[a-z]|\b0+\b")
LEFT, RIGHT, FACE = 0, 1, 2           # columns of `found` in the feature files


def parse_id(clip_id):
    """'<11-char video id>-HH:MM:SS.mmm-HH:MM:SS.mmm' -> (video id, duration in seconds) or (None, None)."""
    m = ID_RE.match(clip_id)
    if not m:
        return None, None
    v, h0, m0, s0, h1, m1, s1 = m.groups()
    start = int(h0) * 3600 + int(m0) * 60 + float(s0)
    end = int(h1) * 3600 + int(m1) * 60 + float(s1)
    return v, end - start


def caption_stats(item, max_wps=5.0, min_wps=0.3):
    """Check 1 for one manifest item -> dict of numbers and a list of flags."""
    text = item["text"]
    words = text.split()
    vid, dur = parse_id(item["id"])
    letters = [c for c in text if c.isalpha()]
    non_ascii = sum(not c.isascii() for c in letters) / max(1, len(letters))
    r = {"id": item["id"], "video": vid, "duration": dur, "frames": item.get("num_frames"),
         "words": len(words), "wps": (len(words) / dur) if dur else None, "text": text}
    flags = []
    if len(words) <= 1:
        flags.append("very_short_caption")
    if r["wps"] is not None and r["wps"] > max_wps:
        flags.append("too_many_words_for_clip")
    if r["wps"] is not None and r["wps"] < min_wps:
        flags.append("too_few_words_for_clip")
    if NON_SPEECH_RE.search(text.lower()):
        flags.append("non_speech_marker")
    if URL_RE.search(text.lower()):
        flags.append("url")
    if SPEAKER_RE.search(text):
        flags.append("speaker_label")
    if non_ascii > 0.2:
        flags.append("non_english_characters")
    if MASKED_DIGIT_RE.search(text.lower()):
        flags.append("masked_digits")
    if dur is None:
        flags.append("unparsed_id")
    r["flags"] = flags
    return r


def activity_stats(npz_path, move_thresh=0.004):
    """Check 2 for one clip -> share of frames with a hand visible / moving, and the inactive
    share at the start and end. A hand counts as moving when its box centre moves more than
    `move_thresh` (fraction of the signer crop) since the previous frame where it was found."""
    z = np.load(npz_path)
    found = z["found"].astype(bool)
    T = len(found)
    if T == 0:
        return None
    moving = np.zeros(T, bool)
    for col, key in ((LEFT, "left_hand_box"), (RIGHT, "right_hand_box")):
        box = z[key].astype(np.float64)
        c = np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
        ok = found[:, col] & np.isfinite(c).all(1)
        prev = None
        for t in range(T):
            if ok[t]:
                if prev is not None and np.linalg.norm(c[t] - c[prev]) / (t - prev) > move_thresh:
                    moving[t] = True
                prev = t
    visible = found[:, LEFT] | found[:, RIGHT]
    active = visible & moving
    idx = np.flatnonzero(active)
    lead = (idx[0] / T) if len(idx) else 1.0
    trail = ((T - 1 - idx[-1]) / T) if len(idx) else 1.0
    return {"hands_visible": float(visible.mean()), "hands_moving": float(active.mean()),
            "face_visible": float(found[:, FACE].mean()), "inactive_start": float(lead),
            "inactive_end": float(trail)}


def activity_flags(a, min_visible=0.3, min_moving=0.2, max_edge=0.3):
    flags = []
    if a is None:
        return ["no_feature_file"]
    if a["hands_visible"] < min_visible:
        flags.append("hands_mostly_not_visible")
    if a["hands_moving"] < min_moving:
        flags.append("little_hand_motion")
    if a["inactive_start"] > max_edge:
        flags.append("inactive_start")
    if a["inactive_end"] > max_edge:
        flags.append("inactive_end")
    return flags


def review(items, features=None, num_feature_clips=None, seed=0, repeat_min=20, args=None):
    """Checks 1 and 2 for a dataset -> (per-clip rows, summary dict)."""
    rows = [caption_stats(it, args.max_wps, args.min_wps) for it in items]
    counts = collections.Counter(r["text"].strip().lower() for r in rows)
    for r in rows:
        if counts[r["text"].strip().lower()] >= repeat_min:
            r["flags"].append("repeated_caption")
    with_act = []
    if features:
        have = {e.name[:-4] for e in os.scandir(features) if e.name.endswith(".npz") and not e.name.endswith(".partial.npz")}
        cand = [r for r in rows if r["id"] in have]
        if num_feature_clips and num_feature_clips < len(cand):
            cand = random.Random(seed).sample(cand, num_feature_clips)
        for r in cand:
            try:
                a = activity_stats(os.path.join(features, r["id"] + ".npz"), args.move_thresh)
            except Exception:
                a = None
            r["activity"] = a
            r["flags"] += activity_flags(a, args.min_visible, args.min_moving, args.max_edge)
            with_act.append(r)
    return rows, summarize(rows, with_act, counts)


def _pct(xs, ps=(5, 25, 50, 75, 95)):
    xs = np.asarray([x for x in xs if x is not None], dtype=np.float64)
    return {f"p{p}": round(float(np.percentile(xs, p)), 3) for p in ps} if len(xs) else {}


def summarize(rows, with_act, counts):
    n = len(rows)
    flag_counts = collections.Counter(f for r in rows for f in set(r["flags"]))
    act_n = len(with_act)
    return {
        "clips": n,
        "videos": len({r["video"] for r in rows if r["video"]}),
        "duration_s": _pct([r["duration"] for r in rows]),
        "words": _pct([r["words"] for r in rows]),
        "words_per_second": _pct([r["wps"] for r in rows]),
        "clips_with_activity_check": act_n,
        "hands_visible": _pct([r["activity"]["hands_visible"] for r in with_act if r.get("activity")]),
        "hands_moving": _pct([r["activity"]["hands_moving"] for r in with_act if r.get("activity")]),
        "inactive_start": _pct([r["activity"]["inactive_start"] for r in with_act if r.get("activity")]),
        "inactive_end": _pct([r["activity"]["inactive_end"] for r in with_act if r.get("activity")]),
        "flags": {f: {"clips": c, "share": round(c / (act_n if f in ACTIVITY_FLAGS else n), 4)}
                  for f, c in flag_counts.most_common()},
        "most_repeated_captions": [[t, c] for t, c in counts.most_common(15)],
        "clips_with_any_flag": sum(bool(r["flags"]) for r in rows),
    }


ACTIVITY_FLAGS = {"no_feature_file", "hands_mostly_not_visible", "little_hand_motion", "inactive_start", "inactive_end"}


def spot_check(rows, video_dir, n=50, seed=0):
    """Half clips without flags, half with (spread over flag types)."""
    rng = random.Random(seed)
    checked = [r for r in rows if "activity" in r] or rows
    clean = [r for r in checked if not r["flags"]]
    flagged = [r for r in checked if r["flags"]]
    pick = rng.sample(clean, min(len(clean), n // 2))
    by_flag = collections.defaultdict(list)
    for r in flagged:
        by_flag[rng.choice(r["flags"])].append(r)
    want = n - len(pick)
    while want > 0 and any(by_flag.values()):
        for f in sorted(by_flag):
            if by_flag[f] and want > 0:
                pick.append(by_flag[f].pop(rng.randrange(len(by_flag[f]))))
                want -= 1
    rng.shuffle(pick)
    return [{"id": r["id"], "video_path": os.path.join(video_dir, r["id"] + ".mp4") if video_dir else "",
             "duration_s": None if r["duration"] is None else round(r["duration"], 2), "words": r["words"],
             "caption": r["text"], "flags": ";".join(r["flags"]),
             "hands_visible": "" if not r.get("activity") else round(r["activity"]["hands_visible"], 2),
             "your_judgement": ""} for r in pick]


def write_report(path, name, s, ref_name=None, ref=None):
    head = f"| | {name} |" + (f" {ref_name} |" if ref else "")
    sep = "|---|---|" + ("---|" if ref else "")
    lines = [f"# Dataset review: {name}", "", f"Clips: {s['clips']}, videos: {s['videos']}, "
             f"clips with any flag: {s['clips_with_any_flag']} ({s['clips_with_any_flag'] / max(1, s['clips']):.1%}). "
             f"Activity check on {s['clips_with_activity_check']} clips.", "",
             "## Medians (p5 / p95 in parentheses)", "", head, sep]
    for label, key in (("duration (s)", "duration_s"), ("caption words", "words"), ("words per second", "words_per_second"),
                       ("share of frames with a hand visible", "hands_visible"),
                       ("share of frames with a hand moving", "hands_moving"),
                       ("inactive share at start", "inactive_start"), ("inactive share at end", "inactive_end")):
        def cell(d):
            v = d.get(key, {})
            return f"{v.get('p50', '')} ({v.get('p5', '')} / {v.get('p95', '')})" if v else ""
        lines.append(f"| {label} | {cell(s)} |" + (f" {cell(ref)} |" if ref else ""))
    lines += ["", "## Flags (share of clips)", "", head, sep]
    for f in sorted(set(s["flags"]) | set(ref["flags"] if ref else {})):
        a = s["flags"].get(f)
        b = ref["flags"].get(f) if ref else None
        fmt = lambda x: "" if not x else f"{x['clips']} ({x['share']:.1%})"  # noqa: E731
        lines.append(f"| {f} | {fmt(a)} |" + (f" {fmt(b)} |" if ref else ""))
    lines += ["", f"## Most repeated captions ({name})", ""] + [f"- {c}× {t!r}" for t, c in s["most_repeated_captions"]]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_manifests(paths):
    items = []
    for p in paths:
        with open(p) as f:
            items += [json.loads(l) for l in f if l.strip()]
    return items


def parse_count(v):
    return None if v == "all" else int(v)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--features", help="extract_features.py output folder (for check 2)")
    p.add_argument("--video-dir", default="", help="for the spot-check list")
    p.add_argument("--reference-manifest", nargs="+", help="e.g. OpenASL manifests (check 3)")
    p.add_argument("--reference-features")
    p.add_argument("--name", default="YouTube-ASL")
    p.add_argument("--reference-name", default="OpenASL")
    p.add_argument("--num-feature-clips", type=parse_count, default=20000,
                   help="clips for the activity check (random sample), or 'all'")
    p.add_argument("--spot-check", type=int, default=50)
    p.add_argument("--max-wps", type=float, default=5.0)
    p.add_argument("--min-wps", type=float, default=0.3)
    p.add_argument("--min-visible", type=float, default=0.3)
    p.add_argument("--min-moving", type=float, default=0.2)
    p.add_argument("--max-edge", type=float, default=0.3, help="flag if more than this share is inactive at start / end")
    p.add_argument("--move-thresh", type=float, default=0.004)
    p.add_argument("--repeat-min", type=int, default=20, help="flag captions that appear at least this many times")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    rows, s = review(read_manifests(args.manifest), args.features, args.num_feature_clips, args.seed, args.repeat_min, args)
    ref = None
    if args.reference_manifest:
        _, ref = review(read_manifests(args.reference_manifest), args.reference_features, args.num_feature_clips,
                        args.seed, args.repeat_min, args)
    write_report(os.path.join(args.out, "report.md"), args.name, s, args.reference_name if ref else None, ref)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"dataset": s, "reference": ref}, f, indent=2)
    with open(os.path.join(args.out, "clip_flags.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "duration_s", "words", "words_per_second", "flags", "caption"])
        for r in rows:
            if r["flags"]:
                w.writerow([r["id"], r["duration"], r["words"], r["wps"], ";".join(r["flags"]), r["text"]])
    sc = spot_check(rows, args.video_dir, args.spot_check, args.seed)
    with open(os.path.join(args.out, "spot_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sc[0]) if sc else ["id"])
        w.writeheader()
        w.writerows(sc)
    print(open(os.path.join(args.out, "report.md")).read())


if __name__ == "__main__":
    main()
