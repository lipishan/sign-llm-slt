"""Cross-check every YouTube-ASL caption against the raw subtitle files (.srt). Read-only.

For each manifest row, the subtitle cues of its video that overlap the clip's time range
(from the clip id <video>-HH:MM:SS.mmm-HH:MM:SS.mmm) are compared with the caption, after
lowercasing and removing punctuation and extra spaces on both sides (only for comparing):
  exact     the caption appears in the cue text
  partial   not exactly, but at least half of the caption's words are in the cue text
  not_found fewer than half of its words are there
  no_srt    no .srt for the video, or no cue overlapping the clip
Also reports how much longer the cue text is than the caption (a clip whose time range holds
more subtitle text than its caption), and, for clip ids that appear on several rows (merged
on 2026-12-05), whether every one of their captions is found in that time range.

Writes <out>.csv with every row that is not exact, and prints a summary per split.

    python tools/check_captions_srt.py --srt-dir <ytasl srt folder> \\
        --manifest data/llm/ytasl_final/train.jsonl data/llm/ytasl_final/valid.jsonl data/llm/ytasl_final/test.jsonl \\
        --out feature_checks/caption_srt_check
"""
from __future__ import annotations

import argparse
import collections
import csv
import html
import json
import os
import re
import statistics
import time

# subtitle reading as in tools/restore_digits.py (restore-digits branch)
ID_RE = re.compile(r"^(.{11})-(\d+):(\d\d):(\d\d(?:\.\d+)?)-(\d+):(\d\d):(\d\d(?:\.\d+)?)$")
SRT_TIME_RE = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d+)\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d+)")
TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")
SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def clip_times(clip_id):
    m = ID_RE.match(clip_id)
    if not m:
        return None
    v, h0, m0, s0, h1, m1, s1 = m.groups()
    return v, int(h0) * 3600 + int(m0) * 60 + float(s0), int(h1) * 3600 + int(m1) * 60 + float(s1)


def parse_srt(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        blocks = re.split(r"\n\s*\n", f.read().replace("\r\n", "\n").replace("\r", "\n"))
    cues = []
    for b in blocks:
        lines = [l for l in b.strip().split("\n") if l.strip()]
        for i, l in enumerate(lines):
            m = SRT_TIME_RE.search(l)
            if m:
                g = [int(x) for x in m.groups()]
                start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
                end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
                text = SPACE_RE.sub(" ", html.unescape(TAG_RE.sub("", " ".join(lines[i + 1:])))).strip()
                cues.append((start, end, text))
                break
    return cues


def norm(text):
    """For comparing only: lowercase, no punctuation, single spaces."""
    return SPACE_RE.sub(" ", PUNCT_RE.sub(" ", html.unescape(text).lower())).strip()


class Srt:
    def __init__(self, srt_dir, pad=0.05):
        self.files = collections.defaultdict(list)
        for root, _, names in os.walk(srt_dir):
            for n in names:
                if n.lower().endswith(".srt"):
                    self.files[n[:11]].append(os.path.join(root, n))
        self.cache, self.pad = {}, pad

    def texts(self, clip_id):
        t = clip_times(clip_id)
        if t is None:
            return []
        vid, start, end = t
        out = []
        for path in self.files.get(vid, []):
            if path not in self.cache:
                if len(self.cache) > 2000:
                    self.cache.clear()
                try:
                    self.cache[path] = parse_srt(path)
                except Exception:
                    self.cache[path] = []
            cues = [c for c in self.cache[path] if c[1] > start - self.pad and c[0] < end + self.pad]
            if cues:
                out.append(" ".join(c[2] for c in cues))
        return out


def compare(caption, srt_texts):
    """-> status, share of caption words found, cue words / caption words, best cue text."""
    if not srt_texts:
        return "no_srt", 0.0, None, ""
    cap = norm(caption)
    cap_words = cap.split()
    best = ("not_found", 0.0, None, srt_texts[0])
    for t in srt_texts:
        nt = norm(t)
        ratio = len(nt.split()) / max(1, len(cap_words))
        if cap and f" {cap} " in f" {nt} ":
            return "exact", 1.0, ratio, t
        words = collections.Counter(nt.split())
        found = sum(min(c, words[w]) for w, c in collections.Counter(cap_words).items()) / max(1, len(cap_words))
        status = "partial" if found >= 0.5 else "not_found"
        if found > best[1]:
            best = (status, found, ratio, t)
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--srt-dir", required=True)
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--out", required=True, help="prefix for the CSV of rows that are not exact")
    args = p.parse_args(argv)

    print(f"indexing .srt files in {args.srt_dir} ...", flush=True)
    srt = Srt(args.srt_dir)
    print(f"  .srt files for {len(srt.files)} videos", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out + ".csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["split", "id", "status", "words_found", "cue_words_per_caption_word", "caption", "srt_text"])
    for m in args.manifest:
        split = os.path.basename(m).replace(".jsonl", "")
        with open(m) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        counts, ratios, by_id = collections.Counter(), [], collections.defaultdict(list)
        t0 = last = time.time()
        for k, r in enumerate(rows, 1):
            status, found, ratio, text = compare(r["text"], srt.texts(r["id"]))
            counts[status] += 1
            by_id[r["id"]].append(status)
            if ratio is not None and status == "exact":
                ratios.append(ratio)
            if status != "exact":
                w.writerow([split, r["id"], status, round(found, 2), None if ratio is None else round(ratio, 2),
                            r["text"], text[:500]])
            if time.time() - last > 30 or k == len(rows):
                last = time.time()
                print(f"  {split}: {k}/{len(rows)} rows ({k / max(last - t0, 1e-9):.0f}/s)", flush=True)
        n = len(rows)
        rep = {i: s for i, s in by_id.items() if len(s) > 1}
        rep_all = sum(all(x == "exact" for x in s) for s in rep.values())
        print(f"{split}: {n} rows | exact {counts['exact']} ({100 * counts['exact'] / n:.1f}%), "
              f"partial {counts['partial']} ({100 * counts['partial'] / n:.1f}%), "
              f"not found {counts['not_found']} ({100 * counts['not_found'] / n:.1f}%), "
              f"no srt {counts['no_srt']} ({100 * counts['no_srt'] / n:.1f}%)", flush=True)
        if ratios:
            more = sum(x > 2 for x in ratios)
            print(f"   exact matches: cue text is {statistics.median(ratios):.2f}x the caption length (median); "
                  f"{more} ({100 * more / len(ratios):.1f}%) have more than twice as many words in the clip's time range",
                  flush=True)
        print(f"   clip ids on several rows: {len(rep)}; all their captions found exactly: {rep_all}", flush=True)
    out.close()
    print(f"rows that are not exact: {args.out}.csv")


if __name__ == "__main__":
    main()
