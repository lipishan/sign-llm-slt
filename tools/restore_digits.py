"""Restore digits in captions that were masked to "0" by preprocessing ("16 states" -> "00 states").

For each caption that contains "0", the original text is looked up and the caption is
found inside it after masking the original the same way (every digit -> "0", lowercased).
The matching span of the original (lowercased) replaces the caption, so only the digits
change. Captions that cannot be matched exactly, or that match spans with different
digits, stay unchanged and are counted.

Sources of the original text:
  --srt-dir   YouTube-ASL: one .srt per video (file name starts with the 11-character
              video id). The original for a clip is the text of the cues overlapping the
              clip's time range (from the clip id <video>-HH:MM:SS.mmm-HH:MM:SS.mmm).
  --tsv       OpenASL: openasl-v1.0.tsv (vid = clip id). Both raw-text and tokenized-text
              are tried, since OpenASL captions may come from either.

Writes restored copies of the manifests to --out-dir and changes.csv (id, before, after,
status) with every caption that had a "0".

Examples:
    python tools/restore_digits.py --srt-dir /path/to/ytasl/srt \\
        --manifest data/llm/ytasl_clean/{train,valid,test}.jsonl --out-dir data/llm/ytasl_final
    python tools/restore_digits.py --tsv /path/to/openasl-v1.0.tsv \\
        --manifest data/llm/openasl/{train,valid,test}.jsonl --out-dir data/llm/openasl_final
"""
from __future__ import annotations

import argparse
import collections
import csv
import html
import json
import os
import re
import time

ID_RE = re.compile(r"^(.{11})-(\d+):(\d\d):(\d\d(?:\.\d+)?)-(\d+):(\d\d):(\d\d(?:\.\d+)?)$")
SRT_TIME_RE = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d+)\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d+)")
TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")
DIGIT_RE = re.compile(r"\d")
SPACE_RE = re.compile(r"\s+")


def mask(text: str) -> str:
    return DIGIT_RE.sub("0", text)


def norm(text: str) -> str:
    return SPACE_RE.sub(" ", text).strip()


def clip_times(clip_id):
    m = ID_RE.match(clip_id)
    if not m:
        return None
    v, h0, m0, s0, h1, m1, s1 = m.groups()
    return v, int(h0) * 3600 + int(m0) * 60 + float(s0), int(h1) * 3600 + int(m1) * 60 + float(s1)


def parse_srt(path):
    """-> list of (start s, end s, text) with tags removed."""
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
                text = norm(html.unescape(TAG_RE.sub("", " ".join(lines[i + 1:]))))
                cues.append((start, end, text))
                break
    return cues


def restore(caption: str, original: str):
    """-> (restored caption or None, status)."""
    cap = norm(caption)
    orig = norm(original).lower()
    masked = mask(orig)
    spans = {orig[i:i + len(cap)] for i in _find_all(masked, cap)}
    if not spans:
        return None, "not_found"
    if len(spans) > 1:
        return None, "ambiguous"
    return spans.pop(), "restored"


def _find_all(hay, needle):
    i = hay.find(needle)
    while i != -1:
        yield i
        i = hay.find(needle, i + 1)


class SrtSource:
    """Original text for a clip from the .srt of its video (cues overlapping the clip time)."""

    def __init__(self, srt_dir, pad=0.05):
        self.files = collections.defaultdict(list)
        for root, _, names in os.walk(srt_dir):
            for n in names:
                if n.lower().endswith(".srt"):
                    self.files[n[:11]].append(os.path.join(root, n))
        self.cache, self.pad = {}, pad
        print(f"found .srt files for {len(self.files)} videos", flush=True)

    def originals(self, clip_id):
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


class TsvSource:
    """Original text for a clip from OpenASL's openasl-v1.0.tsv: raw-text, then tokenized-text."""

    def __init__(self, tsv):
        with open(tsv, encoding="utf-8") as f:
            self.text = {r["vid"]: [t for t in (r.get("raw-text"), r.get("tokenized-text")) if t]
                         for r in csv.DictReader(f, delimiter="\t")}
        print(f"read {len(self.text)} clips from {tsv}", flush=True)

    def originals(self, clip_id):
        return self.text.get(clip_id, [])


def restore_manifest(path, out_path, source, writer, log_seconds=30):
    with open(path) as f:
        items = [json.loads(l) for l in f if l.strip()]
    counts = collections.Counter()
    t0 = last = time.time()
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(items), desc=os.path.basename(path), unit="clip", dynamic_ncols=True)
    except ImportError:
        bar = None
    with open(out_path, "w") as g:
        for n, item in enumerate(items, 1):
            text = item["text"]
            if "0" not in text:
                counts["no_zero"] += 1
            else:
                originals = source.originals(item["id"])
                status, new = ("no_source", None) if not originals else ("not_found", None)
                for orig in originals:
                    new, status = restore(text, orig)
                    if new is not None:
                        break
                counts[status] += 1
                writer.writerow([os.path.basename(path), item["id"], text, new or "", status])
                if new is not None:
                    item = {**item, "text": new}
            g.write(json.dumps(item, ensure_ascii=False) + "\n")
            if bar is not None:
                bar.update(1)
            if time.time() - last >= log_seconds:
                last = time.time()
                msg = f"[progress] {os.path.basename(path)} {n}/{len(items)}, restored {counts['restored']}, ETA {(len(items) - n) / (n / (last - t0)) / 60:.1f} min"
                (bar.write if bar is not None else print)(msg)
    if bar is not None:
        bar.close()
    with_zero = len(items) - counts["no_zero"]
    print(f"{path}: {len(items)} captions, {with_zero} with '0': restored {counts['restored']}, "
          f"not found {counts['not_found']}, ambiguous {counts['ambiguous']}, no source {counts['no_source']} "
          f"-> {out_path}", flush=True)
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--srt-dir", help="YouTube-ASL: folder of .srt files (searched recursively)")
    src.add_argument("--tsv", help="OpenASL: openasl-v1.0.tsv")
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    source = SrtSource(args.srt_dir) if args.srt_dir else TsvSource(args.tsv)
    with open(os.path.join(args.out_dir, "changes.csv"), "w", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["manifest", "id", "before", "after", "status"])
        for m in args.manifest:
            restore_manifest(m, os.path.join(args.out_dir, os.path.basename(m)), source, w)


if __name__ == "__main__":
    main()
