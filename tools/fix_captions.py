"""Fix the YouTube-ASL captions found by check_captions_srt.py (decision 2026-12-06: A, B and C).

In this order, on every split:
  B. strip HTML-style tags left in captions (<i>, </i>, <u>, <jsl>, <shaking head>, ...); the
     words between <i>...</i> stay; descriptions written as a tag (<shaking head>) go;
  A. restore digits still masked as "0": captions containing "0" are matched again against the
     .srt cues overlapping the clip, now with the subtitle text turned into caption form as CSI's
     preprocessing did (ASCII digits -> "0", then Unicode NFKC: "…" -> "...", "½" -> "1⁄2",
     "™" -> "TM", lowercase); if the caption is found exactly once, the matching span with its
     real digits replaces it; otherwise it stays unchanged (already correct captions match themselves);
  C. remove rows whose caption has no letters at all ("!", "?", "...", "0.").
Writes the fixed manifests to --out-dir, changes.csv (split, id, step, before, after) and
removed.tsv (split, id, caption). The input manifests are not changed.

    python tools/fix_captions.py --srt-dir <ytasl srt folder> --in-dir data/llm/ytasl_final --out-dir data/llm/ytasl_fixed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_captions_srt import Srt  # noqa: E402

TAG_RE = re.compile(r"<[^<>]*>")
SPACE_RE = re.compile(r"\s+")
DIGIT_RE = re.compile(r"\d")
LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def strip_tags(text: str) -> str:
    return SPACE_RE.sub(" ", TAG_RE.sub(" ", text)).strip()


def has_masked_digit(text: str) -> bool:
    return "0" in text


def _aligned(original: str):
    """The subtitle text as CSI's preprocessing turned it into captions (ASCII digits -> "0",
    then Unicode NFKC, lowercase), and the same text with its real digits, character-aligned."""
    real, masked = [], []
    for ch in original:
        r = unicodedata.normalize("NFKC", ch).lower()
        m = unicodedata.normalize("NFKC", "0" if ch in "0123456789" else ch).lower()
        if len(r) != len(m):                       # cannot happen for digits; keep alignment safe
            m = r
        real.append(r)
        masked.append(m)
    return SPACE_RE.sub(" ", "".join(real)), SPACE_RE.sub(" ", "".join(masked))


def restore(caption: str, originals):
    """-> (restored caption or None, status). As restore_digits.py, but the subtitle text is first
    normalized the way CSI's preprocessing did (digits masked before NFKC, so "½" -> "1⁄2" keeps its digits)."""
    cap = SPACE_RE.sub(" ", caption).strip()
    spans = set()
    for o in originals:
        real, masked = _aligned(o.strip())
        if len(real) != len(masked):
            continue
        i = masked.find(cap)
        while i != -1:
            spans.add(real[i:i + len(cap)])
            i = masked.find(cap, i + 1)
    if not spans:
        return None, "not_found"
    if len(spans) > 1:
        return None, "ambiguous"
    return spans.pop(), "restored"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--srt-dir", required=True)
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    args = p.parse_args(argv)

    print(f"indexing .srt files in {args.srt_dir} ...", flush=True)
    srt = Srt(args.srt_dir)
    print(f"  .srt files for {len(srt.files)} videos", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    changes = csv.writer(open(os.path.join(args.out_dir, "changes.csv"), "w", newline=""))
    changes.writerow(["split", "id", "step", "before", "after"])
    removed = open(os.path.join(args.out_dir, "removed.tsv"), "w")
    for split in args.splits:
        with open(os.path.join(args.in_dir, f"{split}.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        n_tags = n_restored = n_tried = 0
        status_count = {}
        out = []
        t0 = last = time.time()
        for k, r in enumerate(rows, 1):
            text = r["text"]
            if TAG_RE.search(text):                                   # B
                new = strip_tags(text)
                changes.writerow([split, r["id"], "B_tags", text, new])
                text, n_tags = new, n_tags + 1
            if has_masked_digit(text):                                # A
                n_tried += 1
                new, status = restore(text, srt.texts(r["id"]))
                status_count[status] = status_count.get(status, 0) + 1
                if new is not None and new != text:
                    changes.writerow([split, r["id"], "A_digits", text, new])
                    text, n_restored = new, n_restored + 1
            if not LETTER_RE.search(text):                            # C
                removed.write(f"{split}\t{r['id']}\t{text}\n")
                continue
            out.append({**r, "text": text})
            if time.time() - last > 30 or k == len(rows):
                last = time.time()
                print(f"  {split}: {k}/{len(rows)} rows ({k / max(last - t0, 1e-9):.0f}/s)", flush=True)
        with open(os.path.join(args.out_dir, f"{split}.jsonl"), "w") as f:
            f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
        print(f"{split}: {len(rows)} rows -> {len(out)} | B tags stripped: {n_tags} | A digits: {n_tried} captions "
              f"containing 0 checked, {n_restored} changed ({status_count}) | C removed (no letters): "
              f"{len(rows) - len(out)}", flush=True)
    removed.close()
    print(f"changes: {args.out_dir}/changes.csv; removed rows: {args.out_dir}/removed.tsv")


if __name__ == "__main__":
    main()
