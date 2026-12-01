"""Strip speaker labels from captions in manifests (e.g. YouTube-ASL interview / dialogue clips).

Rule (deliberately narrow):
  * a leading ">>" marker is removed;
  * a leading "<label>:" is removed when the label is 1-2 words (e.g. "michelle:",
    "king claudius:", "q:"). Longer prefixes ("the biggest change: ...") are kept,
    because they are usually part of the sentence. Times like "10:30" are not labels.
Clips whose caption becomes empty are dropped. Writes a cleaned copy of each manifest
and <out-dir>/changes.csv with every change (before / after) to check.

Example:
    python tools/clean_captions.py --manifest data/llm/ytasl/{train,valid,test}.jsonl \\
        --out-dir data/llm/ytasl_clean
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

MARKER_RE = re.compile(r"^\s*>>\s*")
LABEL_RE = re.compile(r"^\s*([^\W\d_][\w.'’-]*(?:\s+[\w.'’-]+)?)\s*:\s+(?=\S)")


def strip_label(text: str) -> str:
    out = MARKER_RE.sub("", text)
    out = LABEL_RE.sub("", out, count=1)
    return out.strip()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "changes.csv"), "w", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["manifest", "id", "before", "after"])
        for path in args.manifest:
            kept = changed = dropped = 0
            out_path = os.path.join(args.out_dir, os.path.basename(path))
            with open(path) as f, open(out_path, "w") as g:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    new = strip_label(item["text"])
                    if new != item["text"].strip():
                        changed += 1
                        w.writerow([os.path.basename(path), item["id"], item["text"], new])
                    if not new:
                        dropped += 1
                        continue
                    item["text"] = new
                    g.write(json.dumps(item, ensure_ascii=False) + "\n")
                    kept += 1
            print(f"{path}: {changed} captions changed, {dropped} dropped (empty), {kept} written to {out_path}")


if __name__ == "__main__":
    main()
