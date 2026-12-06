#!/usr/bin/env python3
"""Find more lecture / tutorial / meeting videos on YouTube for the 10x dataset.

Searches YouTube with yt-dlp (no download), keeps videos 10-150 minutes long that are not already
in the dataset, and writes their IDs to a list that scripts/download_videos.py can read.

    python fetch_video_ids.py --out ../scripts/videos_new.txt --per_query 8
"""
import argparse
from pathlib import Path

import yt_dlp

QUERIES = [
    # education: slides, code, tables, numbers on screen
    "pytorch tutorial code walkthrough", "hugging face transformers tutorial", "python pandas tutorial",
    "numpy tutorial for beginners", "scikit-learn machine learning tutorial", "SQL tutorial for beginners",
    "machine learning lecture slides", "deep learning lecture university", "natural language processing lecture",
    "computer vision lecture slides", "statistics lecture slides", "linear algebra lecture",
    "probability lecture university", "database systems lecture", "operating systems lecture",
    "computer networks lecture", "data structures and algorithms lecture", "reinforcement learning lecture",
    "econometrics lecture slides", "financial accounting lecture slides", "excel formulas tutorial",
    "biology lecture slides university", "chemistry lecture slides",
    # meetings with slides (board-meeting angle)
    "city council meeting budget presentation", "school board meeting budget presentation",
    "quarterly earnings call presentation slides",
]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "scripts" / "videos_new.txt"))
ap.add_argument("--existing", default=str(Path(__file__).resolve().parent.parent / "scripts" / "videos.txt"))
ap.add_argument("--per_query", type=int, default=8)
ap.add_argument("--min_min", type=float, default=10)
ap.add_argument("--max_min", type=float, default=150)
args = ap.parse_args()

seen = set()
if Path(args.existing).exists():
    seen = {l.split()[0] for l in Path(args.existing).read_text().splitlines() if l.strip() and not l.startswith("#")}

found = []
with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "skip_download": True}) as ydl:
    for q in QUERIES:
        try:
            info = ydl.extract_info(f"ytsearch{args.per_query * 2}:{q}", download=False)
        except Exception as e:
            print("search failed:", q, e)
            continue
        n = 0
        for e in info.get("entries") or []:
            vid, dur = e.get("id"), e.get("duration") or 0
            if not vid or vid in seen or not (args.min_min * 60 <= dur <= args.max_min * 60):
                continue
            seen.add(vid)
            found.append((vid, q, int(dur // 60), (e.get("title") or "").replace("\n", " ")[:90]))
            n += 1
            if n >= args.per_query:
                break
        print(f"{n:2d}  {q}")

with open(args.out, "w") as f:
    f.write("# New videos found by fetch_video_ids.py  (id  # query | minutes | title)\n")
    for vid, q, mins, title in found:
        f.write(f"{vid}  # {q} | {mins} min | {title}\n")
print(f"\n{len(found)} new video IDs -> {args.out}")
