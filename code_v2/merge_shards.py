#!/usr/bin/env python3
"""Merge several build_dataset.py output folders (shards) into one dataset folder for run_eval_v2.py.

* links every shard's work/<video> folder into OUT/work/<video>
* concatenates candidates.jsonl and conversations.jsonl, gives every question a new unique id
* removes exact duplicate questions (same video + same normalised question text)
* stores the absolute path of each video file, so the video baseline finds it
* writes a merged summary.json (with per-shard numbers)

    python merge_shards.py --shards DS_A DS_B DS_C --out DS_X10 --video_dirs VIDS_OLD VIDS_NEW
"""
import argparse
import json
import os
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--shards", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--video_dirs", nargs="+", default=[])
args = ap.parse_args()

out = Path(args.out)
(out / "work").mkdir(parents=True, exist_ok=True)
vfiles = {}
for d in args.video_dirs:
    for p in Path(d).rglob("*"):
        if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".avi", ".mov"}:
            vfiles.setdefault(p.name, str(p.resolve()))


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


cands, convs, seen, dups, per_shard = [], [], set(), 0, {}
for sh in map(Path, args.shards):
    f = sh / "candidates.jsonl"
    if f.exists():                                   # finished shard
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        state = "finished"
    else:                                            # still running: take every video that is already done
        rows = []
        for cf in sorted((sh / "work").glob("*/candidates.json")):
            for i, c in enumerate(json.loads(cf.read_text())):
                c.setdefault("id", f"{cf.parent.name}_{i}")
                rows.append(c)
        state = "partial"
    done_vids = {c["video"] for c in rows}
    print(f"{sh.name}: {state}, {len(done_vids)} videos, {len(rows)} candidates")
    for w in (sh / "work").iterdir():
        if w.is_dir() and w.name in done_vids and not (out / "work" / w.name).exists():
            os.symlink(w.resolve(), out / "work" / w.name)
    old2new = {}
    for c in rows:
        key = (c["video"], norm(c["question"]))
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        new_id = f"x{len(cands) + 1:05d}"
        old2new[c["id"]] = new_id
        c["shard"], c["orig_id"], c["id"] = sh.name, c["id"], new_id
        c["video_file"] = vfiles.get(c["video_file"], c["video_file"])
        cands.append(c)
    cf = sh / "conversations.jsonl"
    if state == "finished" and cf.exists():
        for c in (json.loads(l) for l in cf.read_text().splitlines() if l.strip()):
            c["shard"], c["conv_id"] = sh.name, f"c{len(convs) + 1:04d}"
            c["seed_ids"] = [old2new.get(i, i) for i in c.get("seed_ids", [])]
            convs.append(c)
    per_shard[sh.name] = {"state": state, "videos": len(done_vids), "candidates": len(rows)}

with open(out / "candidates.jsonl", "w") as f:
    for c in cands:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(out / "conversations.jsonl", "w") as f:
    for c in convs:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

ok = [c for c in cands if c.get("auto_pass")]
summary = {
    "videos": len({c["video"] for c in ok}),
    "questions_kept": len(ok),
    "answerable_kept": sum(c["kind"] == "answerable" for c in ok),
    "unanswerable_kept": sum(c["kind"] == "unanswerable" for c in ok),
    "candidates_total": len(cands), "exact_duplicates_removed": dups,
    "conversations_kept": sum(bool(c.get("auto_pass")) for c in convs),
    "by_type": {t: sum(c["type"] == t for c in ok) for t in sorted({c["type"] for c in ok})},
    "shards": per_shard,
}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=1))
