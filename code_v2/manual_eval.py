#!/usr/bin/env python3
"""Two small human-in-the-loop evaluations the professor asked for.

1) OCR quality: how well Qwen3-VL reads the slides (character / word error rate).
   python manual_eval.py ocr-export --data DS --out ocr_eval --n 30
     -> ocr_eval/images/*.jpg + ocr_eval/ocr_eval.csv   (fill the column human_text: correct the model's text
        so it matches the slide exactly; empty rows are skipped)
   python manual_eval.py ocr-score --out ocr_eval

2) NotebookLM baseline (no API, so done by hand on a sample).
   python manual_eval.py nlm-export --data DS --out nlm_eval --n 40
     -> nlm_eval/nlm_eval.csv with the YouTube link and question; paste NotebookLM's answer in nlm_answer
        (add the YouTube link as a NotebookLM source; ask the question as written)
   python manual_eval.py nlm-score --out nlm_eval
"""
import argparse
import csv
import json
import random
import re
import shutil
from pathlib import Path

from qa_match import is_refusal, same_answer

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["ocr-export", "ocr-score", "nlm-export", "nlm-score"])
ap.add_argument("--data")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out)
rnd = random.Random(args.seed)


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def clean(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


if args.cmd == "ocr-export":
    pool = []
    for w in sorted((Path(args.data) / "work").iterdir()):
        sl, oc = w / "slides.json", w / "ocr.json"
        if sl.exists() and oc.exists():
            ocr = json.loads(oc.read_text())
            pool += [(w.name, s, ocr.get(s["slide_id"], "")) for s in json.loads(sl.read_text())
                     if ocr.get(s["slide_id"], "").strip().upper() not in ("", "NONE")]
    pick = rnd.sample(pool, min(args.n, len(pool)))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    with open(OUT / "ocr_eval.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "video", "slide_id", "model_text", "human_text"])
        for vid, s, txt in pick:
            name = f"{vid}_{s['slide_id']}.jpg"
            shutil.copy(s["frame"], OUT / "images" / name)
            wr.writerow([name, vid, s["slide_id"], txt, ""])
    print(f"{len(pick)} slides -> {OUT}/ocr_eval.csv ; fill human_text, then run ocr-score")

elif args.cmd == "ocr-score":
    rows = [r for r in csv.DictReader(open(OUT / "ocr_eval.csv")) if r["human_text"].strip()]
    ce = cn = we = wn = 0
    num_hit = num_tot = 0
    for r in rows:
        m, h = clean(r["model_text"]), clean(r["human_text"])
        ce += lev(m, h); cn += max(1, len(h))
        mw, hw = m.split(), h.split()
        we += lev(mw, hw); wn += max(1, len(hw))
        hn = re.findall(r"\d+(?:[.,]\d+)*", h)
        mn = set(re.findall(r"\d+(?:[.,]\d+)*", m))
        num_tot += len(hn); num_hit += sum(x in mn for x in hn)
    res = {"slides": len(rows), "CER": round(100 * ce / max(1, cn), 1), "WER": round(100 * we / max(1, wn), 1),
           "numbers_read_correctly": round(100 * num_hit / max(1, num_tot), 1)}
    (OUT / "ocr_scores.json").write_text(json.dumps(res, indent=1))
    print(res)

elif args.cmd == "nlm-export":
    qs = [json.loads(l) for l in (Path(args.data) / "candidates.jsonl").read_text().splitlines() if l.strip()]
    qs = [q for q in qs if q.get("auto_pass")]
    ans = [q for q in qs if q["kind"] == "answerable"]
    una = [q for q in qs if q["kind"] != "answerable"]
    n_u = max(1, args.n // 5)
    pick = rnd.sample(ans, min(args.n - n_u, len(ans))) + rnd.sample(una, min(n_u, len(una)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "nlm_eval.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "youtube", "question", "gold", "kind", "nlm_answer"])
        for q in sorted(pick, key=lambda q: q["video"]):
            wr.writerow([q["id"], f"https://www.youtube.com/watch?v={q['video']}", q["question"], q["answer"],
                         q["kind"], ""])
    print(f"{len(pick)} questions -> {OUT}/nlm_eval.csv (sorted by video: one NotebookLM notebook per video)")

elif args.cmd == "nlm-score":
    rows = [r for r in csv.DictReader(open(OUT / "nlm_eval.csv")) if r["nlm_answer"].strip()]
    a = [r for r in rows if r["kind"] == "answerable"]
    u = [r for r in rows if r["kind"] != "answerable"]
    res = {"answered_rows": len(rows),
           "accuracy": round(100 * sum(same_answer(r["nlm_answer"], r["gold"]) for r in a) / max(1, len(a)), 1),
           "n_answerable": len(a),
           "hallucination_rate": round(100 * sum(not is_refusal(r["nlm_answer"]) for r in u) / max(1, len(u)), 1),
           "n_unanswerable": len(u),
           "ids": [r["id"] for r in rows]}
    (OUT / "nlm_scores.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "ids"})
