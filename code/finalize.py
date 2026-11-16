#!/usr/bin/env python3
"""
Read the reviewed workbook and write the final, frozen dataset.

    python finalize.py --out OUT --review OUT/review/review_sheet.xlsx

Rows marked Keep or Fix are kept (Fix uses the corrected text if given). A row reviewed
by two people is kept only if both kept it; their agreement is reported as Cohen's kappa.
A conversation is kept only if every turn is Keep or Fix.

Writes OUT/final/: questions.jsonl, questions.csv, conversations.jsonl, frames/, stats.json, DATASHEET.md
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--review", nargs="+", required=True, help="one or more reviewed .xlsx files")
args = ap.parse_args()
OUT = Path(args.out)
FINAL = OUT / "final"
(FINAL / "frames").mkdir(parents=True, exist_ok=True)


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


cands = {c["id"]: c for c in read_jsonl(OUT / "candidates.jsonl")}
convs = {c["conv_id"]: c for c in read_jsonl(OUT / "conversations.jsonl")}

decisions = defaultdict(dict)           # qid -> reviewer -> (decision, fq, fa)
conv_dec = defaultdict(dict)            # conv_id -> turn -> (decision, fq, fa)
for path in args.review:
    wb = load_workbook(path)
    for ws in wb.worksheets:
        if ws.title == "Instructions":
            continue
        head = [c.value for c in ws[1]]
        if "decision" not in head:
            continue
        idx = {h: i for i, h in enumerate(head)}
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or all(v is None for v in row):
                continue
            dec = (row[idx["decision"]] or "").strip().capitalize()
            fq, fa = row[idx["fixed_question"]], row[idx["fixed_answer"]]
            if ws.title.startswith("Conv_"):
                if row[idx["conv_id"]] and dec:
                    conv_dec[row[idx["conv_id"]]][int(row[idx["turn"]])] = (dec, fq, fa)
            elif row[idx["id"]] and dec:
                decisions[row[idx["id"]]][ws.title] = (dec, fq, fa)

# ---- agreement on double-reviewed rows (Keep/Fix vs Drop)
pairs = [list(v.values()) for v in decisions.values() if len(v) >= 2]
kappa = None
if pairs:
    a = [p[0][0] != "Drop" for p in pairs]
    b = [p[1][0] != "Drop" for p in pairs]
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0

# ---- final questions
asg = OUT / "review" / "assignment.json"
assigned = None
if asg.exists():
    assigned = set(json.load(open(asg)).get("review_ids", [])) or None
final_q, unreviewed = [], 0
for qid, c in cands.items():
    if not c["auto_pass"]:
        continue
    d = decisions.get(qid)
    if not d:
        if assigned is None or qid in assigned:
            unreviewed += 1
        continue
    if any(x[0] == "Drop" for x in d.values()):
        continue
    q, a = c["question"], c["answer"]
    for dec, fq, fa in d.values():
        if dec == "Fix":
            q, a = (fq or q), (str(fa) if fa is not None else a)
    src = OUT / c["frame"]
    shutil.copy(src, FINAL / "frames" / src.name)
    final_q.append({"id": qid, "video": c["video"], "video_file": c["video_file"], "start": c["start"],
                    "end": c["end"], "time": c["time"], "question": q, "answer": a,
                    "answerable": c["kind"] == "answerable", "type": c["type"], "frame": c["frame"]})

final_c = []
for cid, c in convs.items():
    d = conv_dec.get(cid, {})
    if not c["auto_pass"] or len(d) < len(c["turns"]) or any(x[0] == "Drop" for x in d.values()):
        continue
    turns = []
    for t in c["turns"]:
        dec, fq, fa = d[t["turn"]]
        turns.append({"turn": t["turn"],
                      "question": fq if dec == "Fix" and fq else t["question"],
                      "standalone_question": t["standalone_question"],
                      "answer": str(fa) if dec == "Fix" and fa is not None else t["answer"]})
    shutil.copy(OUT / c["frame"], FINAL / "frames" / Path(c["frame"]).name)
    final_c.append({"conv_id": cid, "video": c["video"], "video_file": c["video_file"], "start": c["start"],
                    "end": c["end"], "time": c["time"], "frame": c["frame"], "turns": turns})

for f in (OUT / "frames").glob("*_transcript.json"):
    shutil.copy(f, FINAL / "frames" / f.name)

with open(FINAL / "questions.jsonl", "w") as f:
    for q in final_q:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
with open(FINAL / "conversations.jsonl", "w") as f:
    for c in final_c:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(FINAL / "questions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(final_q[0].keys()) if final_q else ["id"])
    w.writeheader()
    w.writerows(final_q)

types = defaultdict(int)
for q in final_q:
    types[q["type"]] += 1
stats = {
    "questions": len(final_q),
    "answerable": sum(q["answerable"] for q in final_q),
    "unanswerable": sum(not q["answerable"] for q in final_q),
    "conversations": len(final_c),
    "conversation_turns": sum(len(c["turns"]) for c in final_c),
    "videos": len({q["video"] for q in final_q} | {c["video"] for c in final_c}),
    "by_type": dict(types),
    "double_reviewed": len(pairs),
    "cohens_kappa": kappa,
    "auto_passed_but_not_reviewed": unreviewed,
}
json.dump(stats, open(FINAL / "stats.json", "w"), indent=1)

summary = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else {}
(FINAL / "DATASHEET.md").write_text(f"""# Transcript-blind lecture video QA set

Questions whose answers are visible on a lecture slide but never spoken.

## Counts
- Videos: {stats['videos']}
- Single-turn questions: {stats['questions']} ({stats['answerable']} answerable, {stats['unanswerable']} unanswerable)
- Conversations: {stats['conversations']} ({stats['conversation_turns']} turns)
- Question types: {dict(types)}
- Double-reviewed rows: {stats['double_reviewed']}, Cohen's kappa (keep vs drop): {kappa}

## How it was built
1. Frames sampled every 2 s; near-identical frames collapsed into slides (last frame kept).
2. Slide text read by {summary.get('model', 'the VLM')}; text never present in the transcript marked as "unspoken".
3. The VLM wrote questions whose answers are unspoken slide text, plus questions the slide cannot answer.
4. Automatic gates: (a) answer not found in the transcript, including numbers written as words;
   (b) the model given only the transcript could not answer; (c) the model given only the slide gave the same answer.
   Unanswerable questions had to be refused by both (b) and (c).
5. Human review: every remaining question checked by a team member (Keep / Drop / Fix);
   {stats['double_reviewed']} rows checked by two people.

## Files
- questions.jsonl / questions.csv: id, video, start/end (s), question, answer, answerable, type, frame
- conversations.jsonl: multi-turn dialogues; each turn has the question as asked and a standalone version
- frames/: gold slide images and the transcript used for each video
""")
print(json.dumps(stats, indent=1))
if unreviewed:
    print(f"WARNING: {unreviewed} auto-passed questions have no decision and were left out.")
