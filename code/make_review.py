#!/usr/bin/env python3
"""
Turn the auto-filtered candidates into one Excel review workbook.

Each reviewer gets their own sheet (whole videos, balanced load). Every row shows the
slide thumbnail, the question and the answer; the reviewer picks Keep / Drop / Fix.
A share of rows (--overlap) is given to two reviewers so agreement (Cohen's kappa)
can be reported.

    python make_review.py --out OUT --reviewers Brinda Dhriti Ke Xiaolin
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--reviewers", nargs="+", default=["Brinda", "Dhriti", "Ke", "Xiaolin"])
ap.add_argument("--max_answerable", type=int, default=300)
ap.add_argument("--max_unanswerable", type=int, default=70)
ap.add_argument("--max_conversations", type=int, default=55)
ap.add_argument("--overlap", type=float, default=0.10)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
random.seed(args.seed)

OUT = Path(args.out)
THUMBS = OUT / "review" / "thumbs"
THUMBS.mkdir(parents=True, exist_ok=True)


def read_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def cap_even(items, n):
    """Take up to n items, spread evenly across videos."""
    by_v = defaultdict(list)
    for it in items:
        by_v[it["video"]].append(it)
    for v in by_v.values():
        random.shuffle(v)
    picked, vids = [], sorted(by_v)
    while len(picked) < n and any(by_v[v] for v in vids):
        for v in vids:
            if by_v[v] and len(picked) < n:
                picked.append(by_v[v].pop())
    return picked


cands = [c for c in read_jsonl(OUT / "candidates.jsonl") if c["auto_pass"]]
convs = [c for c in read_jsonl(OUT / "conversations.jsonl") if c["auto_pass"]]
ans = cap_even([c for c in cands if c["kind"] == "answerable"], args.max_answerable)
una = cap_even([c for c in cands if c["kind"] == "unanswerable"], args.max_unanswerable)
convs = cap_even(convs, args.max_conversations)
rows = sorted(ans + una, key=lambda c: (c["video"], c["start"], c["id"]))

# ---- assign whole videos to reviewers, balancing number of items
load = {r: 0 for r in args.reviewers}
owner = {}
per_video = defaultdict(int)
for c in rows:
    per_video[c["video"]] += 1
for c in convs:
    per_video[c["video"]] += len(c["turns"])
for v in sorted(per_video, key=lambda v: -per_video[v]):
    r = min(load, key=load.get)
    owner[v] = r
    load[r] += per_video[v]

assign = defaultdict(list)            # reviewer -> rows
for c in rows:
    assign[owner[c["video"]]].append(c)
overlap_ids = set(c["id"] for c in random.sample(rows, int(len(rows) * args.overlap))) if rows else set()
for c in rows:
    if c["id"] in overlap_ids:
        others = [r for r in args.reviewers if r != owner[c["video"]]]
        second = random.choice(others) if others else None
        if second:
            assign[second].append(c)


def thumb(rel):
    src = OUT / rel
    dst = THUMBS / src.name
    if not dst.exists():
        im = Image.open(src).convert("RGB")
        im.thumbnail((420, 420))
        im.save(dst, quality=85)
    return dst


HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
HEAD_FONT = Font(color="FFFFFF", bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")
COLS = [("id", 8), ("video", 16), ("time", 12), ("kind", 13), ("question", 48), ("answer", 20),
        ("decision", 11), ("fixed_question", 30), ("fixed_answer", 18), ("notes", 22), ("slide", 60)]

wb = Workbook()
ins = wb.active
ins.title = "Instructions"
text = [
    "HOW TO REVIEW (about 10 seconds per row)",
    "",
    "1. Open the sheet with your name. Each row shows a slide, a question and an answer.",
    "2. In 'decision' choose:",
    "   Keep  - the answer is clearly visible on the slide and the question is clear.",
    "   Drop  - wrong answer, unclear question, answer hard to read, or the speaker probably says it.",
    "   Fix   - small mistake; write the corrected text in fixed_question / fixed_answer.",
    "3. kind = unanswerable: Keep only if the slide really does NOT show the answer.",
    "4. Thumbnails are small; full-size slides are in the frames/ folder (same file name as the id's slide).",
    "5. Some rows appear on two people's sheets on purpose (agreement check). Decide on your own.",
    "6. Conversations sheet: judge each turn; the conversation is kept only if every turn is Keep or Fix.",
    "",
    f"Rows: {len(ans)} answerable, {len(una)} unanswerable, {len(convs)} conversations.",
    "Load per reviewer: " + ", ".join(f"{r}: {len(assign[r])} rows" for r in args.reviewers),
]
for i, t in enumerate(text, 1):
    ins.cell(row=i, column=1, value=t).font = Font(bold=(i == 1), size=12 if i == 1 else 11)
ins.column_dimensions["A"].width = 110


def add_sheet(name, items, is_conv=False):
    ws = wb.create_sheet(name[:31])
    cols = COLS if not is_conv else [("conv_id", 9), ("turn", 6)] + COLS[1:3] + [
        ("question", 44), ("standalone_question", 36), ("answer", 18)] + COLS[6:]
    for j, (h, w) in enumerate(cols, 1):
        cell = ws.cell(row=1, column=j, value=h)
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        ws.column_dimensions[cell.column_letter].width = w
    ws.freeze_panes = "A2"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    dcol = [h for h, _ in cols].index("decision") + 1
    scol = [h for h, _ in cols].index("slide") + 1
    dv = DataValidation(type="list", formula1='"Keep,Drop,Fix"', allow_blank=True)
    ws.add_data_validation(dv)
    r = 2
    for it in items:
        if is_conv:
            for k, t in enumerate(it["turns"]):
                vals = [it["conv_id"], t["turn"], it["video"], it["time"], t["question"],
                        t["standalone_question"], t["answer"], None, None, None, None]
                for j, v in enumerate(vals, 1):
                    ws.cell(row=r, column=j, value=v).alignment = WRAP
                dv.add(ws.cell(row=r, column=dcol))
                if k == 0:
                    ws.add_image(XLImage(str(thumb(it["frame"]))), ws.cell(row=r, column=scol).coordinate)
                ws.row_dimensions[r].height = 60 if k else 170
                r += 1
            r += 1
        else:
            vals = [it["id"], it["video"], it["time"], it["kind"], it["question"], it["answer"],
                    None, None, None, None]
            for j, v in enumerate(vals, 1):
                ws.cell(row=r, column=j, value=v).alignment = WRAP
            dv.add(ws.cell(row=r, column=dcol))
            ws.add_image(XLImage(str(thumb(it["frame"]))), ws.cell(row=r, column=scol).coordinate)
            ws.row_dimensions[r].height = 170
            r += 1


for rv in args.reviewers:
    add_sheet(rv, sorted(assign[rv], key=lambda c: (c["video"], c["start"], c["id"])))
conv_by = defaultdict(list)
for c in convs:
    conv_by[owner.get(c["video"], args.reviewers[0])].append(c)
for rv in args.reviewers:
    if conv_by[rv]:
        add_sheet(f"Conv_{rv}", conv_by[rv], is_conv=True)

dst = OUT / "review" / "review_sheet.xlsx"
wb.save(dst)
json.dump({"owner": owner, "overlap_ids": sorted(overlap_ids), "review_ids": [c["id"] for c in rows]}, open(OUT / "review" / "assignment.json", "w"), indent=1)
print(f"Wrote {dst}")
print(f"{len(ans)} answerable, {len(una)} unanswerable, {len(convs)} conversations; "
      + ", ".join(f"{r}={len(assign[r])}" for r in args.reviewers))
