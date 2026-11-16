#!/usr/bin/env python3
"""
First half of the project: screen index + hybrid retrieval + frame-grounded answering,
compared against baselines, on the transcript-blind question set.

Systems
  ours    hybrid retrieval (BM25 on slide text + BGE-M3 on slide text + CLIP on slide image,
          fused with reciprocal rank fusion) -> top-k screens (images + OCR + nearby transcript)
          -> VLM answers and cites a screen
  b1      transcript-only RAG: top-5 transcript windows (BM25 + BGE-M3) -> answer   [what deployed tools do]
  b3      OCR dump: OCR text of every screen in the video, no images, no retrieval   [mentor's OCR experiment]
  oracle  the gold screen image + its OCR -> answer                                  [reading ceiling]

Metrics
  accuracy, grounded accuracy (correct AND cited screen = gold screen or time IoU > 0.5),
  over-abstention on answerable questions, hallucination rate on unanswerable questions,
  Recall@{1,3,5} and MRR for each retriever and for the fused ranking, 95% bootstrap CIs.

Inputs come from build_dataset.py (its out/ folder): work/<video>/{slides,ocr,transcript}.json
and either final/questions.jsonl (after human review) or candidates.jsonl (auto-verified).

    python run_eval.py --data OUT --results RESULTS --systems ours b1 b3 oracle
"""
import argparse
import json
import math
import random
import re
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="build_dataset.py output folder")
ap.add_argument("--questions", default=None, help="jsonl; default final/questions.jsonl, else candidates.jsonl")
ap.add_argument("--results", required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--embed_model", default="BAAI/bge-m3")
ap.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
ap.add_argument("--systems", nargs="+", default=["ours", "b1", "b3", "oracle"])
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--max_questions", type=int, default=0)
ap.add_argument("--img_side", type=int, default=896, help="longest image side sent to the VLM")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

DATA, RES = Path(args.data).resolve(), Path(args.results).resolve()
(RES / "index" / "small").mkdir(parents=True, exist_ok=True)
LOG = open(RES / "eval.log", "a")
random.seed(args.seed)
np.random.seed(args.seed)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def mmss(t):
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


# ----------------------------------------------------------------------------- text utils (same as builder)
STOP = set("""a an the and or of to in on for with by from at as is are was were be been this that these those
it its into than then there their they we you he she our your not no yes can will would should could may might
do does did have has had which what when where who how why all any each more most other some such only own same
so too very just also but if about over under between per via vs""".split())
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
TOK_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")


def norm_num(tok):
    if re.fullmatch(r"\d{1,3}(,\d{3})+", tok):
        return tok.replace(",", "")
    return tok.replace(",", ".") if re.fullmatch(r"\d+,\d+", tok) else tok


def tokens(text):
    return [norm_num(t) for t in TOK_RE.findall((text or "").lower())]


REFUSALS = ("not found", "not in transcript", "not on slide", "cannot", "can't", "unknown", "not provided",
            "not mentioned", "not shown", "no information", "unanswerable", "not visible", "not available")


def is_refusal(pred):
    p = (pred or "").strip().lower()
    return (not p) or p == "none" or any(p.startswith(r) or r in p[:40] for r in REFUSALS)


def _isfloat(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def norm_ans(s):
    s = (s or "").lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;\"'`()[]{}$")


def same_answer(pred, gold):
    if is_refusal(pred):
        return False
    p, g = norm_ans(pred), norm_ans(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    gn = [float(norm_num(x)) for x in NUM_RE.findall(g) if _isfloat(norm_num(x))]
    pn = [float(norm_num(x)) for x in NUM_RE.findall(p) if _isfloat(norm_num(x))]
    if gn:
        return all(any(math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-9) for b in pn) for a in gn)
    gt, pt = set(tokens(g)) - STOP, set(tokens(p)) - STOP
    if not gt or not pt:
        return g in p or p in g
    inter = len(gt & pt)
    if inter == 0:
        return False
    prec, rec = inter / len(pt), inter / len(gt)
    return rec == 1.0 or (2 * prec * rec / (prec + rec)) >= 0.8


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"answer": text.splitlines()[0] if text else ""}


def iou(a0, a1, b0, b1):
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


# ----------------------------------------------------------------------------- questions
qpath = Path(args.questions) if args.questions else (
    DATA / "final" / "questions.jsonl" if (DATA / "final" / "questions.jsonl").exists() else DATA / "candidates.jsonl")
raw = [json.loads(l) for l in qpath.read_text().splitlines() if l.strip()]
questions = []
for q in raw:
    if "auto_pass" in q and not q["auto_pass"]:
        continue
    answerable = q.get("answerable", q.get("kind") == "answerable")
    sid = q.get("slide_id") or re.sub(r"^.*_(s\d+)\.jpg$", r"\1", q["frame"])
    questions.append({"id": q["id"], "video": q["video"], "slide_id": sid, "start": q["start"], "end": q["end"],
                      "question": q["question"], "answer": q["answer"], "answerable": answerable,
                      "type": q.get("type", "other")})
if args.max_questions:
    random.shuffle(questions)
    questions = sorted(questions[: args.max_questions], key=lambda q: q["id"])
log(f"{len(questions)} questions from {qpath.name} "
    f"({sum(q['answerable'] for q in questions)} answerable, {sum(not q['answerable'] for q in questions)} unanswerable)")

# ----------------------------------------------------------------------------- screens + transcript per video
videos = sorted({q["video"] for q in questions})
V = {}
for vid in videos:
    w = DATA / "work" / vid
    slides = jload(w / "slides.json", [])
    ocr = jload(w / "ocr.json", {})
    segs = jload(w / "transcript.json", [])
    screens = []
    for i, s in enumerate(slides):
        text = ocr.get(s["slide_id"], "")
        text = "" if text.strip().upper() == "NONE" else text
        near = " ".join(g["text"] for g in segs if g["end"] >= s["start"] - 5 and g["start"] <= s["end"] + 5)
        screens.append({**s, "ocr": text, "near": near})
    chunks, cur, c0 = [], [], None                         # 30-second transcript windows for b1
    for g in segs:
        if c0 is None:
            c0 = g["start"]
        cur.append(g)
        if g["end"] - c0 >= 30:
            chunks.append({"start": c0, "end": g["end"], "text": " ".join(x["text"] for x in cur)})
            cur, c0 = [], None
    if cur:
        chunks.append({"start": c0, "end": cur[-1]["end"], "text": " ".join(x["text"] for x in cur)})
    V[vid] = {"screens": screens, "chunks": chunks, "segs": segs}
    log(f"{vid}: {len(screens)} screens, {len(chunks)} transcript windows")


def small_image(vid, s):
    from PIL import Image
    dst = RES / "index" / "small" / f"{vid}_{s['slide_id']}.jpg"
    if not dst.exists():
        im = Image.open(s["frame"]).convert("RGB")
        im.thumbnail((args.img_side, args.img_side))
        im.save(dst, quality=90)
    return str(dst)


# ----------------------------------------------------------------------------- encoders
class Encoders:
    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"Loading {args.embed_model} and {args.clip_model}")
        self.text = SentenceTransformer(args.embed_model, device=self.dev)
        self.clip = CLIPModel.from_pretrained(args.clip_model).to(self.dev).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(args.clip_model)

    def embed_text(self, texts):
        return np.asarray(self.text.encode([t or " " for t in texts], batch_size=16, normalize_embeddings=True,
                                           show_progress_bar=False), dtype=np.float32)

    def clip_images(self, paths):
        from PIL import Image
        out = []
        for i in range(0, len(paths), 16):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 16]]
            with self.torch.no_grad():
                x = self.clip_proc(images=ims, return_tensors="pt").to(self.dev)
                e = self.clip.visual_projection(self.clip.vision_model(pixel_values=x['pixel_values']).pooler_output)
            out.append(self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)

    def clip_text(self, texts):
        with self.torch.no_grad():
            x = self.clip_proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.dev)
            e = self.clip.text_projection(self.clip.text_model(input_ids=x['input_ids'], attention_mask=x['attention_mask']).pooler_output)
        return self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


class MockEncoders:
    """Hashed bag-of-words vectors; lets the pipeline run without models."""
    D = 256

    def _vec(self, text):
        v = np.zeros(self.D, np.float32)
        for t in tokens(text):
            v[zlib.crc32(t.encode()) % self.D] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_text(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.D), np.float32)

    def clip_images(self, paths):
        return np.random.RandomState(0).randn(len(paths), self.D).astype(np.float32) / 16

    def clip_text(self, texts):
        return np.stack([self._vec(t) for t in texts])


enc = MockEncoders() if args.mock else Encoders()


def bm25_scores(docs, query):
    from rank_bm25 import BM25Okapi
    corpus = [tokens(d) or ["_"] for d in docs]
    return np.asarray(BM25Okapi(corpus).get_scores(tokens(query) or ["_"]), dtype=np.float32)


def rank_of(scores):
    return list(np.argsort(-np.asarray(scores), kind="stable"))


def rrf(rankings, k=60):
    agg = defaultdict(float)
    for r in rankings:
        for pos, idx in enumerate(r):
            agg[int(idx)] += 1.0 / (k + pos + 1)
    return sorted(agg, key=lambda i: -agg[i])


# build / cache index embeddings
for vid in videos:
    cache = RES / "index" / f"{vid}{'_mock' if args.mock else ''}.npz"
    sc = V[vid]["screens"]
    if cache.exists():
        z = np.load(cache)
        V[vid]["e_text"], V[vid]["e_img"], V[vid]["e_chunk"] = z["text"], z["img"], z["chunk"]
        continue
    V[vid]["e_text"] = enc.embed_text([s["ocr"] for s in sc])
    V[vid]["e_img"] = enc.clip_images([small_image(vid, s) for s in sc])
    V[vid]["e_chunk"] = enc.embed_text([c["text"] for c in V[vid]["chunks"]])
    np.savez(cache, text=V[vid]["e_text"], img=V[vid]["e_img"], chunk=V[vid]["e_chunk"])
log("Index ready")


def retrieve(q):
    v, sc = V[q["video"]], V[q["video"]]["screens"]
    if not sc:
        return {"bm25": [], "dense": [], "clip": [], "fused": []}
    qt = enc.embed_text([q["question"]])[0]
    qc = enc.clip_text([q["question"]])[0]
    r = {"bm25": rank_of(bm25_scores([s["ocr"] for s in sc], q["question"])),
         "dense": rank_of(v["e_text"] @ qt),
         "clip": rank_of(v["e_img"] @ qc)}
    r["fused"] = rrf([r["bm25"], r["dense"], r["clip"]])
    return r


def retrieve_chunks(q, k=5):
    v = V[q["video"]]
    if not v["chunks"]:
        return []
    qt = enc.embed_text([q["question"]])[0]
    fused = rrf([rank_of(bm25_scores([c["text"] for c in v["chunks"]], q["question"])),
                 rank_of(v["e_chunk"] @ qt)])
    return [v["chunks"][i] for i in fused[:k]]


# ----------------------------------------------------------------------------- answer model
RULES = ("Give a short answer only: a number, a word, a short phrase or a formula. "
         "If the information needed is not available, the answer must be exactly NOT FOUND.")


class VLM:
    def __init__(self, name):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoM
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration as AutoM
        self.torch = torch
        log(f"Loading {name}")
        self.model = AutoM.from_pretrained(name, dtype="auto", device_map="auto").eval()
        self.proc = AutoProcessor.from_pretrained(name)

    def ask(self, content, max_new_tokens=96, hint=None):
        msgs = [{"role": "user", "content": content}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


class MockVLM:
    """Answers correctly only if the gold screen is among the inputs (uses a hint the real model never sees)."""

    def ask(self, content, max_new_tokens=96, hint=None):
        text = " ".join(c.get("text", "") for c in content if c["type"] == "text")
        if hint and hint["answerable"] and f"[{hint['slide_id']}]" in text:
            sid = re.search(r"Screen (S\d+) \[" + hint["slide_id"] + r"\]", text)
            return json.dumps({"answer": hint["answer"], "screen": sid.group(1) if sid else None})
        return json.dumps({"answer": "NOT FOUND", "screen": None})


vlm = None


def screen_block(vid, s, label, with_image=True, ocr_chars=1500, near_chars=400):
    head = f"Screen {label} [{s['slide_id']}] (shown {mmss(s['start'])}-{mmss(s['end'])})"
    parts = []
    if with_image:
        parts.append({"type": "text", "text": head + ":"})
        parts.append({"type": "image", "image": small_image(vid, s)})
        head = ""
    body = f"{head}\nText read from this screen: {s['ocr'][:ocr_chars] or '(none)'}"
    if near_chars:
        body += f"\nWhat the speaker says around this time: {s['near'][:near_chars] or '(nothing)'}"
    parts.append({"type": "text", "text": body.strip()})
    return parts


def run_system(name, q):
    vid, sc = q["video"], V[q["video"]]["screens"]
    shown, ret = [], None
    if name in ("ours", "ours_dense"):
        ret = retrieve(q)
        shown = [sc[i] for i in ret["dense" if name == "ours_dense" else "fused"][: args.k]]
        content = []
        for j, s in enumerate(shown):
            content += screen_block(vid, s, f"S{j + 1}")
        content.append({"type": "text", "text": (
            "These are the screens from a lecture video most relevant to the question.\n"
            f"Question: {q['question']}\n{RULES}\n"
            'Return ONLY JSON: {"answer": "...", "screen": "S<number of the screen you used, or null>"}')})
    elif name == "oracle":
        gold = next((s for s in sc if s["slide_id"] == q["slide_id"]), None)
        shown = [gold] if gold else []
        content = (screen_block(vid, gold, "S1") if gold else []) + [{"type": "text", "text": (
            f"Question: {q['question']}\n{RULES}\n"
            'Return ONLY JSON: {"answer": "...", "screen": "S1 or null"}')}]
    elif name == "b1":
        chunks = retrieve_chunks(q)
        ctx = "\n".join(f"[{mmss(c['start'])}-{mmss(c['end'])}] {c['text']}" for c in chunks)
        content = [{"type": "text", "text": (
            f"Transcript excerpts from a lecture video:\n{ctx}\n\nQuestion: {q['question']}\n{RULES}\n"
            'Return ONLY JSON: {"answer": "..."}')}]
    elif name == "b3":
        shown = sc
        blocks, total = [], 0
        for j, s in enumerate(sc):
            b = f"Screen S{j + 1} [{s['slide_id']}] ({mmss(s['start'])}-{mmss(s['end'])}): {s['ocr'][:800]}"
            if total + len(b) > 24000:
                break
            blocks.append(b)
            total += len(b)
        content = [{"type": "text", "text": (
            "Text read by OCR from every screen of a lecture video:\n" + "\n".join(blocks) +
            f"\n\nQuestion: {q['question']}\n{RULES}\n"
            'Return ONLY JSON: {"answer": "...", "screen": "S<number> or null"}')}]
    else:
        raise ValueError(name)
    raw = vlm.ask(content, hint=q if args.mock else None)
    out = parse_json(raw)
    ans = str(out.get("answer", "")).strip()
    cited = None
    m = re.fullmatch(r"\s*S?(\d+)\s*", str(out.get("screen") or ""))
    if m and shown:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(shown):
            cited = shown[idx]
    return {"system": name, "id": q["id"], "raw": raw, "answer": ans,
            "cited_slide": cited["slide_id"] if cited else None,
            "cited_window": [cited["start"], cited["end"]] if cited else None,
            "retrieval": {k: [sc[i]["slide_id"] for i in v[:10]] for k, v in ret.items()} if ret else None}


# ----------------------------------------------------------------------------- run (resumable)
pred_path = RES / "predictions.jsonl"
done = set()
if pred_path.exists():
    for l in pred_path.read_text().splitlines():
        if l.strip():
            p = json.loads(l)
            done.add((p["system"], p["id"]))
todo = [(s, q) for s in args.systems for q in questions if (s, q["id"]) not in done]
log(f"{len(todo)} system x question runs to do ({len(done)} cached)")
if todo:
    vlm = MockVLM() if args.mock else VLM(args.model)
t0 = time.time()
with open(pred_path, "a") as f:
    for n, (s, q) in enumerate(todo, 1):
        p = run_system(s, q)
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
        f.flush()
        if n % 20 == 0 or n == len(todo):
            el = time.time() - t0
            log(f"  {n}/{len(todo)} done, {el / n:.1f}s each, ~{el / n * (len(todo) - n) / 60:.0f} min left")

# ----------------------------------------------------------------------------- metrics
preds = {}
for l in pred_path.read_text().splitlines():
    if l.strip():
        p = json.loads(l)
        preds[(p["system"], p["id"])] = p
Q = {q["id"]: q for q in questions}


def boot_ci(vals, n=1000):
    if not vals:
        return (None, None)
    arr = np.asarray(vals, dtype=float)
    rs = np.random.RandomState(0)
    means = [arr[rs.randint(0, len(arr), len(arr))].mean() for _ in range(n)]
    return (round(float(np.percentile(means, 2.5)) * 100, 1), round(float(np.percentile(means, 97.5)) * 100, 1))


def pct(x):
    return round(100 * float(np.mean(x)), 1) if len(x) else None


metrics, rows_by_sys = {}, {}
for s in args.systems:
    ans_rows, una_rows = [], []
    for q in questions:
        p = preds.get((s, q["id"]))
        if not p:
            continue
        correct = same_answer(p["answer"], q["answer"]) if q["answerable"] else False
        grounded = bool(correct and p["cited_window"] and (
            p["cited_slide"] == q["slide_id"] or iou(*p["cited_window"], q["start"], q["end"]) > 0.5))
        refused = is_refusal(p["answer"])
        (ans_rows if q["answerable"] else una_rows).append(
            {"id": q["id"], "type": q["type"], "correct": correct, "grounded": grounded, "refused": refused})
    acc = [r["correct"] for r in ans_rows]
    by_type = defaultdict(list)
    for r in ans_rows:
        by_type[r["type"]].append(r["correct"])
    metrics[s] = {
        "n_answerable": len(ans_rows), "n_unanswerable": len(una_rows),
        "accuracy": pct(acc), "accuracy_ci95": boot_ci(acc),
        "grounded_accuracy": pct([r["grounded"] for r in ans_rows]) if s not in ("b1",) else None,
        "over_abstention": pct([r["refused"] for r in ans_rows]),
        "hallucination_rate": pct([not r["refused"] for r in una_rows]),
        "accuracy_by_type": {t: pct(v) for t, v in sorted(by_type.items())},
    }
    rows_by_sys[s] = ans_rows

retr = {}
if "ours" in args.systems:
    for key in ("bm25", "dense", "clip", "fused"):
        rr, hits = [], {1: [], 3: [], 5: []}
        for q in questions:
            p = preds.get(("ours", q["id"]))
            if not q["answerable"] or not p or not p["retrieval"]:
                continue
            lst = p["retrieval"][key]
            pos = lst.index(q["slide_id"]) + 1 if q["slide_id"] in lst else None
            rr.append(1.0 / pos if pos else 0.0)
            for k in hits:
                hits[k].append(bool(pos and pos <= k))
        retr[key] = {f"R@{k}": pct(v) for k, v in hits.items()} | {"MRR": round(float(np.mean(rr)), 3) if rr else None}
metrics["_retrieval"] = retr
metrics["_info"] = {"questions_file": str(qpath), "n_questions": len(questions), "n_videos": len(videos),
                    "answer_model": "mock" if args.mock else args.model, "k": args.k,
                    "text_encoder": args.embed_model, "image_encoder": args.clip_model}
json.dump(metrics, open(RES / "metrics.json", "w"), indent=1)

# ----------------------------------------------------------------------------- LaTeX tables + examples
NAMES = {"b1": "B1 transcript RAG", "b3": "B3 OCR dump",
         "ours": f"Ours v0 (top-{args.k})", "ours_dense": "Ours, dense only", "oracle": "Oracle screen"}
fmt = lambda x: "--" if x is None else f"{x:.1f}"
lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\textbf{System} & \textbf{Acc} & \textbf{G-Acc} & \textbf{Abst.} & \textbf{Hall.} \\", r"\midrule"]
for s in ["b1", "b3", "ours", "ours_dense", "oracle"]:
    if s in metrics:
        m = metrics[s]
        lines.append(f"{NAMES[s]} & {fmt(m['accuracy'])} & {fmt(m['grounded_accuracy'])} & "
                     f"{fmt(m['over_abstention'])} & {fmt(m['hallucination_rate'])} \\\\")
any_m = next(iter(metrics.values()))
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Preliminary results on " + str(any_m["n_answerable"]) + r" answerable and "
          + str(any_m["n_unanswerable"]) + r" unanswerable questions (\%). Acc: answer correct; G-Acc: correct and "
          r"citing the gold screen; Abst.: refusals on answerable questions; Hall.: answers given to "
          r"unanswerable questions (lower is better).}", r"\label{tab:prelim}", r"\end{table}"]
(RES / "results_table.tex").write_text("\n".join(lines) + "\n")

if retr:
    rn = {"bm25": "BM25 (text)", "dense": "BGE-M3 (text)", "clip": "CLIP (image)",
          "fused": "RRF fusion"}
    t = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\textbf{Retriever} & \textbf{R@1} & \textbf{R@3} & \textbf{R@5} & \textbf{MRR} \\", r"\midrule"]
    for key in ("bm25", "dense", "clip", "fused"):
        r = retr[key]
        mrr = "--" if r["MRR"] is None else f"{r['MRR']:.3f}"
        t.append(f"{rn[key]} & {fmt(r['R@1'])} & {fmt(r['R@3'])} & {fmt(r['R@5'])} & {mrr} \\\\")
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Screen retrieval on answerable questions: share of questions whose gold screen is in the "
          r"top $k$ (\%), and mean reciprocal rank.}", r"\label{tab:retrieval}", r"\end{table}"]
    (RES / "retrieval_table.tex").write_text("\n".join(t) + "\n")

ex = ["# Example predictions\n"]
for q in questions[:]:
    if len(ex) > 40:
        break
    line = [f"**{q['id']}** ({q['video']} {mmss(q['start'])}) {q['question']}  \ngold: `{q['answer']}`"]
    for s in args.systems:
        p = preds.get((s, q["id"]))
        if p:
            ok = same_answer(p["answer"], q["answer"]) if q["answerable"] else is_refusal(p["answer"])
            line.append(f"- {s}: `{p['answer']}` {'OK' if ok else 'X'}  (cited {p['cited_slide']})")
    ex.append("\n".join(line) + "\n")
(RES / "examples.md").write_text("\n".join(ex))

log("RESULTS " + json.dumps({s: {k: metrics[s][k] for k in ("accuracy", "grounded_accuracy", "over_abstention",
                                                            "hallucination_rate")} for s in args.systems}))
log("RETRIEVAL " + json.dumps(retr))
log("DONE")
