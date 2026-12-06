#!/usr/bin/env python3
"""
Version 2 (after professor feedback, Dec 2026). Adds to run_eval.py:
  * LLM embedder for dense search (default Qwen3-Embedding-0.6B, replaces BGE-M3)
  * weighted RRF (CLIP down-weighted) -> top-`pool` candidates -> LLM re-ranker (Qwen3-Reranker-0.6B)
  * dynamic k: if the re-ranker is confident, send 1-3 screens instead of always 5
  * video baseline: a VLM sees frames sampled uniformly from the whole video, no retrieval
  * timing per question, images per question, retrieval R@{1,3,5,10,20}

New systems
  v2      weighted RRF -> LLM re-rank -> dynamic k -> VLM answer        [our improved system]
  v2_k5   same as v2 but always 5 screens                                [isolates dynamic k]
  video   uniformly sampled frames of the whole video -> VLM answer     [video-LLM baseline]
Old systems (ours, ours_dense, b1, b3, oracle) still work.

    python run_eval_v2.py --data OUT --results RESULTS --video_dir VIDEOS --systems v2 v2_k5 video b1 b3 oracle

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
ap.add_argument("--embed_model", default="Qwen/Qwen3-Embedding-0.6B")
ap.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
ap.add_argument("--systems", nargs="+", default=["v2", "v2_k5", "video", "b1", "b3", "oracle"])
ap.add_argument("--reranker", default="Qwen/Qwen3-Reranker-0.6B")
ap.add_argument("--pool", type=int, default=20, help="candidates passed to the re-ranker")
ap.add_argument("--w_clip", type=float, default=0.3, help="CLIP weight in weighted RRF (BM25 and dense = 1)")
ap.add_argument("--dyn_hi", type=float, default=0.8, help="re-ranker P(yes) above which the top screen counts as confident")
ap.add_argument("--dyn_ratio", type=float, default=0.5, help="keep screens scoring >= ratio * top score (when confident)")
ap.add_argument("--video_dir", default=None, help="folder with the video files (for the video baseline)")
ap.add_argument("--video_frames", type=int, default=48)
ap.add_argument("--video_side", type=int, default=448)
ap.add_argument("--video_sample", type=int, default=0, help="run the video baseline on only N random questions (0 = all)")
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
                      "type": q.get("type", "other"), "video_file": q.get("video_file")})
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
        self.text.max_seq_length = 1024
        self.qprefix = ("Instruct: Given a question about a lecture video, retrieve the slide text that answers it\nQuery: "
                        if "qwen3-embedding" in args.embed_model.lower() else "")
        self.clip = CLIPModel.from_pretrained(args.clip_model).to(self.dev).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(args.clip_model)

    def embed_text(self, texts, query=False):
        if query and self.qprefix:
            texts = [self.qprefix + t for t in texts]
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

    def embed_text(self, texts, query=False):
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


def rrf(rankings, k=60, weights=None):
    agg = defaultdict(float)
    weights = weights or [1.0] * len(rankings)
    for w, r in zip(weights, rankings):
        for pos, idx in enumerate(r):
            agg[int(idx)] += w / (k + pos + 1)
    return sorted(agg, key=lambda i: -agg[i])


# build / cache index embeddings
TIMING = {"index_secs": {}}
for vid in videos:
    _t0 = time.time()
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
    TIMING["index_secs"][vid] = round(time.time() - _t0, 1)
log("Index ready")


def retrieve(q):
    v, sc = V[q["video"]], V[q["video"]]["screens"]
    if not sc:
        return {"bm25": [], "dense": [], "clip": [], "fused": []}
    qt = enc.embed_text([q["question"]], query=True)[0]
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
    qt = enc.embed_text([q["question"]], query=True)[0]
    fused = rrf([rank_of(bm25_scores([c["text"] for c in v["chunks"]], q["question"])),
                 rank_of(v["e_chunk"] @ qt)])
    return [v["chunks"][i] for i in fused[:k]]


# ----------------------------------------------------------------------------- v2: LLM re-ranker + dynamic k
RR_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
             "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
RR_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RR_INSTR = "Given a question about a lecture video, judge whether this screen (its slide text and what is said then) contains the answer"


class Reranker:
    """Qwen3-Reranker: score = P("yes") that the document answers the query."""

    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        log(f"Loading re-ranker {name}")
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(
            "cuda" if torch.cuda.is_available() else "cpu").eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def score(self, query, docs, bs=10):
        out = []
        for i in range(0, len(docs), bs):
            texts = [RR_PREFIX + f"<Instruct>: {RR_INSTR}\n<Query>: {query}\n<Document>: {d}" + RR_SUFFIX
                     for d in docs[i:i + bs]]
            x = self.tok(texts, padding=True, truncation=True, max_length=2048, add_special_tokens=False,
                         return_tensors="pt").to(self.m.device)
            with self.torch.inference_mode():
                lg = self.m(**x).logits[:, -1, :]
            two = self.torch.stack([lg[:, self.no], lg[:, self.yes]], dim=1).float().log_softmax(dim=1)
            out += two[:, 1].exp().cpu().tolist()
        return out


class MockReranker:
    def score(self, query, docs):
        qv = enc.embed_text([query], query=True)[0]
        return [float((enc.embed_text([d])[0] @ qv + 1) / 2) for d in docs]


rer = None
RV2 = {}


def doc_text(s):
    return f"Slide text: {s['ocr'][:1200] or '(none)'}\nSpeaker around this time: {s['near'][:300] or '(nothing)'}"


def dyn_k(scores):
    if not scores:
        return args.k
    top = scores[0]
    if top < args.dyn_hi:                                   # not confident -> show the full k
        return args.k
    return max(1, min(args.k, sum(1 for x in scores[:args.k] if x >= args.dyn_ratio * top)))


def retrieve_v2(q):
    global rer
    if q["id"] in RV2:
        return RV2[q["id"]]
    if rer is None:
        rer = MockReranker() if args.mock else Reranker(args.reranker)
    sc = V[q["video"]]["screens"]
    r = retrieve(q)
    if not sc:
        RV2[q["id"]] = (r | {"wfused": [], "rerank": []}, [], args.k, 0.0)
        return RV2[q["id"]]
    r["wfused"] = rrf([r["bm25"], r["dense"], r["clip"]], weights=[1.0, 1.0, args.w_clip])
    cand = r["wfused"][: args.pool]
    t0 = time.time()
    scores = rer.score(q["question"], [doc_text(sc[i]) for i in cand])
    secs = time.time() - t0
    order = sorted(range(len(cand)), key=lambda j: -scores[j])
    r["rerank"] = [cand[j] for j in order]
    srt = [scores[j] for j in order]
    RV2[q["id"]] = (r, srt, dyn_k(srt), secs)
    return RV2[q["id"]]


def video_frames(q):
    """Frames sampled uniformly over the whole video (cached)."""
    vid = q["video"]
    d = RES / "vframes" / vid
    if d.exists() and len(list(d.glob("*.jpg"))) >= args.video_frames:
        return sorted(d.glob("*.jpg"))
    d.mkdir(parents=True, exist_ok=True)
    sc, segs = V[vid]["screens"], V[vid]["segs"]
    dur = max([s["end"] for s in sc] + [g["end"] for g in segs] + [1.0])
    src = Path(args.video_dir) / q["video_file"] if (args.video_dir and q.get("video_file")) else None
    if args.mock or not src or not src.exists():          # fallback: nearest screen image (no video file)
        from PIL import Image
        log(f"  video file missing for {vid}: using screen images as frames")
        for i in range(args.video_frames):
            t = (i + 0.5) * dur / args.video_frames
            s = min(sc, key=lambda s: 0 if s["start"] <= t <= s["end"] else min(abs(t - s["start"]), abs(t - s["end"])))
            im = Image.open(s["frame"]).convert("RGB")
            im.thumbnail((args.video_side, args.video_side))
            im.save(d / f"{i:03d}_{int(t):05d}.jpg", quality=85)
    else:
        import subprocess
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ff = "ffmpeg"
        for i in range(args.video_frames):
            t = (i + 0.5) * dur / args.video_frames
            subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.1f}", "-i", str(src),
                            "-frames:v", "1", "-vf", f"scale='min({args.video_side},iw)':-2", "-q:v", "4",
                            str(d / f"{i:03d}_{int(t):05d}.jpg")], check=False)
    return sorted(d.glob("*.jpg"))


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
    shown, ret, extra = [], None, {}
    if name in ("v2", "v2_k5"):
        ret, scores, kd, rsecs = retrieve_v2(q)
        k = kd if name == "v2" else args.k
        shown = [sc[i] for i in ret["rerank"][:k]]
        extra = {"k_used": k, "rerank_top": round(scores[0], 3) if scores else None, "rerank_secs": round(rsecs, 2)}
        content = []
        for j, s in enumerate(shown):
            content += screen_block(vid, s, f"S{j + 1}")
        content.append({"type": "text", "text": (
            "These are the screens from a lecture video most relevant to the question.\n"
            f"Question: {q['question']}\n{RULES}\n"
            'Return ONLY JSON: {"answer": "...", "screen": "S<number of the screen you used, or null>"}')})
    elif name == "video":
        frames = video_frames(q)
        content = [{"type": "text", "text": f"These are {len(frames)} frames sampled evenly from a lecture video."}]
        for f in frames:
            t = int(f.stem.split("_")[1])
            content += [{"type": "text", "text": f"Frame at {mmss(t)}:"}, {"type": "image", "image": str(f)}]
        content.append({"type": "text", "text": (
            f"Question: {q['question']}\n{RULES}\n" 'Return ONLY JSON: {"answer": "..."}')})
        extra = {"n_frames": len(frames)}
    elif name in ("ours", "ours_dense"):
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
    t_ans = time.time()
    raw = vlm.ask(content, hint=q if args.mock else None)
    extra["answer_secs"] = round(time.time() - t_ans, 2)
    extra["n_images"] = sum(1 for c in content if c["type"] == "image")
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
            "shown": [s["slide_id"] for s in shown] if name not in ("b3", "video") else None,
            "retrieval": {k: [sc[i]["slide_id"] for i in v[:args.pool]] for k, v in ret.items()} if ret else None,
            **extra}


# ----------------------------------------------------------------------------- run (resumable)
pred_path = RES / "predictions.jsonl"
done = set()
if pred_path.exists():
    for l in pred_path.read_text().splitlines():
        if l.strip():
            p = json.loads(l)
            done.add((p["system"], p["id"]))
VSAMPLE = None
if args.video_sample and args.video_sample < len(questions):
    VSAMPLE = set(q["id"] for q in random.Random(1).sample(questions, args.video_sample))
todo = [(s, q) for s in args.systems for q in questions if (s, q["id"]) not in done
        and not (s == "video" and VSAMPLE is not None and q["id"] not in VSAMPLE)]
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
        "grounded_accuracy": pct([r["grounded"] for r in ans_rows]) if s not in ("b1", "video") else None,
        "over_abstention": pct([r["refused"] for r in ans_rows]),
        "hallucination_rate": pct([not r["refused"] for r in una_rows]),
        "accuracy_by_type": {t: pct(v) for t, v in sorted(by_type.items())},
    }
    ps = [preds[(s, q["id"])] for q in questions if (s, q["id"]) in preds]
    secs = [p.get("answer_secs", 0) + p.get("rerank_secs", 0) for p in ps if "answer_secs" in p]
    if secs:
        metrics[s]["avg_secs_per_question"] = round(float(np.mean(secs)), 2)
        metrics[s]["avg_images_per_question"] = round(float(np.mean([p.get("n_images", 0) for p in ps])), 2)
    if any("k_used" in p for p in ps):
        metrics[s]["avg_k"] = round(float(np.mean([p["k_used"] for p in ps if "k_used" in p])), 2)
    gin = [(q, preds[(s, q["id"])]) for q in questions if q["answerable"] and (s, q["id"]) in preds
           and preds[(s, q["id"])].get("shown") is not None]
    if gin and s not in ("b1",):
        hit = [same_answer(p["answer"], q["answer"]) for q, p in gin if q["slide_id"] in p["shown"]]
        metrics[s]["gold_screen_shown"] = pct([q["slide_id"] in p["shown"] for q, p in gin])
        metrics[s]["accuracy_when_gold_shown"] = pct(hit)
    rows_by_sys[s] = ans_rows

retr = {}
for rs in [x for x in ("ours", "v2", "v2_k5") if x in args.systems]:
    if rs == "v2_k5" and "v2" in args.systems:
        continue
    keys = ("bm25", "dense", "clip", "fused") if rs == "ours" else ("bm25", "dense", "clip", "fused", "wfused", "rerank")
    for key in keys:
        rr, hits = [], {1: [], 3: [], 5: [], 10: [], 20: []}
        for q in questions:
            p = preds.get((rs, q["id"]))
            if not q["answerable"] or not p or not p["retrieval"]:
                continue
            lst = p["retrieval"].get(key, [])
            pos = lst.index(q["slide_id"]) + 1 if q["slide_id"] in lst else None
            rr.append(1.0 / pos if pos else 0.0)
            for k in hits:
                hits[k].append(bool(pos and pos <= k))
        retr[f"{rs}:{key}"] = {f"R@{k}": pct(v) for k, v in hits.items()} | {"MRR": round(float(np.mean(rr)), 3) if rr else None}
metrics["_retrieval"] = retr
TIMING["avg_index_secs_per_video"] = round(float(np.mean(list(TIMING["index_secs"].values()))), 1) if TIMING["index_secs"] else None
metrics["_timing"] = TIMING
if VSAMPLE is not None:                                     # fair comparison on the video-baseline subset
    sub = {}
    for s in args.systems:
        acc = [same_answer(preds[(s, i)]["answer"], Q[i]["answer"]) for i in VSAMPLE
               if Q[i]["answerable"] and (s, i) in preds]
        sub[s] = {"n": len(acc), "accuracy": pct(acc)}
    metrics["_video_subset"] = sub
metrics["_info"] = {"questions_file": str(qpath), "n_questions": len(questions), "n_videos": len(videos),
                    "answer_model": "mock" if args.mock else args.model, "k": args.k,
                    "text_encoder": args.embed_model, "image_encoder": args.clip_model, "reranker": args.reranker,
                    "pool": args.pool, "w_clip": args.w_clip, "dyn_hi": args.dyn_hi, "dyn_ratio": args.dyn_ratio,
                    "video_frames": args.video_frames}
json.dump(metrics, open(RES / "metrics.json", "w"), indent=1)

# ----------------------------------------------------------------------------- LaTeX tables + examples
NAMES = {"b1": "B1 transcript RAG", "b3": "B3 OCR dump",
         "ours": f"Ours v0 (top-{args.k})", "ours_dense": "Ours, dense only", "oracle": "Oracle screen",
         "video": f"Video VLM ({args.video_frames} frames)", "v2_k5": "Ours v2, re-rank, k=5",
         "v2": "Ours v2, re-rank, dynamic k"}
fmt = lambda x: "--" if x is None else f"{x:.1f}"
lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\textbf{System} & \textbf{Acc} & \textbf{G-Acc} & \textbf{Abst.} & \textbf{Hall.} \\", r"\midrule"]
for s in ["b1", "b3", "video", "ours", "ours_dense", "v2_k5", "v2", "oracle"]:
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
    rn = {"bm25": "BM25 (text)", "dense": "Dense (text)", "clip": "CLIP (image)",
          "fused": "RRF fusion", "wfused": "Weighted RRF", "rerank": "LLM re-rank"}
    t = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\textbf{Retriever} & \textbf{R@1} & \textbf{R@3} & \textbf{R@5} & \textbf{MRR} \\", r"\midrule"]
    for key in retr:
        r = retr[key]
        mrr = "--" if r["MRR"] is None else f"{r['MRR']:.3f}"
        t.append(f"{key.split(':')[0]} {rn[key.split(':')[1]]} & {fmt(r['R@1'])} & {fmt(r['R@3'])} & {fmt(r['R@5'])} & {mrr} \\\\")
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
