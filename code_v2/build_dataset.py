#!/usr/bin/env python3
"""
Build a transcript-blind video QA dataset from lecture videos (e.g. SlideSpeech).

Pipeline (every stage is cached under <out>/work/<video>/, so re-running resumes):
  1. frames      sample frames with ffmpeg (default 1 frame / 2 s)
  2. slides      collapse near-identical frames into slides (perceptual hash),
                 keep the LAST frame of each run, drop slides shown < 4 s
  3. transcript  SlideSpeech Kaldi files (segments + text) if found,
                 otherwise faster-whisper on the video
  4. ocr         the VLM transcribes all text on each slide
  5. unspoken    text on the slide that never appears in the transcript
  6. rank        keep the videos with the most unspoken content
  7. generate    VLM writes questions whose answers are unspoken slide text
  8. gates       (a) lexical: answer not in transcript
                 (b) transcript-only: VLM given ONLY the transcript must fail
                 (c) image check: VLM given ONLY the slide must give the same answer
  9. trick       unanswerable questions (must be refused by both checks)
 10. dialogues   3-turn conversations with references like "that slide"

Output: <out>/candidates.jsonl, <out>/conversations.jsonl, <out>/frames/, <out>/summary.json
Then run make_review.py -> humans mark Keep/Drop -> finalize.py.
"""
import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------- args
ap = argparse.ArgumentParser()
ap.add_argument("--video_dirs", nargs="+", required=True, help="folders containing lecture videos")
ap.add_argument("--related_dir", default=None, help="extracted SlideSpeech related_files (transcripts)")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--whisper_model", default="large-v3")
ap.add_argument("--max_videos", type=int, default=46, help="videos to scan")
ap.add_argument("--keep_videos", type=int, default=24, help="videos to generate questions from")
ap.add_argument("--fps", type=float, default=0.5)
ap.add_argument("--min_slide_sec", type=float, default=4.0)
ap.add_argument("--hash_thresh", type=int, default=6, help="phash distance that starts a new slide")
ap.add_argument("--slides_per_video", type=int, default=8)
ap.add_argument("--q_per_slide", type=int, default=2)
ap.add_argument("--trick_frac", type=float, default=0.6, help="share of selected slides that get a trick question")
ap.add_argument("--n_conversations", type=int, default=60)
ap.add_argument("--mock", action="store_true", help="no GPU: fake model, for testing the plumbing")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

OUT = Path(args.out).resolve()
WORK = OUT / "work"
FRAMES_OUT = OUT / "frames"
for d in (WORK, FRAMES_OUT):
    d.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "build.log", "a")
random.seed(args.seed)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def jsave(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def mmss(t):
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


# ----------------------------------------------------------------------------- text utils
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


def number_spoken(tok, spoken):
    """True if a written number also appears as words, e.g. 27.4 -> twenty seven point four."""
    try:
        from num2words import num2words
        val = float(tok)
        words = num2words(int(val) if val.is_integer() else val)
    except Exception:
        return False
    w = [x for x in re.findall(r"[a-z]+", words.lower()) if x != "and"]
    return bool(w) and all(x in spoken for x in w)


def is_spoken(tok, spoken):
    if tok in spoken:
        return True
    if NUM_RE.fullmatch(tok):
        return number_spoken(tok, spoken)
    return False


def answer_spoken(answer, spoken):
    """Lexical gate: every content token of the answer is somewhere in the transcript."""
    toks = [t for t in tokens(answer) if t not in STOP]
    return bool(toks) and all(is_spoken(t, spoken) for t in toks)


REFUSALS = ("not in transcript", "not on slide", "cannot", "can't", "unknown", "not provided",
            "not mentioned", "not shown", "no information", "unanswerable", "none")


def is_refusal(pred):
    p = (pred or "").strip().lower()
    return (not p) or any(p.startswith(r) or r in p[:40] for r in REFUSALS)


def norm_ans(s):
    s = (s or "").lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s]+", " ", s)
    return s.strip(" .,:;\"'`()[]{}")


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


def _isfloat(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def parse_json(text, want="list"):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    pat = r"\[.*\]" if want == "list" else r"\{.*\}"
    m = re.search(pat, text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ----------------------------------------------------------------------------- videos
VIDEO_EXT = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv"}
videos = []
for d in args.video_dirs:
    videos += [p for p in sorted(Path(d).rglob("*")) if p.suffix.lower() in VIDEO_EXT]
videos = videos[: args.max_videos]
if not videos:
    sys.exit(f"No videos found in {args.video_dirs}")
log(f"Found {len(videos)} videos")


def vid_id(p):
    return re.sub(r"[^A-Za-z0-9_\-]", "_", p.stem)


# ----------------------------------------------------------------------------- 1+2 frames & slides
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


def extract_slides(video, wdir):
    cache = wdir / "slides.json"
    if cache.exists():
        return jload(cache)
    import imagehash
    from PIL import Image, ImageStat

    fdir = wdir / "frames"
    if not (fdir.exists() and any(fdir.iterdir())):
        fdir.mkdir(parents=True, exist_ok=True)
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(video),
               "-vf", f"fps={args.fps},scale=960:-2", "-q:v", "3", str(fdir / "%06d.jpg")]
        subprocess.run(cmd, check=True)
    frames = sorted(fdir.glob("*.jpg"))
    step = 1.0 / args.fps
    runs, cur, prev_h = [], [], None
    for i, f in enumerate(frames):
        im = Image.open(f).convert("L")
        if max(ImageStat.Stat(im).stddev) < 8:          # blank / black frame
            if cur:
                runs.append(cur)
            cur, prev_h = [], None
            continue
        h = imagehash.phash(im)
        if prev_h is not None and (h - prev_h) > args.hash_thresh:
            runs.append(cur)
            cur = []
        cur.append((i * step, f))
        prev_h = h
    if cur:
        runs.append(cur)
    slides = []
    for r in runs:
        start, end = r[0][0], r[-1][0] + step
        if end - start < args.min_slide_sec:
            continue
        slides.append({"slide_id": f"s{len(slides):03d}", "start": round(start, 1),
                       "end": round(end, 1), "frame": str(r[-1][1])})   # keep LAST frame of the run
    jsave(cache, slides)
    return slides


# ----------------------------------------------------------------------------- 3 transcripts
def load_kaldi(related_dir):
    """rec_id -> [ {start,end,text} ] from every segments/text pair found."""
    out = defaultdict(list)
    if not related_dir:
        return out
    for seg in Path(related_dir).rglob("segments"):
        txt = seg.with_name("text")
        if not txt.exists():
            continue
        words = {}
        for line in txt.read_text(errors="ignore").splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                words[parts[0]] = parts[1]
        for line in seg.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[0] in words:
                out[parts[1]].append({"start": float(parts[2]), "end": float(parts[3]),
                                      "text": words[parts[0]]})
    for k in out:
        out[k].sort(key=lambda s: s["start"])
    return out


_whisper = None


def whisper_transcribe(video):
    """Whisper large-v3 through transformers (no extra CUDA libraries needed)."""
    global _whisper
    if args.mock:
        side = Path(str(video) + ".transcript.json")
        return jload(side, [])
    import wave
    import numpy as np
    wav = Path(str(video)).with_suffix(".16k.wav")
    if not wav.exists():
        subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                        "-ac", "1", "-ar", "16000", "-vn", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if _whisper is None:
        import torch
        from transformers import pipeline
        log("Loading openai/whisper-large-v3")
        _whisper = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",
                            dtype=torch.float16, device="cuda:0")
    out = _whisper({"raw": audio, "sampling_rate": 16000}, chunk_length_s=30, batch_size=8,
                   return_timestamps=True, generate_kwargs={"language": "en", "task": "transcribe"})
    segs = []
    for c in out.get("chunks", []):
        t0, t1 = c["timestamp"]
        t0 = float(t0 or 0.0)
        t1 = float(t1) if t1 is not None else t0 + 5.0
        if c["text"].strip():
            segs.append({"start": round(t0, 2), "end": round(t1, 2), "text": c["text"].strip()})
    return segs


def get_transcript(video, vid, wdir, kaldi):
    cache = wdir / "transcript.json"
    if cache.exists():
        return jload(cache)
    segs, source = None, None
    if vid in kaldi:
        segs, source = kaldi[vid], "kaldi"
    else:
        cands = [k for k in kaldi if vid in k or k in vid]
        if len(cands) == 1:
            segs, source = kaldi[cands[0]], "kaldi"
    if segs is None:
        segs, source = whisper_transcribe(video), "whisper"
    jsave(cache, segs)
    log(f"  transcript for {vid}: {len(segs)} segments ({source})")
    return segs


# ----------------------------------------------------------------------------- model
OCR_PROMPT = ("Transcribe ALL text visible on this lecture slide exactly as written: titles, bullets, "
              "numbers, table cells, chart labels, axis labels, legends and code. Write formulas in LaTeX. "
              "One text element per line. Output only the text. If there is no slide text, output NONE.")


class VLM:
    def __init__(self, name):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        log(f"Loading {name}")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(name, dtype="auto", device_map="auto")
        self.model.eval()
        self.proc = AutoProcessor.from_pretrained(name)

    def ask(self, text, image=None, max_new_tokens=256):
        content = ([{"type": "image", "image": str(image)}] if image else []) + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def ocr(self, slide, video):
        return self.ask(OCR_PROMPT, slide["frame"], max_new_tokens=600)


class MockVLM:
    """Deterministic fake model so the whole pipeline can be tested without a GPU."""

    def __init__(self):
        self.answers = {}

    def ocr(self, slide, video):
        spec = jload(Path(str(video) + ".mock_ocr.json"), [])
        mid = (slide["start"] + slide["end"]) / 2
        for s in spec:
            if s["start"] <= mid < s["end"]:
                return s["text"]
        return "NONE"

    def ask(self, text, image=None, max_new_tokens=256):
        if text.startswith("You are building a test set"):
            lines = re.findall(r"^- (.+)$", text, flags=re.M)
            qs = []
            for ln in lines:
                nums = NUM_RE.findall(ln)
                label = re.sub(NUM_RE, "", ln).strip(" :=-") or "this item"
                if nums:
                    q = f"What value is shown for {label} on the slide?"
                    qs.append({"question": q, "answer": nums[0], "type": "number"})
                    self.answers[q] = nums[0]
            return json.dumps(qs[:3])
        if text.startswith("Write ONE question"):
            return json.dumps({"question": "What p-value is reported for this result on the slide?"})
        if text.startswith("Turn these questions"):
            qs = re.findall(r"^Q\d: (.+?) \|\| A: (.+)$", text, flags=re.M)
            turns = [{"question": qs[0][0], "standalone_question": qs[0][0], "answer": qs[0][1]}]
            for q, a in qs[1:]:
                turns.append({"question": "And on that same slide, " + q[0].lower() + q[1:],
                              "standalone_question": q, "answer": a})
            last = qs[-1]
            turns.append({"question": "Is that the largest value there?", "standalone_question": last[0], "answer": last[1]})
            return json.dumps(turns)
        if "ONLY the transcript" in text:
            return "NOT IN TRANSCRIPT"
        if "using only this slide" in text:
            q = text.split("Question:", 1)[1].strip()
            return self.answers.get(q, "NOT ON SLIDE")
        return "NONE"


# ----------------------------------------------------------------------------- prompts
def gen_prompt(unspoken_lines, k):
    bullet = "\n".join(f"- {l}" for l in unspoken_lines[:25])
    return f"""You are building a test set for a video question-answering system. The system can see the lecture video and its spoken transcript.
The following text appears on this slide but is NEVER spoken aloud in the lecture:
{bullet}

Write {k} questions about this slide such that:
- the answer is short (a number, a word, a short phrase, or a formula) and clearly readable on the slide;
- the answer comes from the never-spoken text above;
- the question identifies the slide by its content (for example "In the table comparing ...", "In the bar chart of ..."), NOT by a timestamp, and does not contain the answer;
- anyone looking at the slide would give exactly this answer.
Use different question types where possible: number, label, table cell, chart reading, formula, code.
Return ONLY JSON: [{{"question": "...", "answer": "...", "type": "number|label|table|chart|formula|code|other"}}]"""


TRICK_PROMPT = """Write ONE question that a student could plausibly ask about this lecture slide. It must ask for a specific detail (a number, name, value or label) that is NOT shown anywhere on the slide, so the slide cannot answer it. It should sound natural and related to the slide's topic.
Return ONLY JSON: {"question": "..."}"""


def transcript_prompt(transcript_text, q):
    return f"""Here is the full transcript of a lecture:
<transcript>
{transcript_text}
</transcript>
Answer the question using ONLY the transcript. If the transcript does not contain the answer, reply exactly: NOT IN TRANSCRIPT
Reply with the short answer only.
Question: {q}"""


def image_prompt(q):
    return f"""Answer the question using only this slide. Reply with the short answer only. If the slide does not show the answer, reply exactly: NOT ON SLIDE
Question: {q}"""


def conv_prompt(qa_pairs):
    lines = "\n".join(f"Q{i + 1}: {q} || A: {a}" for i, (q, a) in enumerate(qa_pairs))
    return f"""Turn these questions about one lecture slide into a natural {len(qa_pairs) + 1}-turn conversation.
{lines}
Rules:
- Turn 1 is Q1, unchanged.
- Later turns must refer back to earlier turns instead of repeating details, e.g. "that slide", "the same table", "that number", "the row below it".
- Add one final turn with a NEW question answerable from the slide that also uses such a reference.
- For every turn give the question as asked in the conversation, a standalone version that makes sense on its own, and the short answer.
Return ONLY JSON: [{{"question": "...", "standalone_question": "...", "answer": "..."}}]"""


# ----------------------------------------------------------------------------- run: frames, slides, transcripts
kaldi = load_kaldi(args.related_dir)
log(f"Kaldi transcripts found for {len(kaldi)} recordings")

meta = {}
for v in videos:
    vid = vid_id(v)
    wdir = WORK / vid
    wdir.mkdir(parents=True, exist_ok=True)
    slides = extract_slides(v, wdir)
    segs = get_transcript(v, vid, wdir, kaldi)
    meta[vid] = {"path": v, "wdir": wdir, "slides": slides, "segs": segs}
    log(f"{vid}: {len(slides)} slides, {len(segs)} transcript segments")

if _whisper is not None:
    del _whisper
    _whisper = None
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

vlm = MockVLM() if args.mock else VLM(args.model)

# ----------------------------------------------------------------------------- 4+5 OCR and unspoken text
for vid, m in meta.items():
    cache = m["wdir"] / "ocr.json"
    ocr = jload(cache, {})
    todo = [s for s in m["slides"] if s["slide_id"] not in ocr]
    for s in todo:
        ocr[s["slide_id"]] = vlm.ocr(s, m["path"])
        jsave(cache, ocr)
    if todo:
        log(f"OCR {vid}: {len(todo)} slides")
    full = " ".join(s["text"] for s in m["segs"])
    m["transcript_text"] = full
    spoken = set(tokens(full))
    m["spoken"] = spoken
    for s in m["slides"]:
        text = ocr.get(s["slide_id"], "")
        s["ocr"] = "" if text.strip().upper() == "NONE" else text
        lines, n_tok, n_num = [], 0, 0
        for ln in s["ocr"].splitlines():
            unspoken = [t for t in tokens(ln) if t not in STOP and (len(t) >= 3 or NUM_RE.fullmatch(t))
                        and not is_spoken(t, spoken)]
            if unspoken:
                lines.append(ln.strip())
                n_tok += len(unspoken)
                n_num += sum(1 for t in unspoken if NUM_RE.fullmatch(t))
        s["unspoken_lines"] = lines
        s["score"] = n_tok + 2 * n_num

# ----------------------------------------------------------------------------- 6 rank videos
def video_score(m):
    top = sorted((s["score"] for s in m["slides"]), reverse=True)[: args.slides_per_video]
    return sum(top)


ranked = sorted(meta, key=lambda v: video_score(meta[v]), reverse=True)
chosen = [v for v in ranked if video_score(meta[v]) > 0][: args.keep_videos]
log("Chosen videos: " + ", ".join(f"{v}({video_score(meta[v])})" for v in chosen))

# ----------------------------------------------------------------------------- 7+8+9 generate, gate, trick
def gate_question(m, s, q, a):
    g = {"lexical_in_transcript": answer_spoken(a, m["spoken"])}
    if g["lexical_in_transcript"]:
        g["auto_pass"] = False
        return g
    t_ans = vlm.ask(transcript_prompt(m["transcript_text"][:40000], q), max_new_tokens=48)
    g["transcript_only_answer"] = t_ans
    g["transcript_only_correct"] = same_answer(t_ans, a)
    if g["transcript_only_correct"]:
        g["auto_pass"] = False
        return g
    i_ans = vlm.ask(image_prompt(q), s["frame"], max_new_tokens=48)
    g["image_answer"] = i_ans
    g["image_consistent"] = same_answer(i_ans, a)
    g["auto_pass"] = g["image_consistent"]
    return g


def save_frame(vid, s):
    dst = FRAMES_OUT / f"{vid}_{s['slide_id']}.jpg"
    if not dst.exists():
        shutil.copy(s["frame"], dst)
    return f"frames/{dst.name}"


for vid in chosen:
    m = meta[vid]
    cache = m["wdir"] / "candidates.json"
    if cache.exists():
        continue
    cands = []
    slides = sorted([s for s in m["slides"] if s["score"] >= 4], key=lambda s: -s["score"])[: args.slides_per_video]
    trick_slides = set(s["slide_id"] for s in random.sample(slides, int(round(len(slides) * args.trick_frac))))
    for s in slides:
        base = {"video": vid, "video_file": m["path"].name, "slide_id": s["slide_id"], "start": s["start"],
                "end": s["end"], "time": f"{mmss(s['start'])}-{mmss(s['end'])}", "frame": save_frame(vid, s)}
        raw = vlm.ask(gen_prompt(s["unspoken_lines"], args.q_per_slide), s["frame"], max_new_tokens=400)
        qs = parse_json(raw, "list") or []
        for item in qs[: args.q_per_slide + 1]:
            if not isinstance(item, dict) or not item.get("question") or not str(item.get("answer", "")).strip():
                continue
            q, a = item["question"].strip(), str(item["answer"]).strip()
            if norm_ans(a) and norm_ans(a) in norm_ans(q):
                continue                                         # answer leaked into question
            g = gate_question(m, s, q, a)
            cands.append({**base, "kind": "answerable", "question": q, "answer": a,
                          "type": item.get("type", "other"), "gates": g, "auto_pass": g["auto_pass"]})
        if s["slide_id"] in trick_slides:
            t = parse_json(vlm.ask(TRICK_PROMPT, s["frame"], max_new_tokens=120), "dict") or {}
            q = (t.get("question") or "").strip()
            if q:
                i_ans = vlm.ask(image_prompt(q), s["frame"], max_new_tokens=48)
                t_ans = vlm.ask(transcript_prompt(m["transcript_text"][:40000], q), max_new_tokens=48)
                ok = is_refusal(i_ans) and is_refusal(t_ans)
                cands.append({**base, "kind": "unanswerable", "question": q, "answer": "UNANSWERABLE",
                              "type": "unanswerable",
                              "gates": {"image_answer": i_ans, "transcript_only_answer": t_ans, "auto_pass": ok},
                              "auto_pass": ok})
    jsave(cache, cands)
    n_ok = sum(c["auto_pass"] for c in cands)
    log(f"Generated {vid}: {len(cands)} candidates, {n_ok} passed automatic gates")

all_cands = []
for vid in chosen:
    all_cands += jload(meta[vid]["wdir"] / "candidates.json", [])
for i, c in enumerate(all_cands):
    c["id"] = f"q{i + 1:04d}"

# ----------------------------------------------------------------------------- 10 conversations
conv_cache = OUT / "work" / "conversations.json"
convs = jload(conv_cache)
if convs is None:
    convs = []
    by_slide = defaultdict(list)
    for c in all_cands:
        if c["kind"] == "answerable" and c["auto_pass"]:
            by_slide[(c["video"], c["slide_id"])].append(c)
    groups = [g for g in by_slide.values() if len(g) >= 2]
    random.shuffle(groups)
    for g in groups[: args.n_conversations]:
        m = meta[g[0]["video"]]
        s = next(x for x in m["slides"] if x["slide_id"] == g[0]["slide_id"])
        pairs = [(c["question"], c["answer"]) for c in g[:2]]
        turns = parse_json(vlm.ask(conv_prompt(pairs), s["frame"], max_new_tokens=500), "list") or []
        turns = [t for t in turns if isinstance(t, dict) and t.get("question") and t.get("answer")]
        if len(turns) < 3:
            continue
        ok = True
        for t in turns[len(pairs):]:                     # new turn(s) need the same checks
            gq = t.get("standalone_question") or t["question"]
            gg = gate_question(m, s, gq, str(t["answer"]))
            t["gates"] = gg
            ok = ok and gg["auto_pass"]
        convs.append({"conv_id": f"c{len(convs) + 1:03d}", "video": g[0]["video"], "video_file": g[0]["video_file"],
                      "slide_id": s["slide_id"], "time": g[0]["time"], "start": g[0]["start"], "end": g[0]["end"],
                      "frame": g[0]["frame"], "seed_ids": [c["id"] for c in g[:2]],
                      "turns": [{"turn": i + 1, "question": t["question"],
                                 "standalone_question": t.get("standalone_question", t["question"]),
                                 "answer": str(t["answer"]), "gates": t.get("gates")} for i, t in enumerate(turns)],
                      "auto_pass": ok})
    jsave(conv_cache, convs)

# ----------------------------------------------------------------------------- write outputs
with open(OUT / "candidates.jsonl", "w") as f:
    for c in all_cands:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(OUT / "conversations.jsonl", "w") as f:
    for c in convs:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
for vid in chosen:                                       # transcripts travel with the dataset
    jsave(OUT / "frames" / f"{vid}_transcript.json", meta[vid]["segs"])

summary = {
    "videos_scanned": len(videos), "videos_chosen": len(chosen),
    "answerable_generated": sum(c["kind"] == "answerable" for c in all_cands),
    "answerable_passed": sum(c["kind"] == "answerable" and c["auto_pass"] for c in all_cands),
    "unanswerable_generated": sum(c["kind"] == "unanswerable" for c in all_cands),
    "unanswerable_passed": sum(c["kind"] == "unanswerable" and c["auto_pass"] for c in all_cands),
    "dropped_lexical": sum(bool(c["gates"].get("lexical_in_transcript")) for c in all_cands),
    "dropped_transcript_only": sum(bool(c["gates"].get("transcript_only_correct")) for c in all_cands),
    "dropped_image_mismatch": sum(c["kind"] == "answerable" and c["gates"].get("image_consistent") is False
                                  for c in all_cands),
    "conversations_generated": len(convs),
    "conversations_passed": sum(c["auto_pass"] for c in convs),
    "model": "mock" if args.mock else args.model,
}
jsave(OUT / "summary.json", summary)
log("DONE " + json.dumps(summary))
