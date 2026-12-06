
import sys, json, re, time, string, collections, os, ast
import numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

D = os.environ.get("SLIDEVQA_DIR", "data/slidevqa")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 0
def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)

c = pd.read_csv(D + "/corpus.csv"); q = pd.read_csv(D + "/questions.csv")
q["gold"] = q["gold"].apply(ast.literal_eval)
if N: q = q.iloc[:N]
ids, paths = c["corpus-id"].tolist(), c["path"].tolist()
idx = {k: i for i, k in enumerate(ids)}

def img(p):
    im = Image.open(p).convert("RGB"); im.thumbnail((896, 896)); return im

def load(name):
    m = AutoModelForImageTextToText.from_pretrained(name, dtype="auto", device_map="auto").eval()
    p = AutoProcessor.from_pretrained(name); p.tokenizer.padding_side = "left"
    return m, p

def gen(m, p, msgs, n):
    inp = p.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                return_tensors="pt", padding=True).to(m.device)
    with torch.inference_mode():
        out = m.generate(**inp, max_new_tokens=n, do_sample=False)
    return [t.strip() for t in p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)]

# ---------- stage 1: OCR every slide (cached) ----------
OCRP = D + "/ocr.json"
ocr = json.load(open(OCRP)) if os.path.exists(OCRP) else {}
todo = [i for i in range(len(ids)) if ids[i] not in ocr]
if todo:
    log(f"OCR: {len(todo)} slides to read")
    m, p = load("Qwen/Qwen3-VL-8B-Instruct")
    ask = "Transcribe all the text visible on this slide, including numbers in charts and tables, as plain text. Add nothing else."
    B, t0 = 8, time.time()
    for s in range(0, len(todo), B):
        part = todo[s:s + B]
        msgs = [[{"role": "user", "content": [{"type": "image", "image": img(paths[i])}, {"type": "text", "text": ask}]}] for i in part]
        try:
            outs = gen(m, p, msgs, 350)
        except Exception as e:
            log(f"batch failed ({str(e)[:80]}), going one by one")
            outs = [gen(m, p, [mm], 350)[0] for mm in msgs]
        for i, o in zip(part, outs): ocr[ids[i]] = o
        if (s // B) % 5 == 0:
            json.dump(ocr, open(OCRP, "w")); log(f"OCR {s + len(part)}/{len(todo)}  {(time.time() - t0) / 60:.1f} min")
    json.dump(ocr, open(OCRP, "w"))
    del m; torch.cuda.empty_cache()
texts = [ocr[k] for k in ids]

# ---------- stage 2: index ----------
t_idx = time.time()
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
dev = "cuda"
st = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev); st.max_seq_length = 1024
QP = "Instruct: Given a question about a presentation, retrieve the slide text that answers it\nQuery: "
dE = np.asarray(st.encode([t or " " for t in texts], batch_size=16, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
def clip_imgs(ps):
    out = []
    for i in range(0, len(ps), 16):
        x = cp(images=[Image.open(f).convert("RGB") for f in ps[i:i + 16]], return_tensors="pt").to(dev)
        with torch.no_grad():
            e = clip.visual_projection(clip.vision_model(pixel_values=x["pixel_values"]).pooler_output)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out)
def clip_txt(t):
    x = cp(text=t, return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
    with torch.no_grad():
        e = clip.text_projection(clip.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).pooler_output)
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
cE = clip_imgs(paths)
tok = lambda s: re.findall(r"[a-z0-9.]+", s.lower())
docs = [tok(t) for t in texts]
df = collections.Counter(w for d in docs for w in set(d)); avg = np.mean([len(d) for d in docs]) + 1e-9
tfs = [collections.Counter(d) for d in docs]
def bm25(qs, k1=1.5, b=0.75):
    sc = np.zeros(len(docs))
    for w in set(tok(qs)):
        if w not in df: continue
        idf = np.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5))
        for i, tf in enumerate(tfs):
            f = tf.get(w, 0)
            if f: sc[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(docs[i]) / avg))
    return sc
log(f"index built in {(time.time() - t_idx):.0f}s for {len(ids)} slides")
def rank(sc): return list(np.argsort(-sc))
def rrf(rs, w, k=60):
    s = collections.defaultdict(float)
    for r, ww in zip(rs, w):
        for pos, i in enumerate(r): s[i] += ww / (k + pos + 1)
    return sorted(s, key=lambda i: -s[i])

# ---------- reranker ----------
from transformers import AutoModelForCausalLM, AutoTokenizer
RR_PREFIX = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
RR_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RR_INSTR = "Given a question about a presentation, judge whether this slide (its text) contains the answer"
rt = AutoTokenizer.from_pretrained("Qwen/Qwen3-Reranker-0.6B", padding_side="left")
rm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B", dtype=torch.bfloat16).to(dev).eval()
YES, NO = rt.convert_tokens_to_ids("yes"), rt.convert_tokens_to_ids("no")
def rerank(query, dt, bs=10):
    out = []
    for i in range(0, len(dt), bs):
        tx = [RR_PREFIX + f"<Instruct>: {RR_INSTR}\n<Query>: {query}\n<Document>: {d}" + RR_SUFFIX for d in dt[i:i + bs]]
        x = rt(tx, padding=True, truncation=True, max_length=2048, add_special_tokens=False, return_tensors="pt").to(dev)
        with torch.inference_mode(): lg = rm(**x).logits[:, -1, :]
        out += torch.stack([lg[:, NO], lg[:, YES]], 1).float().log_softmax(1)[:, 1].exp().cpu().tolist()
    return out
K, POOL, HI, RATIO = 5, 20, 0.8, 0.5
def dyn_k(s):
    if not s or s[0] < HI: return K
    return max(1, min(K, sum(1 for x in s[:K] if x >= RATIO * s[0])))

# ---------- stage 3: retrieve for every question ----------
ret = []
for n, (qq, gold) in enumerate(zip(q["query"], q["gold"])):
    t0 = time.time()
    qe = st.encode([QP + qq], normalize_embeddings=True, show_progress_bar=False)[0]
    rs = [rank(bm25(qq)), rank(dE @ qe), rank(cE @ clip_txt([qq])[0])]
    fused = rrf(rs, [1, 1, 0.3])[:POOL]
    sc = rerank(qq, [f"Slide text: {texts[i][:1200] or '(none)'}" for i in fused])
    order = sorted(range(len(fused)), key=lambda j: -sc[j])
    top = [fused[j] for j in order]; srt = [sc[j] for j in order]
    ret.append({"top": [int(i) for i in top], "k": dyn_k(srt), "secs": time.time() - t0, "pool20": [int(i) for i in fused]})
    if n % 50 == 0: log(f"retrieved {n}/{len(q)}")
del rm, st, clip; torch.cuda.empty_cache()

# ---------- stage 4: answer ----------
RULES = ("Give a short answer only: a number, a word, a short phrase or a formula. "
         "If the information needed is not available, the answer must be exactly NOT FOUND.")
m, p = load("Qwen/Qwen2.5-VL-7B-Instruct")
def answer(question, shown):
    content = []
    for j, i in enumerate(shown):
        content += [{"type": "text", "text": f"Slide S{j + 1}:"}, {"type": "image", "image": img(paths[i])},
                    {"type": "text", "text": f"Text read from this slide: {texts[i][:1500] or '(none)'}"}]
    content.append({"type": "text", "text": "These are the slides most relevant to the question.\nQuestion: " + question + "\n" + RULES +
                    '\nReturn ONLY JSON: {"answer": "..."}'})
    raw = gen(m, p, [[{"role": "user", "content": content}]], 96)[0]
    mm = re.search(r"\{.*\}", raw, re.S)
    try: return str(json.loads(mm.group(0)).get("answer", "")).strip()
    except Exception: return raw.strip()

def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation) - {"."})
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split()).strip(".")
def f1(a, b):
    a, b = norm(a).split(), norm(b).split()
    c = collections.Counter(a) & collections.Counter(b); ns = sum(c.values())
    if not a or not b: return float(a == b)
    if ns == 0: return 0.0
    pr, rc = ns / len(a), ns / len(b); return 2 * pr * rc / (pr + rc)

rows = []
for n, (qq, ans, gold, r) in enumerate(zip(q["query"], q["answer"], q["gold"], ret)):
    gi = [idx[g] for g in gold if g in idx]
    shown = r["top"][:r["k"]]
    t0 = time.time(); pred = answer(qq, shown); sec = time.time() - t0
    pred_o = answer(qq, gi[:3]) if gi else "NOT FOUND"
    ans = str(ans)
    rows.append({"q": qq, "gold_answer": ans, "pred": pred, "pred_oracle": pred_o, "k": r["k"],
                 "gold_shown": any(g in shown for g in gi), "gold_in_pool20": any(g in r["pool20"] for g in gi),
                 "all_gold_shown": all(g in shown for g in gi),
                 "em": float(norm(pred) == norm(ans)), "f1": f1(pred, ans),
                 "em_o": float(norm(pred_o) == norm(ans)), "f1_o": f1(pred_o, ans),
                 "retr_secs": r["secs"], "ans_secs": sec})
    if n % 25 == 0:
        log(f"answered {n}/{len(q)}  EM so far {np.mean([x['em'] for x in rows]):.3f}")
        pd.DataFrame(rows).to_csv(D + "/results.csv", index=False)
df_ = pd.DataFrame(rows); df_.to_csv(D + "/results.csv", index=False)
M = {"n": len(df_), "EM": df_.em.mean(), "F1": df_.f1.mean(), "oracle_EM": df_.em_o.mean(), "oracle_F1": df_.f1_o.mean(),
     "gold_shown": df_.gold_shown.mean(), "gold_in_pool20": df_.gold_in_pool20.mean(), "avg_k": df_.k.mean(),
     "retr_secs_per_q": df_.retr_secs.mean(), "ans_secs_per_q": df_.ans_secs.mean()}
json.dump(M, open(D + "/metrics.json", "w"), indent=1); log("DONE " + json.dumps(M))
