"""Download the VisRAG SlideVQA subset (556 questions, 1,284 slides): corpus.csv, questions.csv, images/."""
import io, os
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

OUT = os.environ.get("SLIDEVQA_DIR", "data/slidevqa")
os.makedirs(OUT + "/images", exist_ok=True)
R = "openbmb/VisRAG-Ret-Test-SlideVQA"
q = pd.read_parquet(hf_hub_download(R, "queries/train-00000-of-00001.parquet", repo_type="dataset"))
c = pd.read_parquet(hf_hub_download(R, "corpus/train-00000-of-00001.parquet", repo_type="dataset"))
qr = pd.read_csv(hf_hub_download(R, "qrels/slidevqa-eval-qrels.tsv", repo_type="dataset"), sep="\t")
paths = {}
for n, (cid, im) in enumerate(zip(c["corpus-id"], c["image"])):
    fn = f"{OUT}/images/{n:05d}.jpg"
    Image.open(io.BytesIO(im["bytes"] if isinstance(im, dict) else im)).convert("RGB").save(fn)
    paths[cid] = fn
c["path"] = c["corpus-id"].map(paths)
c[["corpus-id", "path"]].to_csv(OUT + "/corpus.csv", index=False)
q["gold"] = q["query-id"].map(qr.groupby("query-id")["corpus-id"].apply(list).to_dict())
q.to_csv(OUT + "/questions.csv", index=False)
print(len(c), "slides,", len(q), "questions ->", OUT)
