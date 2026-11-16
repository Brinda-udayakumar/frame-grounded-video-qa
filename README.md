# Frame-Grounded Question Answering over On-Screen Content in Lecture Videos

CSE 576 (Topics in NLP, Fall 2026, Arizona State University), Project 8.
Team: Brinda Udayakumar, Dhriti Girish, Ke Chen, Xiaolin Zhou. Mentor: Manan Roy Choudhury.

Video assistants answer from the transcript, so they fail when the answer is only **shown** on screen
(a number in a table, a label in a diagram, a line of code). This repository contains a training-free
pipeline that

1. builds a benchmark of **transcript-blind** questions from lecture videos, and
2. answers them by retrieving the right screens and reading them with a vision-language model that
   cites the screen it used.

## Results at the intermediate checkpoint

414 questions (308 answerable, 106 unanswerable) from 14 videos.

| System | Accuracy | 95% CI | Grounded acc. | Over-abstention | Hallucination |
|---|---|---|---|---|---|
| B1 transcript RAG | 0.6 | 0.0–1.6 | – | 81.5 | 4.7 |
| B3 OCR text of all screens | 59.7 | 54.2–65.6 | 18.8 | 18.5 | 37.7 |
| **Ours v0** (BM25 + BGE-M3 + CLIP, RRF, top-5) | **66.2** | 61.0–71.8 | 24.7 | 5.5 | 40.6 |
| Oracle (gold screen only) | 88.6 | 84.7–91.9 | 83.8 | 1.0 | 34.0 |

Screen retrieval (Recall@5): BM25 51.6, BGE-M3 61.7, CLIP 44.5, RRF fusion 56.8.
All numbers come from `results/metrics.json`; every prediction is in `results/predictions.jsonl`.

## Repository layout

```
code/
  build_dataset.py   videos -> screens, Whisper transcripts, screen text, questions, 3 automatic gates
  run_eval.py        screen index, retrieval, systems (ours, ours_dense, b1, b3, oracle), metrics, LaTeX tables
  make_review.py     Excel sheet for human review of the questions (one tab per reviewer, 10% overlap)
  finalize.py        reads the reviewed sheet, writes the final release and Cohen's kappa
scripts/
  videos.txt         YouTube IDs of the 25 videos (the 14 used for questions are marked *)
  download_videos.py downloads them at 480p and keeps the first 20 minutes
data/
  candidates.jsonl   all 627 generated questions with gate outcomes; auto_pass=true are the 414 used
  conversations.jsonl  three-turn follow-up conversations
  frames/            the screen images the questions refer to
  summary.json       dataset statistics
results/
  metrics.json, predictions.jsonl, results_table.tex, retrieval_table.tex, examples.md, eval.log
report/
  interim_report.pdf   intermediate project report (ACL format)
  interim_report.tex   LaTeX source (with m2refs.bib, acl.sty, figures, tables)
```

We do not redistribute the videos; `scripts/videos.txt` lists their IDs.

## Setup

Tested on one NVIDIA A100 80GB (ASU Sol), Python 3.10, PyTorch 2.11, Transformers 5.

```bash
pip install -r requirements.txt
export HF_HOME=/path/to/hf_cache          # about 45 GB of model weights
export HF_HUB_DISABLE_XET=1               # the xet backend stalled on our cluster
```

Models (all open weights, downloaded automatically from Hugging Face):
`openai/whisper-large-v3`, `Qwen/Qwen3-VL-8B-Instruct` (screen text, question generation, gates),
`Qwen/Qwen2.5-VL-7B-Instruct` (answering), `BAAI/bge-m3`, `openai/clip-vit-large-patch14`.

## How to run

```bash
# 1. videos (about 3.5 GB for all 25)
python scripts/download_videos.py --out data/videos

# 2. dataset: screens, transcripts, screen text, questions, gates (about 2 h on an A100)
python code/build_dataset.py --video_dirs data/videos --out dataset \
    --max_videos 25 --keep_videos 14 --slides_per_video 20 --q_per_slide 2 --n_conversations 20

# 3. evaluation of all systems (about 1.2 s per question and system)
python code/run_eval.py --data dataset --results results \
    --systems ours ours_dense b1 b3 oracle

# optional: human review
python code/make_review.py --help
python code/finalize.py --help
```

Every stage caches its output per video (`dataset/work/<video>/`, `results/index/`,
`results/predictions.jsonl`), so an interrupted run resumes where it stopped.
`--mock` on either script runs the whole pipeline with a fake model and no GPU, for testing.

## How the questions are made

1. Frames every 2 s; a run of near-identical frames (perceptual hash) becomes one screen, keeping the
   last frame because build-up slides are complete at the end.
2. Whisper transcribes the audio; Qwen3-VL transcribes all text on each screen.
3. For each screen we keep the lines whose words and numbers never occur in the transcript (numbers are
   also checked in spoken form, e.g. "twenty seven point four").
4. Qwen3-VL writes short-answer questions from those lines, plus "trick" questions about details not on
   the screen.
5. Gates: (a) the answer is not in the transcript, (b) a model given only the transcript cannot answer,
   (c) a model given only the screen gives the same answer. Trick questions must be refused by (b) and (c).

## Known limitations (intermediate checkpoint)

- Questions are verified automatically; human review is the next step.
- Adjacent build-up screens produce near-duplicate questions, and the grounding metric counts a correct
  answer from the adjacent screen as ungrounded.
- Some automatically labelled "unanswerable" questions can be derived from the screen.
- Chunked Whisper decoding gives coarse timestamps.

## Acknowledgements

Parts of this code were written with the help of an AI assistant (Claude). All experiments were run
by the team.
