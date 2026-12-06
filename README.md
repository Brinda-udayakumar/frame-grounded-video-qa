# Frame-Grounded Question Answering over On-Screen Content in Lecture Videos

CSE 576 (Topics in NLP, Fall 2026, Arizona State University), Project 8.
Team: Brinda Udayakumar, Dhriti Girish, Ke Chen, Xiaolin Zhou. Mentor: Manan Roy Choudhury.

Video assistants answer from the transcript, so they fail when the answer is only **shown** on screen: a number
in a table, a label in a diagram, a line of code. This repository contains a training-free pipeline that
(1) builds a benchmark of **transcript-blind** questions from lecture videos and (2) answers them by retrieving
the right screens (BM25 + dense text + CLIP, weighted fusion, an LLM reranker, a dynamic number of screens) and
reading them with a vision-language model.

**`RUNS.md` maps every reported number to its exact command, log and results file.**

## Final results

Benchmark: 98 videos, 2,790 questions (2,348 answerable, 442 unanswerable).

| System | Accuracy (%) | Results |
|---|---|---|
| NotebookLM (transcript only; 40-question sample) | about 3 | `evals/notebooklm/` |
| Transcript RAG | 1.2 | `results_final/results_x10_B` |
| Video, light (uniform frames; 500-question sample) | 47.0 | `results_final/results_x10_B` |
| OCR text of all screens, no retrieval | 55.9 | `results_final/results_x10_B` |
| Video, strong (96 frames, 672 px; same 500 questions) | 58.4 | `results_final/results_x10_B2` |
| **Ours** (0.6B reranker, dynamic k) | **72.9** (95% CI 71.0 to 74.7) | `results_final/results_x10_A` |
| Oracle (gold screen given) | 86.2 | `results_final/results_x10_A` |

- Reranker comparison, 414-question dev set: none 66.2, Qwen3-Reranker 0.6B 71.4, 4B 75.0, 8B 74.0.
- OCR quality, 15 hand-transcribed screens: word recall 90.3%, precision 88.1%.
- Public benchmark SlideVQA (VisRAG 556-question subset, 1,284-slide pool): EM 64.4, F1 72.7
  (oracle EM 67.8, F1 77.1); gold slide shown for 98.2% of questions; about 1 s per question.

## Repository layout

- `code_v2/` final pipeline: `build_dataset.py` (video to screens, Whisper transcript, Qwen3-VL screen text,
  questions, 3 gates), `merge_shards.py` (merge shards, remove duplicates), `run_eval_v2.py` (index, retrieval,
  reranker, dynamic k, all systems, metrics), `qa_match.py`, `manual_eval.py`, `download_videos.py`,
  `fetch_video_ids.py`, `jobs.py` (background jobs on the cluster)
- `code/` intermediate checkpoint (system v0)
- `benchmark/` SlideVQA: `prepare_slidevqa.py`, `slidevqa_eval.py`
- `notebooks/` the notebooks every run was launched from, with outputs
- `data_final/` question sets: `ds_x10` (final) and the shards it was merged from
- `results_final/` metrics, predictions (large ones gzipped), examples and evaluation log of every run
- `evals/` NotebookLM, OCR and SlideVQA evaluations
- `logs/` log of every background job
- `scripts/` video ID lists and download script
- `report/` intermediate report

Videos, frames and model weights are not included; the video ID lists are in `scripts/` and the pipeline
rebuilds the screens.

## Setup

Tested on one NVIDIA A100 80GB (ASU Sol), Python 3.10, PyTorch 2.11, Transformers 5.

    pip install -r requirements.txt
    export HF_HOME=/path/to/hf_cache      # about 70 GB of model weights
    export HF_HUB_DISABLE_XET=1

Models (open weights from Hugging Face): `openai/whisper-large-v3`, `Qwen/Qwen3-VL-8B-Instruct`,
`Qwen/Qwen2.5-VL-7B-Instruct`, `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Reranker-0.6B` / `-4B` / `-8B`,
`openai/clip-vit-large-patch14`.

## Quick start

    # SlideVQA end to end (about 50 min on an A100)
    python benchmark/prepare_slidevqa.py
    python benchmark/slidevqa_eval.py 0

The full pipeline is in `RUNS.md`. `--mock` on `run_eval_v2.py` runs the evaluation with a fake model and no GPU.
Every stage caches its output, so an interrupted run resumes.

## License

Our code is released under the MIT License (`LICENSE`); it covers the code in this repository only.
Third-party models (Qwen, Whisper, CLIP), the SlideVQA data and the YouTube lectures keep their own licenses and
terms. We do not redistribute videos or model weights.

© 2026 Brinda Udayakumar, Dhriti Girish, Ke Chen, Xiaolin Zhou
Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.
Course instructor: Dr. Vivek Gupta.

## Acknowledgements

Parts of this code were written with the help of an AI assistant (Claude). All experiments were run by the team.
