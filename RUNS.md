# How every reported number was produced

All runs used one NVIDIA A100 80GB on ASU Sol. Jobs were launched in the background from
`notebooks/project8_v2_24h.ipynb` and `notebooks/status.ipynb` through `code_v2/jobs.py`
(`launch(name, args)` runs `python <args>` from `code_v2/` and writes `logs/<name>.log`).
Below, those launches are written as shell commands. `VIDEOS` is the folder with the downloaded videos.

## 1. Videos

- First 25: `python code_v2/download_videos.py --list scripts/videos.txt --out data/videos`
- 75 more: `python code_v2/fetch_video_ids.py --out scripts/videos_new.txt --existing scripts/videos.txt --per_query 6`
  then `python code_v2/download_videos.py --list scripts/videos_new.txt --out data/videos_new` (log: `logs/download_new.log`)

## 2. Dataset (98 videos, 2,790 questions)

- Shard 1 (25 videos): `python code_v2/build_dataset.py --video_dirs data/videos --out ds_old --max_videos 100 --keep_videos 100 --slides_per_video 30 --q_per_slide 3 --trick_frac 0.4 --n_conversations 40` (log: `logs/shard_old.log`)
- Shards 2 and 3 (new videos): `python code_v2/build_dataset.py --video_dirs data/shard1 --out ds_new1 --max_videos 200 --keep_videos 200 --slides_per_video 25 --q_per_slide 3 --trick_frac 0.4 --n_conversations 30`, and the same with `shard2` / `ds_new2` (logs: `logs/shard_new1.log`, `logs/shard_new2.log`)
- Merge and remove exact duplicates (1,128 removed): `python code_v2/merge_shards.py` (see `--help`) -> `data_final/ds_x10/`

`data_final/ds_x10/summary.json` has the statistics; `candidates.jsonl` has every question with its gate outcomes.

## 3. Results (answer model for every system: Qwen2.5-VL-7B-Instruct)

| Number | Command | Results / log |
|---|---|---|
| Ours 72.9% (0.6B reranker, dynamic k), Oracle 86.2% | `python code_v2/run_eval_v2.py --data ds_x10 --results results_x10_A --video_dir VIDEOS --systems v2 oracle` | `results_final/results_x10_A/`, `logs/eval_x10_A.log` |
| Transcript RAG 1.2%, OCR dump 55.9%, light video 47.0% (500 q) | `python code_v2/run_eval_v2.py --data ds_x10 --results results_x10_B --video_dir VIDEOS --systems b1 b3 video --video_sample 500` | `results_final/results_x10_B/`, `logs/eval_x10_B.log` |
| Strong video 58.4% (96 frames, 672 px, same 500 q) | `python code_v2/run_eval_v2.py --data ds_x10 --results results_x10_B2 --video_dir data/videos_new --systems video --video_sample 500 --video_frames 96 --video_side 672` | `results_final/results_x10_B2/`, `logs/eval_video_strong.log` |
| Dev set (414 q), 0.6B reranker 71.4% and other systems | `python code_v2/run_eval_v2.py --data dataset --results results_v2_414 --video_dir data/videos --systems v2 v2_k5 video ours b1 b3 oracle` | `results_final/results_v2_414/`, `logs/eval414.log` |
| Dev set, 4B reranker 75.0% | same with `--results results_v2_414_rr4b --systems v2 --reranker Qwen/Qwen3-Reranker-4B` | `results_final/results_v2_414_rr4b/`, `logs/eval414_rr4b.log` |
| Dev set, 8B reranker 74.0% | same with `--results results_v2_414_rr8b --systems v2 --reranker Qwen/Qwen3-Reranker-8B` | `results_final/results_v2_414_rr8b/`, `logs/eval414_rr8b.log` |
| Intermediate system v0 66.2% | `python code/run_eval.py --data dataset --results results --systems ours ours_dense b1 b3 oracle` | `results_final/results/` |

Indexing time per video is under `_timing` in each `metrics.json`; seconds per question are in `avg_secs_per_question`.

## 4. Other evaluations

- NotebookLM (about 3%, 40 questions, 14 videos): run by hand in the NotebookLM web interface, one notebook per video. `evals/notebooklm/nlm_eval.csv`
- OCR quality (word recall 90.3%, precision 88.1%): 15 screens transcribed by hand and compared with the Qwen3-VL screen text (scoring cell in `notebooks/status.ipynb`). `evals/ocr/`
- SlideVQA (EM 64.4, F1 72.7; oracle EM 67.8, F1 77.1): `python benchmark/prepare_slidevqa.py && python benchmark/slidevqa_eval.py 0`. `evals/slidevqa/`, `logs/slidevqa.log`

## 5. Demo shown in the video

`python code_v2/run_eval_v2.py --data ds_x10 --questions demo/demo_questions.jsonl --results demo/results --video_dir VIDEOS --systems v2 b1 b3 oracle`. Outputs and log: `demo/results/`.
