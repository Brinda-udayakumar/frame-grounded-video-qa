| System | Acc 414 | Acc big set | Halluc big | Over-abst big | sec/question | images/q |
|---|---|---|---|---|---|---|
| Transcript RAG (B1) | 0.6 | 1.2 | 4.8 | 77.8 | 0.68 | 0.0 |
| OCR text dump (B3) | 59.7 | 55.9 | 20.4 | 21.6 | 1.45 | 0.0 |
| Video VLM, uniform frames | 52.6 | 47.0 | 60.4 | 11.4 | 5.21 | 48.0 |
| Ours v0 (RRF, k=5) | 66.2 | - | - | - | - | - |
| Ours v2 (re-rank, k=5) | 70.1 | - | - | - | 1.38 | 5.0 |
| Ours v2 (re-rank, dynamic k) | 75.0 | 72.9 | 33.7 | 2.5 | 3.73 | 4.04 |
| Oracle (gold screen) | 88.6 | 86.2 | 19.0 | 2.2 | 0.91 | 1.0 |