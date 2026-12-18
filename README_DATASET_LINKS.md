# Dataset files included in this project

The project ZIP already contains the two source CSV files in `dataset/`:

- `train.csv` — 10,003 rows
- `test.csv` — 3,080 rows

Source columns: `text`, `label`, and `label_text`. The processing script maps `label_text` to the modeling target `category`.

The user also supplied `dev.csv`, but it is an exact copy of `test.csv` (3,080 identical rows), so it was intentionally excluded to avoid duplicating the official test set.

Source: PolyAI BANKING77 — https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data
Dataset card: https://huggingface.co/datasets/PolyAI/banking77
License: CC BY 4.0. Keep source attribution and the original paper citation.
