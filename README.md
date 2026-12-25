# Operation Night Shift: Phishing URL and HDFS Log Anomaly Detection

Deep Learning in Cybersecurity — Assignment 2 (`DLC_A2`)  
Team: **DeadStars**
Students: **Gulnara Mukhametkarimova** & **Madina Abylkalykova**

## Overview

This repository contains two security detection pipelines and a shared prediction handover script:

1. **Part 1 — Phishing URL Detection** (character n-gram TF-IDF baseline & character-level CNN).
2. **Part 2 — HDFS Log Anomaly Detection** (event-count Logistic Regression baseline & packed-sequence GRU).
3. **Part 3 — Prediction Handover** (`predict.py` for scoring CSV inputs using saved checkpoints and validation thresholds).

## Repository Structure

```text
DLC_A2-main/
├── DLC_A2_Part2_HDFS_EN.ipynb       # Executed Part 2 notebook (HDFS)
├── part3_handover.ipynb             # Part 3 handover notebook
├── predict.py                       # Unified CLI/script for URL & HDFS inference
├── cnn_checkpoint.pt                # Saved Part 1 CNN model checkpoint
├── tfidf_baseline.joblib            # Saved Part 1 TF-IDF + Logistic Regression baseline
├── redteam_urls.csv                 # Authored robustness-test URLs
├── redteam_scored.csv               # Scored robustness-test URLs
├── redteam_predict_output.csv       # predict.py output for URLs
├── hdfs_predict_output.csv          # predict.py output for HDFS blocks
├── results/
│   ├── hdfs_gru.pt                  # Saved Part 2 GRU checkpoint & threshold
│   ├── hdfs_baseline.joblib         # Saved Part 2 event-count baseline
│   ├── gru_history.csv              # GRU training/validation history
│   ├── gru_learning_curves.png      # Loss & validation AP plots
│   ├── test_metrics.csv             # All & unseen test metrics
│   ├── test_predictions.csv         # Per-block test scores and alerts
│   ├── order_test.csv               # Full-sequence order shuffle test
│   ├── order_test_prefix_control.csv# Controlled prefix-shuffle (first 28 events) test
│   ├── explained_blocks.csv         # 2 detected + 1 missed anomaly explanations
│   ├── hdfs_test_20_input.csv       # 20 sampled test blocks for predict.py
│   ├── hdfs_test_20_scored.csv      # Reference scores for the 20 test blocks
│   ├── split_manifest.csv           # Train/validation/test block split manifest
│   ├── test_seen.csv                # Seen vs. unseen sequence flags
│   └── run_info.json                # Seed, versions, thresholds & run metadata
├── README.md
└── requirements.txt
```

## Datasets

* **Part 1 (URLs):** PhiUSIIL Phishing URL (Website) dataset — [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
* **Part 2 (HDFS):** Loghub `HDFS_v1` (`Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv`) — [LogPAI Loghub](https://github.com/logpai/loghub/tree/master/HDFS)

## Key Results (Part 2 — HDFS Log Anomaly Detection)

* **Sample:** 150,000 stratified blocks (145,608 normal, 4,392 anomalous; seed `42`).
* **Split:** 105,000 train / 22,500 validation / 22,500 test (`21,650` seen, `850` unseen sequences).
* **GRU setup:** `Embedding(28, 16)` + `GRU(16, 64)` with `pack_padded_sequence` + `Linear(64, 1)`; `16,257` trainable parameters; max sequence length `L = 28`; best epoch `4`.
* **Validation threshold:** `0.937945` (GRU) / `0.834656` (Count baseline).

| Model | Test Subset | N | AP (PR-AUC) | F1 | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Count baseline | All | 22,500 | 0.9554 | 0.9770 | 0.0014 |
| GRU | All | 22,500 | 0.9875 | 0.9786 | 0.0004 |
| Count baseline | Unseen | 850 | 0.8608 | 0.9417 | 0.0366 |
| GRU | Unseen | 850 | 0.9670 | 0.9344 | 0.0137 |

**Event-order sensitivity (GRU):**
* Original test AP: `0.987519`
* Full-sequence shuffle AP: `0.048635` (change: `-0.938884`)
* Controlled prefix-shuffle AP (first 28 events only, same visible counts): `0.043751` (change: `-0.943768`)

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing & Running

1. **Part 2 Notebook:** Open `DLC_A2_Part2_HDFS_EN.ipynb` in Google Colab or Jupyter. Mount Google Drive / place the HDFS CSV files in the working directory to re-run from scratch, or inspect saved outputs directly in `results/`.
2. **Part 3 Prediction Tool:** Use `part3_handover.ipynb` or run `predict.py` against the provided test CSVs (`redteam_urls.csv` and `results/hdfs_test_20_input.csv`). Output examples are saved in `redteam_predict_output.csv` and `hdfs_predict_output.csv`.

## Contributors & Disclosure

* **Gulnara Mukhametkarimova** — Part 2 (HDFS data preparation, count baseline, GRU model, evaluation, order tests, block explanations).
* **Madina Abylkalykova** — Part 1 (Phishing URL detection) & Part 3 integration.
* **AI-use disclosure:** AI assistance (ChatGPT) was used for initial Part 2 scaffolding, order-test revisions, and report drafting. All code, metrics, and explanations were verified against executed notebook outputs.
