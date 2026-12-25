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
├── DLC_A2_Part2_HDFS_EN (3).ipynb   # Executed Part 2 notebook (HDFS)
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
│   ├── run_info.json                # Seed, versions, thresholds & run metadata
│   └── part2_results.ipynb          # Placeholder file (1 byte)
├── README.md
└── requirements.txt
