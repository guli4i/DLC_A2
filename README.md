# Operation Night Shift: Phishing URL and HDFS Log Anomaly Detection

Deep Learning in Cybersecurity, Assignment 2. Team **DeadStars**: Madina Abylkalykova and Gulnara Mukhametkarimova (CS-2428).

## Files

| File | Content |
| :--- | :--- |
| `part1_phishing.ipynb` | Part 1, executed: URL data, domain split, TF-IDF baseline, CNN, red team |
| `part2_logs.ipynb` | Part 2, executed: HDFS data, count baseline, GRU, order tests, explained blocks |
| `part3_handover.ipynb` | Part 3, executed: `predict.py` checks and forecast |
| `predict.py` | Scores a CSV that has a `url` or an `events` column |
| `cnn_checkpoint.pt`, `tfidf_baseline.joblib` | Part 1 models |
| `results/hdfs_gru.pt`, `results/hdfs_baseline.joblib` | Part 2 models |
| `thresholds.json` | The four validation thresholds (also stored inside each model file) |
| `redteam_urls.csv`, `redteam_scored.csv`, `redteam_predict_output.csv` | Red-team list, notebook scores, `predict.py` output |
| `results/hdfs_test_20_input.csv`, `hdfs_predict_output.csv` | 20 random test blocks and `predict.py` output |
| `url_split_manifest.csv` | URL split manifest: CSV row number (from 0), label (1 = phishing) and split |
| `results/split_manifest.csv`, `results/test_seen.csv` | HDFS split manifest and seen/unseen flags |
| `results/` (other files) | Part 2 metrics, predictions, history, order tests, explained blocks, run information |

## Datasets (not included)

Place these files in `MyDrive/DLC_Assignment_2/` on Google Drive:

* [PhiUSIIL Phishing URL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset): `phiusiil+phishing+url+dataset.zip`
* [Loghub HDFS_v1](https://github.com/logpai/loghub/tree/master/HDFS), folder `preprocessed`: `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv`

## Run order

Use Google Colab, or install the packages with `pip install -r requirements.txt`. The seed is 42 everywhere.

1. `part1_phishing.ipynb` writes its models and red-team files to `MyDrive/DLC_Assignment_2/part1/`.
2. `part2_logs.ipynb` writes a new folder `MyDrive/DLC_Assignment_2/HDFS_results_<time>/`.
3. Copy `predict.py` to `MyDrive/DLC_Assignment_2/`. Download the Part 2 results folder as a ZIP, put the ZIP in the same place and set its name in `part3_handover.ipynb`.
4. `part3_handover.ipynb`.

To use only the saved models:

```bash
python predict.py --input redteam_urls.csv --model cnn_checkpoint.pt --output urls_scored.csv
python predict.py --input results/hdfs_test_20_input.csv --model results/hdfs_gru.pt --output logs_scored.csv
```

The output keeps the input rows and adds `score` (0 to 1) and `alert` (0 or 1). URLs are treated as text and are never opened.

Part 3 reads the archive of an earlier Part 2 run (`HDFS_results_20261223_144907_805628`). Its models, metrics and predictions are identical to those of the submitted run (`HDFS_results_20261223_171701_548529`); only the recorded training time differs.

## Results on the test splits

| Task | Model | Subset | AP (PR-AUC) | F1 | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: |
| URLs | TF-IDF | all 34,963 | 0.9995 | 0.9978 | 0.0007 |
| URLs | CNN | all 34,963 | 0.9994 | 0.9985 | 0.0002 |
| HDFS | Count baseline | all 22,500 | 0.9554 | 0.9770 | 0.0014 |
| HDFS | GRU | all 22,500 | 0.9875 | 0.9786 | 0.0004 |
| HDFS | Count baseline | unseen 850 | 0.8608 | 0.9417 | 0.0366 |
| HDFS | GRU | unseen 850 | 0.9670 | 0.9344 | 0.0137 |

* **Format check:** removing the scheme, `www.` and the trailing slash lowers the TF-IDF validation AP from 0.9991 to 0.9483.
* **Red team:** 5 of 5 phishing-intent URLs got alert 0 and 5 of 5 legitimate-intent URLs got alert 1. The list was designed to fool this model and is not an error-rate estimate.
* **Order test:** GRU test AP falls from 0.9875 to 0.0486 when all events are shuffled and to 0.0438 when only the first 28 are shuffled.

## Contributions and AI disclosure

* **Madina Abylkalykova:** Part 1 and contribution to Part 3 and the report.
* **Gulnara Mukhametkarimova:** Part 2 and contribution to Part 3 and the report.
* **AI use:** ChatGPT helped to generate and revise notebook code, support the order test, and draft and edit report text. Claude proposed the five phishing-intent URLs in the final red-team list, compared the report and repository with the executed notebooks, and drafted edits to the report, README, requirements and submission files. See Appendix B of the report for details and commit hashes.
