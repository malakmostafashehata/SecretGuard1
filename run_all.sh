#!/usr/bin/env bash
# Runs the whole pipeline in the correct order (from the repository root).
set -e
export MPLBACKEND=Agg
python src/build_dataset.py        # 1. download CredDetX + extract candidates + features (needs internet)
python src/check_leakage.py        # 2. remove duplicates and dev/test overlap -> dev_clean.csv
python src/analyze_dataset.py      # 3. dataset overview + summary statistics (development data)
python src/eda.py                  # 4. EDA plots (development data)
python src/outlier_analysis.py     # 5. outlier analysis (IQR)
python src/preprocess.py           # 6. test-set preprocessing (log_length)
python src/train_test_split.py     # 7. 80/20 stratified train/validation split
python src/train_models.py         # 8. baseline models on validation
python src/tune_models.py          # 9. CV tuning of ALL models (training set only)
python src/final_evaluation.py     # 10. final comparison on the same test set
python src/extra_analysis.py       # 11. dummy baseline, de-duplicated test, confidence intervals, RF vs DT test
