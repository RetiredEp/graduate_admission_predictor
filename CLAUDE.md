# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Educational Flask app that predicts graduate admission chance from seven applicant inputs using a scikit-learn `TheilSenRegressor`. No tests, linter, or build step exist.

## Commands

```sh
python -m pip install -r requirements.txt   # flask, pandas, scikit-learn (unpinned)
python app.py                               # serves on http://localhost:5000; set PORT to change
python predict.py                           # retrain; overwrites model.pkl and scaler.pkl
```

Run from the repository root: `app.py` loads `model.pkl` via a relative path at import time. `predict.py` reads the CSV from a hard-coded machine-specific Windows path (`D:\Desktop\CAPSTONE\...`); change it to `Admission_Predict_Ver1.1.csv` before retraining.

## Architecture

- `predict.py` (offline training): loads `Admission_Predict_Ver1.1.csv`, drops `Serial No.`, uses all remaining columns except the last as features and the last (`Chance of Admit`, a 0–1 fraction) as target. It fits `StandardScaler` on the **full** dataset before the 80/20 split (data leakage), trains, prints MAE/R², and pickles `model.pkl` and `scaler.pkl` separately.
- `app.py` (serving): loads both `model.pkl` and `scaler.pkl`. `/` renders `templates/index.html`; `/predict` (POST form) builds a one-row DataFrame in the fixed order GRE, TOEFL, University Rating, SOP, LOR, CGPA, Research, using `scaler.feature_names_in_` as column names (the scaler was fitted on a DataFrame), standardizes it with the scaler, calls `model.predict`, and renders `templates/results.html` with `prediction * 100` (the target is a 0–1 fraction).
- Form field `name` attributes in `index.html` (`GRE`, `TOEFL`, `University Rating`, `SOP`, `LOR`, `CGPA`, `Research`) must match the keys `app.py` reads; feature order must match the CSV column order used in training.
- `model.pkl` and `scaler.pkl` are a matched pair: retraining overwrites both, and they must be deployed together.

## Remaining modeling caveats

- `predict.py` fits the scaler before the train/test split, so its reported metrics are slightly optimistic. The README recommends splitting first and persisting scaler + regressor as one scikit-learn `Pipeline`.
- The pickles were saved with scikit-learn 1.5.2 and `requirements.txt` is unpinned; newer versions load them with an `InconsistentVersionWarning`. Keep training and serving versions consistent if you retrain.

Note: two CSV headers have trailing spaces (`LOR `, `Chance of Admit `), which matters if selecting columns by name.
