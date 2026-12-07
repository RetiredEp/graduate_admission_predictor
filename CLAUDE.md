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
- `app.py` (serving): `/` renders `templates/index.html`; `/predict` (POST form) builds a feature array in the fixed order GRE, TOEFL, University Rating, SOP, LOR, CGPA, Research, calls `model.predict`, and renders `templates/results.html` with `prediction * 10`.
- Form field `name` attributes in `index.html` (`GRE`, `TOEFL`, `University Rating`, `SOP`, `LOR`, `CGPA`, `Research`) must match the keys `app.py` reads; feature order must match the CSV column order used in training.

## Known training/serving mismatch

The displayed percentage is currently wrong, as documented in the README:
- `app.py` never loads `scaler.pkl`, so the model (trained on standardized inputs) receives raw values.
- The output is multiplied by 10, but the target is a fraction, so a percentage needs ×100.

The README's recommended fix: split before fitting the scaler, persist scaler + regressor together as a single scikit-learn `Pipeline`, load that in `app.py`, and scale by 100. If you retrain, keep the scikit-learn version consistent between training and serving since pickles are version-sensitive, and re-evaluate on held-out data.

Note: two CSV headers have trailing spaces (`LOR `, `Chance of Admit `), which matters if selecting columns by name.
