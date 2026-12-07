# Graduate admission predictor

A Flask app that turns seven applicant inputs into a regression score. The repository includes a training CSV, a Theil–Sen training script, fitted model and scaler artifacts, and a browser form. It is an educational demonstration.

## Run the web app

With Python 3 installed, create and activate a virtual environment. From the repository root:

```sh
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`. Set `PORT` to change the listener. Start from the root so joblib can find `model.pkl`. Load only trusted model files. The requirements pin scikit-learn to 1.9.1, the version used to save the fitted files; keep the pin in step with the files if you retrain with another version.

## Inputs and result

The form posts to `/predict` with GRE, TOEFL, university rating (1–5), statement-of-purpose rating, recommendation rating, CGPA and research experience (1 or 0), in that order. Flask renders an HTML result and a link to try another profile.

## Training and reproducibility

[The training script](predict.py) reads `Admission_Predict_Ver1.1.csv`, drops the serial number, scales the inputs and fits a `TheilSenRegressor` on an 80/20 split. It reports mean absolute error and R² and saves `model.pkl` and `scaler.pkl`. To retrain, run `python predict.py` from the repository root. This overwrites both fitted files.

[The web handler](app.py) loads both fitted files, standardizes the form inputs with the saved scaler, and converts the predicted fraction to a percentage. `model.pkl` and `scaler.pkl` are a matched pair: retrain and deploy them together.

The training script fits the scaler before splitting the data, so its reported metrics are slightly optimistic. A sounder approach is to split first and persist preprocessing and regression together in a scikit-learn pipeline. Re-evaluate on held-out data before reporting accuracy or using the score to guide decisions.
