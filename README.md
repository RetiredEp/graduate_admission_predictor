# Graduate admission predictor

A Flask app that turns seven applicant inputs into a regression score. The repository includes a training CSV, a Theil–Sen training script, fitted model and scaler artifacts, and a browser form. It is an educational demonstration. The percentage currently shown in the browser is unreliable because training and serving use different transformations.

## Run the web app

With Python 3 installed, create and activate a virtual environment. From the repository root:

```sh
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`. Set `PORT` to change the listener. Start from the root so joblib can find `model.pkl`. Load only trusted model files. The requirements do not pin scikit-learn, so model-loading compatibility depends on the version used to serialize the model.

## Inputs and result

The form posts to `/predict` with GRE, TOEFL, university rating (1–5), statement-of-purpose rating, recommendation rating, CGPA and research experience (1 or 0), in that order. Flask renders an HTML result and a link to try another profile.

## Training and reproducibility

[The training script](predict.py) reads `Admission_Predict_Ver1.1.csv`, drops the serial number, scales the inputs and fits a `TheilSenRegressor` on an 80/20 split. It reports mean absolute error and R² and saves `model.pkl` and `scaler.pkl`. To retrain, replace the machine-specific CSV path in `predict.py` with the local CSV path, then run `python predict.py`. This overwrites both fitted files.

[The web handler](app.py) passes raw values to a model trained on standardized values and multiplies its output by 10. The CSV target is expressed as a fraction. To make the display meaningful, split the data before fitting the scaler, persist preprocessing and regression together in a scikit-learn pipeline, and convert the resulting fraction to a percentage with a factor of 100. Re-evaluate on held-out data before reporting accuracy or using the score to guide decisions.
