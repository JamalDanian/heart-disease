# Heart Disease Label Demo

Educational demonstration of a logistic-regression model trained on a synthetic hospital workbook. The model estimates the workbook's recorded `heart_disease` label; it does not forecast future disease, diagnose, or assess a person's clinical risk.

## GitHub Pages

This public repository is configured to deploy the static interface with GitHub Actions. In **Settings → Pages → Build and deployment**, choose **GitHub Actions**. After the deployment workflow completes, open:

https://jamaldanian.github.io/heart-disease/

The site loads `heart_disease_model.json` in the browser. No Python server is needed for the hosted interface.

## Run locally

Python 3.9 or later; the model script uses only the standard library.

Train/evaluate with the supplied workbook:

```powershell
py heart_disease_model.py train --data "C:\path\to\hospital_synthetic_dataset.xlsx"
```

Run the local browser interface:

```powershell
py web_app.py --port 8765
```

Then open `http://127.0.0.1:8765/`. Predict a record from the command line with `py heart_disease_model.py predict --help` for the required fields.

The dataset used here is synthetic and is not included in this repository. Do not upload real patient records.

## Validation and limitations

On the held-out 100-row synthetic sample: accuracy 54%, ROC AUC 0.484. This indicates chance-level discrimination. The app is for educational demonstration only and must not be used for medical decisions.
