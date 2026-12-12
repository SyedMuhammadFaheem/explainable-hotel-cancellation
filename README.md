# Explainable hotel booking cancellation prediction with SHAP and LIME

[![tests](https://github.com/SyedMuhammadFaheem/explainable-hotel-cancellation/actions/workflows/tests.yml/badge.svg)](https://github.com/SyedMuhammadFaheem/explainable-hotel-cancellation/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://explainable-hotel-cancellation.streamlit.app)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM-brightgreen)
![Explainable AI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-orange)

An explainable AI (XAI) web app that predicts whether a hotel booking will be cancelled and
explains each prediction with **SHAP** and **LIME**. It shows diagnostics for both methods
and how far they agree. The model is a tuned **LightGBM** classifier trained on the Hotel
Booking Demand dataset, and the app runs on **Streamlit**.

**Live app:** https://explainable-hotel-cancellation.streamlit.app  
**Repository:** https://github.com/SyedMuhammadFaheem/explainable-hotel-cancellation  
**Team:** Syed Muhammad Faheem (36381), Ishaqullah Siddiqui (36382)

![SHAP waterfall and LIME explanation side by side for one hotel booking in the Streamlit app](docs/app_live_explanations.png)

## Features

* Predicts the probability that a hotel booking is cancelled, using LightGBM (test ROC-AUC 0.885).
* Explains each prediction locally with SHAP (exact TreeExplainer) and LIME, both on the log-odds scale.
* Shows explanation diagnostics: LIME local fidelity, SHAP reconstruction error, and top-k
  agreement between SHAP and LIME.
* Gives a plain-language summary of the main risk factors for non-technical users.
* Controls leakage: post-arrival fields are removed and splits are group-aware.
* Reproducible: Optuna tuning, grouped cross-validation, fixed seeds, pinned dependencies and CI tests.

## Results at a glance

[Hotel Booking Demand data](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019): 118,559 bookings and 21 input
features after cleaning. Models were tuned with Optuna using grouped 5-fold CV on the
training split. The held-out test split (23,711 bookings) was evaluated once.

| Model | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.809 ± 0.009 | 0.840 | 0.820 | 0.713 | 0.143 |
| **LightGBM (deployed)** | **0.857 ± 0.003** | **0.885** | **0.861** | **0.757** | **0.124** |
| XGBoost | 0.853 ± 0.004 | 0.882 | 0.857 | 0.754 | 0.126 |
| Random forest | 0.852 ± 0.004 | 0.881 | 0.856 | 0.746 | 0.126 |

Explanation evaluation on 30 random test bookings (`experiments/explanation_summary.csv`,
which also has a 50-booking robustness check):

| Metric | Mean | Median |
|---|---|---|
| LIME local fidelity (weighted R²) | 0.795 | 0.797 |
| SHAP absolute reconstruction error (log-odds) | 1.5e-14 | 1.3e-14 |
| Top-3 feature agreement (LIME vs SHAP) | 0.356 | 0.333 |
| Directional agreement on shared top-3 features | 1.000 | 1.000 |

## How it works

* **Leakage control.**
  * Removed fields that are only known after check-in or cancellation:
    `reservation_status`, `assigned_room_type`, `booking_changes`, `country` and
    `required_car_parking_spaces`. No booking with a parking space was ever cancelled, which
    shows that field is filled in at arrival.
  * Identical bookings share a group ID, so they never fall on both sides of a train/test
    split or a CV fold.
  * All preprocessing runs inside the scikit-learn pipeline that is cross-validated.
  * See `notebooks/01_eda.ipynb`.
* **Same output for both explainers.**
  * SHAP (`TreeExplainer`, exact) and LIME (regression mode) both explain the model's
    **log-odds** of cancellation.
  * The pipeline encodes each original field as exactly one column, so every attribution
    maps back to an input field.
  * The app also shows the matching probabilities.
* **No training at request time.** The app loads the saved artifacts:
  * `models/pipeline.joblib`: encoder and LightGBM model.
  * `models/lime_explainer.pkl`: the fitted LIME explainer, including its learned quartile
    bins (saved with cloudpickle).
  * `models/lime_background.parquet`: background sample, used only by the evaluation script.
  * `models/metadata.json`: schema, bounds, threshold, metrics and versions.

  The SHAP TreeExplainer has no fitted state beyond the model, so it is rebuilt from the saved
  model in milliseconds. That is exact, and it avoids a 41 MB pickle. A test checks that `fit`
  is never called while the app runs and that LIME comes from the saved artifact.

## Repository layout

```
app.py                         Streamlit app (inference + explanations only)
src/data.py                    download (hash-checked), cleaning, group-aware split
src/train.py                   Optuna tuning (tune) and final fit / test evaluation (finalize)
src/explain.py                 SHAP + LIME on the same output, diagnostics, agreement
src/evaluate_explanations.py   30-row evaluation (+50-row check), cases, seed stability, figures
notebooks/01_eda.ipynb         EDA and leakage audit
experiments/                   Optuna study (optuna.db), trials_*.csv, cv_summary.csv,
                               test_metrics.csv, runs.jsonl, explanation results
models/                        deployed artifacts and metadata (versions, data hash, metrics)
tests/test_app.py              explanation, validation and app tests
docs/deployment_log.md         engineering and deployment problems and their fixes
report/                        project report (LaTeX) and figures
```

## Reproduce

Requires Python 3.12. On macOS, LightGBM also needs OpenMP: `brew install libomp`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.data                      # download + verify data, print split summary
python -m src.train tune                # Optuna + grouped 5-fold CV (resumes from experiments/optuna.db)
python -m src.train finalize --model lgbm
python -m src.evaluate_explanations     # 30-row evaluation (+50-row check), cases, seed stability, figures
pytest -q
streamlit run app.py
```

* **Seeds.** Every random step uses seed 42.
* **Saved tuning runs.** The committed `experiments/optuna.db` already holds all trials, so
  `tune` will skip straight to the summary. Delete the file to tune from scratch (about 2
  hours on an M2 laptop).
* **Dependencies.**
  * `requirements.txt` pins the app runtime; Streamlit Community Cloud installs it.
  * `requirements-dev.txt` adds the training, test and notebook tools.

## Deployment

The app is deployed on Streamlit Community Cloud from this repository:
* main file: `app.py`
* Python 3.12
* `packages.txt` installs `libgomp1` for LightGBM

Free apps sleep after 12 hours without visitors. If you see a sleep page, click
**"Yes, get this app back up!"** and wait about a minute.

## Citation

If you use this project, cite it with the "Cite this repository" button on GitHub (from
`CITATION.cff`) and cite the dataset: N. Antonio, A. de Almeida, L. Nunes. Hotel booking
demand datasets. *Data in Brief*, 22:41–49, 2019.
[doi:10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126)
