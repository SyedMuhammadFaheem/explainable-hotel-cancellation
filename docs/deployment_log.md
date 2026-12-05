# Engineering and deployment log

Problems met while building and deploying the app, and how each was resolved.

| # | Stage | Problem | Resolution |
|---|---|---|---|
| 1 | Hosting choice | Hugging Face Spaces no longer offers free Docker or Gradio Spaces for new accounts, and the Streamlit SDK there is deprecated. | Chose Streamlit Community Cloud (free, deploys from GitHub). Render's free tier is the fallback. |
| 2 | Local setup (macOS) | `import lightgbm` failed with `Library not loaded: @rpath/libomp.dylib`. | Installed the OpenMP runtime (`brew install libomp`). On Linux the equivalent is `libgomp1`, listed in `packages.txt`. |
| 3 | Versions | shap 0.54 requires Python ≥ 3.12; the system Python was 3.11. | Created a Python 3.12 virtual environment with `uv`. Pinned 3.12 in `.python-version` and on Streamlit Cloud. |
| 4 | Training | Passing `categorical_feature` to the `LGBMClassifier` constructor is silently ignored: it only emits a warning and no categorical splits are made. | Passed it as a fit parameter (`model__categorical_feature`) through the pipeline and `cross_validate(params=...)`. Verified that categorical splits appear in the booster dump. |
| 5 | Explanations | SHAP's probability output (interventional) gives wrong values for LightGBM categorical splits (shap issue #5363) and fails for XGBoost categoricals. | SHAP and LIME both explain the model's log-odds: exact TreeSHAP, plus LIME in regression mode with a log-odds prediction function. The app converts values to probabilities for display. |
| 6 | Tuning | The tuning process stopped when the working session ended, partway through the LightGBM study. | Optuna studies are stored in SQLite (`experiments/optuna.db`). The interrupted trial was marked as failed and tuning resumed from the stored trials. The run was detached and the machine kept awake (`caffeinate`). |
| 7 | Dependencies | XGBoost's Linux wheel is large and is not needed to serve a LightGBM model. | Split dependencies: `requirements.txt` (app runtime, installed by Streamlit Cloud) and `requirements-dev.txt` (training, tests, notebooks). |
