"""Tune, compare and finalise models.

    python -m src.train tune                 # Optuna + grouped 5-fold CV for every model
    python -m src.train finalize --model lgbm
"""
import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import CAT, FEATURES, NUM, ROOT, SEED, SHA256, TARGET, load_clean, split
from src.explain import save_lime

EXP, MODELS = ROOT / "experiments", ROOT / "models"
TRIALS = {"lr": 25, "lgbm": 50, "xgb": 50, "rf": 20}
CAT_IDX = list(range(len(CAT)))  # categorical columns come first in the encoded matrix
PACKAGES = ["scikit-learn", "lightgbm", "xgboost", "shap", "lime", "optuna", "numpy",
            "pandas", "streamlit"]


def tree_prep():
    """One column per original feature: ordinal codes for categoricals, raw numerics."""
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([("cat", enc, CAT), ("num", "passthrough", NUM)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def make_pipeline(name, params):
    if name == "lr":
        prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                                  ("num", StandardScaler(), NUM)])
        return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000, **params))])
    model = {
        "lgbm": lambda: LGBMClassifier(random_state=SEED, verbose=-1, subsample_freq=1, **params),
        "xgb": lambda: XGBClassifier(random_state=SEED, tree_method="hist", n_jobs=-1, **params),
        "rf": lambda: RandomForestClassifier(random_state=SEED, n_jobs=-1, **params),
    }[name]()
    return Pipeline([("prep", tree_prep()), ("model", model)])


def fit_params(name):
    return {"model__categorical_feature": CAT_IDX} if name == "lgbm" else {}


def suggest(name, t):
    if name == "lr":
        return {"C": t.suggest_float("C", 1e-3, 100, log=True)}
    if name == "lgbm":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "xgb":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": t.suggest_int("max_depth", 3, 12),
                "min_child_weight": t.suggest_float("min_child_weight", 1, 20, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    return {"n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": t.suggest_int("max_depth", 8, 40),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": t.suggest_float("max_features", 0.2, 0.8)}


def cv():
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def git_sha():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.strip() or "uncommitted"


def tune(train):
    EXP.mkdir(exist_ok=True)
    X, y, g = train[FEATURES], train[TARGET], train["group"]
    rows = []
    for name, n in TRIALS.items():
        study = optuna.create_study(
            study_name=name, direction="maximize", load_if_exists=True,
            storage=f"sqlite:///{EXP / 'optuna.db'}",
            sampler=optuna.samplers.TPESampler(seed=SEED))
        done = len([t for t in study.trials if t.state.is_finished()])

        def objective(t):
            start = time.time()
            r = cross_validate(make_pipeline(name, suggest(name, t)), X, y, groups=g, cv=cv(),
                               scoring=["average_precision", "roc_auc"], params=fit_params(name))
            t.set_user_attr("cv_roc_auc", r["test_roc_auc"].mean())
            t.set_user_attr("cv_roc_auc_std", r["test_roc_auc"].std())
            t.set_user_attr("cv_pr_auc_std", r["test_average_precision"].std())
            t.set_user_attr("seconds", round(time.time() - start, 1))
            return r["test_average_precision"].mean()

        if done < n:
            study.optimize(objective, n_trials=n - done)
        study.trials_dataframe().to_csv(EXP / f"trials_{name}.csv", index=False)
        b = study.best_trial
        rows.append({"model": name, "trials": len(study.trials), "cv_pr_auc": b.value,
                     "cv_pr_auc_std": b.user_attrs["cv_pr_auc_std"],
                     "cv_roc_auc": b.user_attrs["cv_roc_auc"],
                     "cv_roc_auc_std": b.user_attrs["cv_roc_auc_std"],
                     "params": json.dumps(b.params)})
        print(rows[-1])
    summary = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False)
    summary.to_csv(EXP / "cv_summary.csv", index=False)
    run = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": "tune",
           "git": git_sha(), "seed": SEED, "data_sha256": SHA256,
           "versions": {p: version(p) for p in PACKAGES}, "results": rows}
    with open(EXP / "runs.jsonl", "a") as f:
        f.write(json.dumps(run) + "\n")
    print(summary.drop(columns="params").to_string(index=False))


def best_params(name):
    study = optuna.load_study(study_name=name, storage=f"sqlite:///{EXP / 'optuna.db'}")
    return study.best_params


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "threshold": thr,
            "f1": f1_score(y, yhat), "precision": precision_score(y, yhat),
            "recall": recall_score(y, yhat), "accuracy": accuracy_score(y, yhat)}


def f1_threshold(y, p):
    """Threshold maximising F1 on out-of-fold training predictions (never on test)."""
    grid = np.linspace(0.05, 0.95, 181)
    return float(grid[np.argmax([f1_score(y, p >= t) for t in grid])])


def finalize(train, test, final):
    X, y, g = train[FEATURES], train[TARGET], train["group"]
    results, fitted = [], {}
    for name in TRIALS:
        pipe = make_pipeline(name, best_params(name))
        oof = cross_val_predict(pipe, X, y, groups=g, cv=cv(), method="predict_proba",
                                params=fit_params(name))[:, 1]
        thr = f1_threshold(y, oof)
        pipe.fit(X, y, **fit_params(name))
        p = pipe.predict_proba(test[FEATURES])[:, 1]
        results.append({"model": name, **metrics(test[TARGET], p, thr)})
        fitted[name] = (pipe, p, thr)
        print(results[-1])
    pd.DataFrame(results).to_csv(EXP / "test_metrics.csv", index=False)

    pipe, p, thr = fitted[final]
    cm = confusion_matrix(test[TARGET], (p >= thr).astype(int)).tolist()

    # Robustness: same tuned model, trained on 2015-2016 arrivals, tested on 2017 arrivals.
    df = load_clean()
    old, new = df[df.arrival_date_year < 2017], df[df.arrival_date_year == 2017]
    tpipe = make_pipeline(final, best_params(final)).fit(old[FEATURES], old[TARGET],
                                                         **fit_params(final))
    tp = tpipe.predict_proba(new[FEATURES])[:, 1]
    temporal = {"train_rows": len(old), "test_rows": len(new),
                **metrics(new[TARGET], tp, thr)}

    MODELS.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS / "pipeline.joblib", compress=3)
    enc = pipe["prep"].transform(X)
    enc.sample(5000, random_state=SEED).to_parquet(MODELS / "lime_background.parquet")
    cats = dict(zip(CAT, [list(c) for c in pipe["prep"].named_transformers_["cat"].categories_]))
    bounds = {c: {"min": float(X[c].min()), "max": round(float(X[c].quantile(0.999)), 2)
                  if c == "adr" else float(X[c].max()), "median": float(X[c].median())}
              for c in NUM}
    cvs = pd.read_csv(EXP / "cv_summary.csv").set_index("model").loc[final]
    meta = {"model": final, "params": best_params(final), "threshold": thr,
            "output_scale": "log-odds" if final in ("lgbm", "xgb") else "probability",
            "features": FEATURES, "categorical": cats, "numeric_bounds": bounds,
            "cv": {k: float(cvs[k]) for k in ["cv_pr_auc", "cv_pr_auc_std", "cv_roc_auc",
                                              "cv_roc_auc_std"]},
            "test": {k: float(v) for k, v in results[list(TRIALS).index(final)].items()
                     if k != "model"},
            "test_confusion_matrix": cm, "temporal_holdout": temporal,
            "train_rows": len(train), "test_rows": len(test), "seed": SEED,
            "data_sha256": SHA256, "git": git_sha(),
            "versions": {p: version(p) for p in PACKAGES},
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    save_lime(MODELS)  # fitted LIME explainer artifact loaded by the app
    with open(EXP / "runs.jsonl", "a") as f:
        f.write(json.dumps({"time": meta["created"], "stage": "finalize", "final": final,
                            "git": meta["git"], "test": results, "temporal": temporal}) + "\n")
    joblib.dump(fitted["lr"][0], EXP / "lr_baseline.joblib", compress=3)  # for trade-off figure
    print("temporal holdout:", temporal)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "finalize"])
    ap.add_argument("--model", default="lgbm", choices=list(TRIALS))
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr, te = split(load_clean())
    tune(tr) if a.stage == "tune" else finalize(tr, te, a.model)
