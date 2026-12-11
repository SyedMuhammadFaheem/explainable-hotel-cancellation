"""Local explanations shared by the app and the evaluation script.

SHAP and LIME both explain the same scalar f(x): the model's log-odds for boosted
trees, or its cancellation probability for a random forest (TreeSHAP's native
output for each). Both work on the encoded matrix, which has exactly one column
per original feature, so every attribution maps back to an input field.
"""
import copy
import json
from pathlib import Path

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.data import CAT, FEATURES

MODELS = Path(__file__).resolve().parents[1] / "models"
CAT_IDX = list(range(len(CAT)))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Explainer:
    def __init__(self, pipe, background: pd.DataFrame, meta: dict, lime=None):
        self.pipe, self.prep, self.model, self.meta = pipe, pipe["prep"], pipe["model"], meta
        self.scale = meta["output_scale"]
        # TreeSHAP has no fitted state beyond the saved model, so it is rebuilt (exact, ~ms).
        self.shap = shap.TreeExplainer(self.model)
        self.background = background[FEATURES].to_numpy(dtype=float)
        self.cat_names = {i: list(meta["categorical"][c]) for i, c in enumerate(CAT)}
        self._lime = {} if lime is None else {(0, None): lime}  # saved seed-0 explainer

    @classmethod
    def load(cls, folder=MODELS):
        meta = json.loads((folder / "metadata.json").read_text())
        with open(folder / "lime_explainer.pkl", "rb") as fh:
            lime = cloudpickle.load(fh)
        return cls(joblib.load(folder / "pipeline.joblib"),
                   pd.read_parquet(folder / "lime_background.parquet"), meta, lime)

    def f(self, Z):
        """The explained output on the encoded matrix (log-odds or probability)."""
        X = pd.DataFrame(np.asarray(Z, dtype=float), columns=FEATURES)
        if self.scale == "log-odds":
            if hasattr(self.model, "booster_"):  # LightGBM
                return self.model.predict(X, raw_score=True)
            return self.model.predict(X, output_margin=True)  # XGBoost
        return self.model.predict_proba(X)[:, 1]

    def proba(self, x_raw: pd.DataFrame) -> float:
        return float(self.pipe.predict_proba(x_raw[FEATURES])[0, 1])

    def lime(self, seed=0, kernel_width=None):
        key = (seed, kernel_width)
        if key not in self._lime:
            self._lime[key] = make_lime(self.background, self.cat_names, seed, kernel_width)
        # LIME's RNG advances with every call; a copy restarts it, so the same booking and
        # seed always give the same explanation, whatever was explained before.
        return copy.deepcopy(self._lime[key])

    def explain(self, x_raw: pd.DataFrame, seed=0, num_samples=5000, kernel_width=None):
        z = self.prep.transform(x_raw[FEATURES])[FEATURES].to_numpy(dtype=float)
        fx = float(self.f(z)[0])

        sv = self.shap(pd.DataFrame(z, columns=FEATURES))
        phi, base = sv.values[0], sv.base_values[0]
        if phi.ndim == 2:  # sklearn forests return one column per class
            phi, base = phi[:, 1], base[1]
        base = float(base)
        recon = base + float(phi.sum())

        exp = self.lime(seed, kernel_width).explain_instance(
            z[0], self.f, num_features=len(FEATURES), num_samples=num_samples)
        lime_w = dict(exp.local_exp[1])  # regression mode stores the real weights under 1
        rules = dict(zip([i for i, _ in exp.local_exp[1]], [r for r, _ in exp.as_list(1)]))

        table = pd.DataFrame({
            "feature": FEATURES,
            "value": [x_raw.iloc[0][c] for c in FEATURES],
            "shap": phi,
            "lime": [lime_w.get(i, 0.0) for i in range(len(FEATURES))],
            "lime_rule": [rules.get(i, "") for i in range(len(FEATURES))],
        })
        return {"table": table, **agreement(table), "scale": self.scale,
                "black_box": fx, "probability": self.proba(x_raw),
                "shap_base": base, "shap_reconstructed": recon,
                "shap_abs_error": abs(recon - fx),
                "lime_r2": float(exp.score), "lime_surrogate": float(exp.local_pred[0]),
                "lime_black_box": float(exp.predicted_value),
                "lime_intercept": float(exp.intercept[1])}


def make_lime(background, cat_names, seed=0, kernel_width=None):
    """LIME in regression mode on the encoded matrix (quartile bins, readable categories)."""
    return LimeTabularExplainer(
        background, mode="regression", feature_names=FEATURES, categorical_features=CAT_IDX,
        categorical_names=cat_names, discretize_continuous=True, kernel_width=kernel_width,
        random_state=seed)


def save_lime(folder=MODELS):
    """Fit LIME's discretiser on the saved background and store it as an artifact."""
    meta = json.loads((folder / "metadata.json").read_text())
    bg = pd.read_parquet(folder / "lime_background.parquet")[FEATURES].to_numpy(dtype=float)
    cat_names = {i: list(meta["categorical"][c]) for i, c in enumerate(CAT)}
    with open(folder / "lime_explainer.pkl", "wb") as fh:
        cloudpickle.dump(make_lime(bg, cat_names), fh)


def top_k(s: pd.Series, k=3):
    return list(s.abs().sort_values(ascending=False, kind="stable").index[:k])


def agreement(table: pd.DataFrame, k=3):
    t = table.set_index("feature")
    s_top, l_top = top_k(t["shap"], k), top_k(t["lime"], k)
    shared = [f for f in s_top if f in l_top]
    same = [np.sign(t.at[f, "shap"]) == np.sign(t.at[f, "lime"]) for f in shared]
    return {"shap_top3": s_top, "lime_top3": l_top, "shared_top3": shared,
            "top3_agreement": len(shared) / k,
            # direction among shared features (nan when nothing is shared) and Krishna-style /k
            "directional_agreement": float(np.mean(same)) if shared else float("nan"),
            "sign_agreement_k": float(sum(same)) / k}
