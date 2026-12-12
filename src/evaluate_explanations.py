"""Evaluate the explanation pipeline on random held-out observations.

    python -m src.evaluate_explanations

Draws 50 random test observations; the first 30 are the main evaluation and all 50 a
robustness check. Writes per-row results, summary statistics for both, the three
representative cases (from the 30) with supporting evidence, the 5-seed LIME stability
check, and the report figures.
"""
import copy
import itertools
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from src.data import CAT, FEATURES, NUM, ROOT, SEED, TARGET, load_clean, split  # noqa: E402
from src.explain import Explainer  # noqa: E402

EXP, FIG = ROOT / "experiments", ROOT / "report" / "figures"
N_EVAL, N_MAIN = 50, 30  # the first N_MAIN of the N_EVAL rows are the main evaluation
METRICS = ["lime_r2", "surrogate_gap", "shap_abs_error", "top3_agreement",
           "directional_agreement", "sign_agreement_k"]


def evaluate(ex, test):
    # one row per feature group, so near-identical bookings are not double counted
    rows = test.drop_duplicates("group").sample(N_EVAL, random_state=SEED)
    out = []
    for i, (idx, r) in enumerate(rows.iterrows()):
        e = ex.explain(rows.loc[[idx]])
        out.append({"order": i, "test_index": idx, "y_true": int(r[TARGET]),
                    "probability": e["probability"], "black_box": e["black_box"],
                    "lime_r2": e["lime_r2"], "lime_surrogate": e["lime_surrogate"],
                    "surrogate_gap": abs(e["lime_surrogate"] - e["black_box"]),
                    "shap_base": e["shap_base"], "shap_reconstructed": e["shap_reconstructed"],
                    "shap_abs_error": e["shap_abs_error"],
                    "top3_agreement": e["top3_agreement"],
                    "directional_agreement": e["directional_agreement"],
                    "sign_agreement_k": e["sign_agreement_k"],
                    "shap_top3": "|".join(e["shap_top3"]), "lime_top3": "|".join(e["lime_top3"])})
    return pd.DataFrame(out)


def summarise(df):
    parts = []
    for label, d in [(f"all_{N_EVAL}", df), (f"first_{N_MAIN}", df.head(N_MAIN))]:
        s = d[METRICS].agg(["mean", "median", "std", "min", "max"]).T
        s["n"] = d[METRICS].notna().sum()
        s.insert(0, "subset", label)
        parts.append(s)
    return pd.concat(parts).rename_axis("metric").reset_index()


def pick_cases(df):
    high = df[df.top3_agreement >= 2 / 3].sort_values("lime_r2", ascending=False).iloc[0]
    low = df.sort_values("lime_r2").iloc[0]
    rest = df[~df.test_index.isin([high.test_index, low.test_index])]
    # disagreement despite reasonable fidelity is the informative case
    dis = rest.sort_values(["top3_agreement", "sign_agreement_k", "lime_r2"],
                           ascending=[True, True, False]).iloc[0]
    return {"high_fidelity_agreement": high, "low_fidelity": low, "disagreement": dis}


def investigate(ex, test, case):
    x = test.loc[[int(case.test_index)]]
    e = ex.explain(x)
    z = ex.prep.transform(x[FEATURES])[FEATURES].to_numpy(dtype=float)
    d = len(FEATURES)
    # 1. kernel-width sensitivity (LIME default is 0.75 * sqrt(d))
    widths = {f"{m}*sqrt(d)": m * np.sqrt(d) for m in (0.25, 0.5, 0.75, 1.5, 3.0)}
    kw = {k: {"lime_r2": (r := ex.explain(x, kernel_width=w))["lime_r2"],
              "lime_top3": r["lime_top3"], "top3_agreement": r["top3_agreement"]}
          for k, w in widths.items()}
    # 2. how typical the instance's LIME bin / category is in the background data
    lime = ex.lime(0)
    disc_bg = lime.discretizer.discretize(ex.background.copy())
    disc_x = lime.discretizer.discretize(z.copy())[0]
    union = list(dict.fromkeys(e["shap_top3"] + e["lime_top3"]))
    bins = {}
    for f in union:
        j = FEATURES.index(f)
        col_bg, val = (ex.background[:, j], z[0, j]) if f in CAT else (disc_bg[:, j], disc_x[j])
        row = e["table"].set_index("feature").loc[f]
        bins[f] = {"value": str(row.value), "lime_rule": row.lime_rule,
                   "share_of_background_in_same_bin": float(np.mean(col_bg == val)),
                   "shap": float(row.shap), "lime": float(row.lime)}
    # 3. local non-linearity: individual conditional expectation over each numeric top feature
    ice = {}
    for f in [f for f in union if f in NUM]:
        j = FEATURES.index(f)
        grid = np.unique(np.quantile(ex.background[:, j], np.linspace(0, 1, 21)))
        Z = np.repeat(z, len(grid), axis=0)
        Z[:, j] = grid
        ice[f] = {"grid": grid.tolist(), "f": ex.f(Z).tolist()}
    return {"test_index": int(case.test_index), "y_true": int(case.y_true),
            "probability": e["probability"], "black_box": e["black_box"],
            "lime_r2": e["lime_r2"], "lime_surrogate": e["lime_surrogate"],
            "shap_base": e["shap_base"], "shap_top3": e["shap_top3"],
            "lime_top3": e["lime_top3"], "top3_agreement": e["top3_agreement"],
            "directional_agreement": e["directional_agreement"],
            "kernel_width_sensitivity": kw, "bins": bins, "ice": ice,
            "inputs": {c: str(x.iloc[0][c]) for c in FEATURES}}


def seed_stability(ex, x, seeds=range(5)):
    runs = [ex.explain(x, seed=s) for s in seeds]
    W = pd.DataFrame({f"seed_{s}": r["table"].set_index("feature")["lime"]
                      for s, r in zip(seeds, runs)})
    jac = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))  # noqa: E731
    topk = {k: [list(W[c].abs().sort_values(ascending=False).index[:k]) for c in W]
            for k in (3, 5)}
    pair = {k: float(np.mean([jac(a, b) for a, b in itertools.combinations(v, 2)]))
            for k, v in topk.items()}
    S = W.filter(like="seed")
    W["mean"], W["std"] = S.mean(axis=1), S.std(axis=1)
    W["sign_consistent"] = S.apply(lambda r: len(set(np.sign(r))) == 1, axis=1)
    W["top3_frequency"] = [sum(f in t for t in topk[3]) / len(seeds) for f in W.index]
    summary = {"lime_r2_per_seed": [r["lime_r2"] for r in runs],
               "top3_per_seed": topk[3], "mean_pairwise_jaccard_top3": pair[3],
               "mean_pairwise_jaccard_top5": pair[5],
               "top3_agreement_with_shap_per_seed": [r["top3_agreement"] for r in runs],
               "share_features_sign_consistent": float(W.sign_consistent.mean())}
    return W.sort_values("mean", key=abs, ascending=False), summary


def lime_variants(ex, test):
    """Same 50 rows under three LIME configurations, to show why LIME and SHAP disagree."""
    from lime.lime_tabular import LimeTabularExplainer

    from src.explain import CAT_IDX, agreement
    rows = test.drop_duplicates("group").sample(N_EVAL, random_state=SEED)
    bg = ex.background
    mu, sd = bg.mean(0), bg.std(0) + 1e-12
    num = np.arange(len(CAT), len(FEATURES))
    variants = {"quartile bins (default, used in app)": {"discretize_continuous": True},
                "decile bins": {"discretize_continuous": True, "discretizer": "decile"},
                "continuous, sampled around instance": {"discretize_continuous": False,
                                                        "sample_around_instance": True}}
    out = []
    for name, kw in variants.items():
        lime = LimeTabularExplainer(bg, mode="regression", feature_names=FEATURES,
                                    categorical_features=CAT_IDX, categorical_names=ex.cat_names,
                                    random_state=0, **kw)
        r2, agr, gap, tops = [], [], [], []
        for i in range(len(rows)):
            x = rows.iloc[[i]]
            z = ex.prep.transform(x[FEATURES])[FEATURES].to_numpy(dtype=float)
            # fresh RNG state per row, as in the app and the main evaluation
            e = copy.deepcopy(lime).explain_instance(z[0], ex.f, num_features=len(FEATURES),
                                                     num_samples=5000)
            w = dict(e.local_exp[1])
            lw = np.array([w.get(j, 0.0) for j in range(len(FEATURES))])
            if not kw["discretize_continuous"]:  # slope on standardised x -> contribution at x
                lw[num] = lw[num] * (z[0, num] - mu[num]) / sd[num]
            t = pd.DataFrame({"feature": FEATURES, "shap": ex.explain(x)["table"]["shap"],
                              "lime": lw})
            a = agreement(t)
            r2.append(e.score); agr.append(a["top3_agreement"]); tops.append(tuple(a["lime_top3"]))
            gap.append(abs(e.local_pred[0] - e.predicted_value))
        out.append({"configuration": name, "lime_r2_median": np.median(r2),
                    "lime_r2_min": min(r2), "lime_r2_max": max(r2),
                    "top3_agreement_mean": np.mean(agr), "surrogate_gap_median": np.median(gap),
                    "distinct_lime_top3_sets": len(set(tops))})
    return pd.DataFrame(out)


def figures(ex, df, test, W):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    ax[0].hist(df.lime_r2, bins=15, color="#4C72B0"); ax[0].set_title("LIME weighted $R^2$")
    ax[1].hist(df.shap_abs_error, bins=15, color="#55A868")
    ax[1].set_title("|SHAP reconstruction error|")
    vc = df.top3_agreement.round(2).value_counts().sort_index()
    ax[2].bar([f"{v:.2f}" for v in vc.index], vc.values, color="#C44E52")
    ax[2].set_title("Top-3 agreement")
    for a in ax:
        a.set_ylabel("observations")
    fig.tight_layout(); fig.savefig(FIG / "explanation_eval.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    W.filter(like="seed").head(8).plot.barh(ax=ax, width=0.8)
    ax.invert_yaxis(); ax.set_xlabel(f"LIME weight ({ex.scale})")
    ax.set_title("LIME weights across 5 seeds (top 8 features)")
    fig.tight_layout(); fig.savefig(FIG / "seed_stability.png", dpi=200); plt.close(fig)

    # global importance: mean |SHAP| of the deployed model vs |coef| of the LR baseline
    sample = test.sample(3000, random_state=SEED)
    Z = ex.prep.transform(sample[FEATURES])[FEATURES]
    sv = ex.shap(Z).values
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    g = pd.Series(np.abs(sv).mean(0), index=FEATURES, name="mean_abs_shap")
    lr = joblib.load(EXP / "lr_baseline.joblib")
    names = lr["prep"].get_feature_names_out()
    coef = pd.Series(np.abs(lr["model"].coef_[0]), index=names)
    lr_imp = pd.Series({f: coef[[n for n in names if n.split("__", 1)[1] == f
                                 or n.split("__", 1)[1].startswith(f + "_")]].max()
                        for f in FEATURES}, name="lr_max_abs_coef")
    imp = pd.concat([g, lr_imp], axis=1).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(EXP / "global_importance.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    imp.mean_abs_shap.plot.barh(ax=ax[0], color="#4C72B0")
    ax[0].set_title(f"Deployed model: mean |SHAP| ({ex.scale})")
    imp.lr_max_abs_coef.plot.barh(ax=ax[1], color="#8172B2")
    ax[1].set_title("Logistic regression: max |coef| (standardised / one-hot)")
    ax[0].invert_yaxis(); fig.tight_layout()
    fig.savefig(FIG / "global_importance.png", dpi=200); plt.close(fig)

    p = ex.pipe.predict_proba(test[FEATURES])[:, 1]
    fy, fx = calibration_curve(test[TARGET], p, n_bins=10)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.plot(fx, fy, "o-")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed cancellation rate")
    ax.set_title("Reliability (test set)"); fig.tight_layout()
    fig.savefig(FIG / "reliability.png", dpi=200); plt.close(fig)


def main():
    _, test = split(load_clean())
    ex = Explainer.load()
    df = evaluate(ex, test)
    df.to_csv(EXP / f"explanation_eval_{N_EVAL}.csv", index=False)
    summary = summarise(df)
    summary.to_csv(EXP / "explanation_summary.csv", index=False)
    print(summary.to_string(index=False))

    main_df = df.head(N_MAIN)
    cases = {k: investigate(ex, test, c) for k, c in pick_cases(main_df).items()}
    (EXP / "cases.json").write_text(json.dumps(cases, indent=2, default=str))
    for k, c in cases.items():
        print(k, c["test_index"], f"R2={c['lime_r2']:.3f}", c["shap_top3"], c["lime_top3"])

    # seed stability on the observation with median LIME fidelity (a typical case)
    mid = main_df.iloc[(main_df.lime_r2 - main_df.lime_r2.median()).abs().argsort().iloc[0]]
    W, s = seed_stability(ex, test.loc[[int(mid.test_index)]])
    W.to_csv(EXP / "seed_stability.csv")
    (EXP / "seed_stability_summary.json").write_text(
        json.dumps({"test_index": int(mid.test_index), **s}, indent=2))
    print("seed stability:", json.dumps(s))
    v = lime_variants(ex, test)
    v.to_csv(EXP / "lime_variants.csv", index=False)
    print(v.to_string(index=False))
    figures(ex, main_df, test, W)


if __name__ == "__main__":
    main()
