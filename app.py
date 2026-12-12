"""Hotel booking cancellation risk, with LIME and SHAP explanations.

Loads the saved pipeline and explainer data from models/; never trains.
"""
import threading
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.exceptions import InconsistentVersionWarning  # noqa: E402

from src.data import CAT, FEATURES, NUM  # noqa: E402
from src.explain import Explainer, sigmoid  # noqa: E402

PLOT_LOCK = threading.RLock()  # matplotlib is not thread-safe across sessions
LABELS = {
    "hotel": "Hotel", "arrival_date_month": "Arrival month",
    "arrival_date_day_of_month": "Arrival day of month", "lead_time": "Lead time (days booked in advance)",
    "stays_in_weekend_nights": "Weekend nights", "stays_in_week_nights": "Week nights",
    "adults": "Adults", "children": "Children", "babies": "Babies", "meal": "Meal plan",
    "market_segment": "Market segment", "distribution_channel": "Distribution channel",
    "is_repeated_guest": "Repeated guest (0 = no, 1 = yes)",
    "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous bookings not cancelled",
    "reserved_room_type": "Reserved room type", "deposit_type": "Deposit type",
    "days_in_waiting_list": "Days on waiting list", "customer_type": "Customer type",
    "adr": "Average daily rate (EUR)", "total_of_special_requests": "Special requests",
}
SECTIONS = {
    "Stay": ["hotel", "arrival_date_month", "arrival_date_day_of_month", "lead_time",
             "stays_in_weekend_nights", "stays_in_week_nights", "reserved_room_type", "meal"],
    "Guests and price": ["adults", "children", "babies", "adr", "total_of_special_requests",
                         "deposit_type"],
    "Channel and history": ["market_segment", "distribution_channel", "customer_type",
                            "is_repeated_guest", "previous_cancellations",
                            "previous_bookings_not_canceled", "days_in_waiting_list"],
}
assert sorted(sum(SECTIONS.values(), [])) == sorted(FEATURES)


@st.cache_resource
def load():
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)  # fail loudly on version drift
        ex = Explainer.load()
    bg = ex.background
    defaults = {c: ex.cat_names[i][int(pd.Series(bg[:, i]).mode()[0])] for i, c in enumerate(CAT)}
    defaults |= {c: ex.meta["numeric_bounds"][c]["median"] for c in NUM}
    return ex, defaults


def validate(x: dict, meta: dict) -> list[str]:
    errors = []
    for c in CAT:
        if x[c] not in meta["categorical"][c]:
            errors.append(f"{LABELS[c]}: '{x[c]}' is not a known category.")
    for c in NUM:
        b, v = meta["numeric_bounds"][c], x[c]
        if v is None or not np.isfinite(v):
            errors.append(f"{LABELS[c]} is required.")
        elif not b["min"] <= v <= b["max"]:
            errors.append(f"{LABELS[c]} must be between {b['min']:g} and {b['max']:g} "
                          "(the range seen in training).")
        elif c != "adr" and v != int(v):
            errors.append(f"{LABELS[c]} must be a whole number.")
    if not errors:
        if x["adults"] + x["children"] + x["babies"] < 1:
            errors.append("A booking needs at least one guest.")
        if x["stays_in_weekend_nights"] + x["stays_in_week_nights"] < 1:
            errors.append("A booking needs at least one night.")
    return errors


def form(ex, defaults):
    meta, x = ex.meta, {}
    with st.form("booking"):
        for title, cols in SECTIONS.items():
            st.markdown(f"**{title}**")
            grid = st.columns(4)
            for i, c in enumerate(cols):
                with grid[i % 4]:
                    if c in CAT:
                        opts = meta["categorical"][c]
                        x[c] = st.selectbox(LABELS[c], opts, index=opts.index(defaults[c]), key=c)
                    else:
                        b = meta["numeric_bounds"][c]
                        if c == "adr":
                            x[c] = st.number_input(LABELS[c], b["min"], b["max"],
                                                   float(defaults[c]), step=1.0, key=c)
                        else:
                            x[c] = st.number_input(LABELS[c], int(b["min"]), int(b["max"]),
                                                   int(defaults[c]), step=1, key=c)
        submitted = st.form_submit_button("Predict and explain", type="primary")
    return x, submitted


def fmt(v, scale):
    return f"{v:+.3f} log-odds (= {sigmoid(v):.1%})" if scale == "log-odds" else f"{v:.3f}"


def shap_plot(e):
    t = e["table"]
    expl = shap.Explanation(values=t["shap"].to_numpy(), base_values=e["shap_base"],
                            data=t["value"].astype(str).to_numpy(),
                            feature_names=[LABELS[f] for f in t["feature"]])
    with PLOT_LOCK:
        shap.plots.waterfall(expl, max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(7, 5)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)


def lime_plot(e):
    t = e["table"].reindex(e["table"]["lime"].abs().sort_values(ascending=False).index).head(10)
    with PLOT_LOCK:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(t["lime_rule"], t["lime"], color=np.where(t["lime"] > 0, "#d62728", "#1f77b4"))
        ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"LIME weight ({e['scale']}); red raises cancellation risk")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)


def plain_language(e, thr):
    t = e["table"].set_index("feature")
    up = [LABELS[f] for f in t["shap"].sort_values(ascending=False).index[:3] if t.at[f, "shap"] > 0]
    down = [LABELS[f] for f in t["shap"].sort_values().index[:3] if t.at[f, "shap"] < 0]
    p = e["probability"]
    verdict = "likely to be cancelled" if p >= thr else "likely to be kept"
    lines = [f"The model estimates a **{p:.0%} chance** that this booking is cancelled, so it "
             f"treats the booking as **{verdict}** (bookings at or above {thr:.0%} are flagged)."]
    if up:
        lines.append(f"The details that raise the risk most are: {', '.join(up)}.")
    if down:
        lines.append(f"The details that lower it most are: {', '.join(down)}.")
    n = len(e["shared_top3"])
    lines.append(f"The two explanation methods share **{n} of their 3** most important details"
                 + (f" and agree on the direction for {e['directional_agreement']:.0%} of those."
                    if n else "."))
    return " ".join(lines)


LIMITATIONS = """
* These explanations describe **how the model reacts**, not what causes cancellations. A
  detail that raises the risk is associated with cancellations in 2015-2017 data from two
  Portuguese hotels; changing it will not necessarily change the guest's behaviour.
* **SHAP** splits the gap between an average booking and this booking among the details,
  exactly. **LIME** fits a simple model to random variations of this booking, so it is an
  approximation: check its fit (R²). Its random draws are fixed, so the same booking always
  gets the same LIME result, but a different random seed would shift it slightly.
* When the two methods disagree, neither is wrong by definition: they answer slightly
  different questions (contribution relative to the average booking vs. effect of being in
  this value range). Treat details both methods rank highly as the most reliable.
* On this data LIME tends to highlight the same few details for almost every booking (deposit
  type and past cancellations), because it compares a typical value such as "no deposit"
  with rare ones such as "non-refundable". SHAP is more specific to the booking in front of you.
* Some booking details (country, parking, room changes) were deliberately left out because
  they are only known after check-in.
"""


def main():
    st.set_page_config(
        page_title="Hotel booking cancellation prediction, explained with SHAP and LIME",
        page_icon="🏨",
        layout="wide",
        menu_items={
            "About": "Explainable hotel booking cancellation prediction (LightGBM + SHAP + LIME). "
                     "Source: https://github.com/SyedMuhammadFaheem/explainable-hotel-cancellation",
        },
    )
    st.title("Hotel booking cancellation risk, explained")
    ex, defaults = load()
    meta, scale = ex.meta, ex.scale
    st.caption(f"Model: {meta['model'].upper()} | test ROC-AUC {meta['test']['roc_auc']:.3f}, "
               f"PR-AUC {meta['test']['pr_auc']:.3f} | explanations on the **{scale}** scale")

    x, submitted = form(ex, defaults)
    if not submitted:
        st.info("Fill in the booking details and press **Predict and explain**.")
        return
    errors = validate(x, meta)
    if errors:
        for err in errors:
            st.error(err)
        st.stop()

    row = pd.DataFrame([x])[FEATURES]
    e = ex.explain(row)
    p, thr = e["probability"], meta["threshold"]

    st.header("Prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted outcome", "Cancelled" if p >= thr else "Not cancelled")
    c2.metric("P(cancelled)", f"{p:.1%}")
    c3.metric("P(not cancelled)", f"{1 - p:.1%}")
    st.caption(f"Decision threshold {thr:.2f}, chosen to maximise F1 on out-of-fold "
               "training predictions.")

    st.header("In plain language")
    st.markdown(plain_language(e, thr))
    with st.expander("Limitations of these explanations", expanded=True):
        st.markdown(LIMITATIONS)

    st.header("Local explanations")
    st.caption(f"Both methods explain the same output: the model's **{scale}** of cancellation "
               "for this booking, attributed to the 21 original input fields.")
    left, right = st.columns(2)
    with left:
        st.subheader("SHAP")
        shap_plot(e)
        st.table(pd.DataFrame({"SHAP diagnostic": [
            "Baseline (expected value)", "Reconstructed output (baseline + sum of SHAP)",
            "Model output", "Absolute reconstruction error", "Output scale"],
            "Value": [fmt(e["shap_base"], scale), fmt(e["shap_reconstructed"], scale),
                      fmt(e["black_box"], scale), f"{e['shap_abs_error']:.2e}", scale]}))
    with right:
        st.subheader("LIME")
        lime_plot(e)
        st.table(pd.DataFrame({"LIME diagnostic": [
            "Local weighted fidelity (R²)", "Black-box prediction at this booking",
            "Local surrogate prediction at this booking", "Output scale"],
            "Value": [f"{e['lime_r2']:.3f}", fmt(e["lime_black_box"], scale),
                      fmt(e["lime_surrogate"], scale), scale]}))

    st.header("Agreement between LIME and SHAP")
    a1, a2 = st.columns(2)
    a1.metric("Top-3 feature agreement", f"{e['top3_agreement']:.2f}",
              help="Shared features in both top-3 lists (ranked by |importance|) / 3")
    d = e["directional_agreement"]
    a2.metric("Directional agreement (shared features)", "n/a" if np.isnan(d) else f"{d:.2f}",
              help="Share of shared top-3 features whose SHAP and LIME signs match")
    st.table(pd.DataFrame({"Rank": [1, 2, 3],
                           "SHAP top 3": [LABELS[f] for f in e["shap_top3"]],
                           "LIME top 3": [LABELS[f] for f in e["lime_top3"]]}))
    with st.expander("All feature attributions"):
        st.dataframe(e["table"].astype({"value": str}).rename(columns={"shap": f"SHAP ({scale})",
                                                "lime": f"LIME weight ({scale})"}),
                     hide_index=True)


if __name__ == "__main__":
    main()
