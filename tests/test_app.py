from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.data import FEATURES, load_clean, split
from src.explain import Explainer

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def ex():
    return Explainer.load()


@pytest.fixture(scope="module")
def rows():
    return split(load_clean())[1].sample(5, random_state=0)


def test_explanations_explain_the_same_output(ex, rows):
    for i in range(len(rows)):
        e = ex.explain(rows.iloc[[i]])
        assert e["shap_abs_error"] < 1e-5                     # SHAP additivity
        assert e["lime_black_box"] == pytest.approx(e["black_box"])  # LIME saw the same f(x)
        assert list(e["table"]["feature"]) == FEATURES        # original features only
        assert 0 <= e["top3_agreement"] <= 1 and e["lime_r2"] <= 1
        p = e["probability"]
        expected = np.log(p / (1 - p)) if ex.scale == "log-odds" else p
        assert e["black_box"] == pytest.approx(expected, abs=1e-5)


def test_lime_explainer_is_loaded_from_artifact(ex):
    from lime.lime_tabular import LimeTabularExplainer
    saved = ex._lime[(0, None)]  # set from models/lime_explainer.pkl, not rebuilt
    assert isinstance(saved, LimeTabularExplainer)


def test_same_booking_gives_same_explanation(ex, rows):
    a, b = ex.explain(rows.iloc[[0]]), ex.explain(rows.iloc[[0]])
    assert a["lime_r2"] == b["lime_r2"]
    assert a["table"]["lime"].tolist() == b["table"]["lime"].tolist()


def test_validation_rules(ex):
    from app import validate
    ok = {c: ex.meta["categorical"][c][0] for c in ex.meta["categorical"]}
    ok |= {c: b["median"] for c, b in ex.meta["numeric_bounds"].items()}
    ok |= {"adults": 2, "stays_in_week_nights": 2}
    assert validate(ok, ex.meta) == []
    assert validate(ok | {"adults": 0, "children": 0, "babies": 0}, ex.meta)
    assert validate(ok | {"stays_in_weekend_nights": 0, "stays_in_week_nights": 0}, ex.meta)
    assert validate(ok | {"adr": -5.0}, ex.meta)
    assert validate(ok | {"hotel": "Motel"}, ex.meta)
    assert validate(ok | {"lead_time": 2.5}, ex.meta)


def test_app_predicts_without_training(monkeypatch):
    def no_fit(*a, **k):
        raise AssertionError("the app must not train")
    import lightgbm, sklearn.pipeline, xgboost  # noqa: E401
    for cls in (sklearn.pipeline.Pipeline, lightgbm.LGBMClassifier, xgboost.XGBClassifier):
        monkeypatch.setattr(cls, "fit", no_fit)

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "P(cancelled)" in labels and "Top-3 feature agreement" in labels


def test_app_rejects_invalid_booking():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for key in ("stays_in_weekend_nights", "stays_in_week_nights"):
        at.number_input(key=key).set_value(0)
    at.button[0].click().run()
    assert not at.exception
    assert any("at least one night" in e.value for e in at.error)
