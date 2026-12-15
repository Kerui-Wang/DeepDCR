"""Locally generated synthetic rows only."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn", minversion="1.2")

from sklearn.model_selection import StratifiedKFold

from DeepDCR_classification import ridge
from deepdcr_pericare.case_packet import build_public_deepdcr_result
from deepdcr_pericare.difficulty import DIFFICULTY_THRESHOLD, FEATURES, MORPHOLOGY


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/synthetic_case/synthetic_features.csv"


@pytest.fixture
def train():
    rng = np.random.default_rng(25)
    df = pd.concat([pd.read_csv(EXAMPLE)] * 40, ignore_index=True)
    df["case_id"] = [f"SYN-{i}" for i in range(40)]
    df["age"] = rng.integers(18, 80, len(df))
    df["symptoms"] = [1, 2, 5, 6] * 10
    df["surgical_eye"] = rng.choice([1, 2], len(df))
    df["difficult"] = [0, 1, 0, 0, 1] * 8
    df["cohort"] = "Internal"
    return df


def test_feature_contract_and_unseen_category(train):
    model = ridge.fit(train)
    assert list(model.feature_names_in_) == list(FEATURES)
    assert len(FEATURES) == 19
    assert model.named_steps["ridge"].solver == "lbfgs"
    x = train.iloc[:1].copy()
    x["symptoms"] = 3
    encoded = model.named_steps["design"].transform(ridge.features(x))
    assert encoded.shape == (1, 22)
    assert not encoded[0, 3:7].any()
    first = ridge.predict_case(model, x)
    assert set(first.morphometrics) == set(MORPHOLOGY)
    x["severity_of_symptoms(MUNK)"] = 4
    x["dl_00"] = 999
    x["surgical_side"] = 0
    x["difficult"] = 1
    assert ridge.predict_case(model, x[x.columns[::-1]]) == first


def test_oof_predictions_use_only_the_training_partition(train):
    y, scores = ridge.out_of_fold(train)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, val in splitter.split(train, y):
        fold = ridge.fit(train.iloc[tr])
        expected = fold.predict_proba(ridge.features(train.iloc[val]))[:, 1]
        np.testing.assert_allclose(scores[val], expected)
    metrics = ridge.evaluate(train)
    assert metrics["locked_threshold"] == DIFFICULTY_THRESHOLD
    assert metrics["oof_youden_threshold"] in scores
    assert sum(metrics["at_locked_threshold"].values()) == len(train)


def test_input_checks(train):
    with pytest.raises(ValueError, match="Internal"):
        ridge.fit(train.assign(cohort="External 1"))
    with pytest.raises(ValueError, match="Missing A2"):
        ridge.fit(train.drop(columns="age"))
    with pytest.raises(ValueError, match="finite"):
        ridge.fit(train.assign(lac_volume_mm3=np.nan))
    with pytest.raises(ValueError, match="surgical_eye"):
        ridge.fit(train.assign(surgical_eye=0))
    with pytest.raises(ValueError, match="labels"):
        ridge.fit(train.assign(difficult=2))
    with pytest.raises(ValueError, match="one row"):
        ridge.predict_case(ridge.fit(train), train)


def test_fit_predict_minimize_and_reject_stale_artifact(train, tmp_path):
    source = tmp_path / "training.csv"
    source_model = tmp_path / "model.joblib"
    result = tmp_path / "result.json"
    train.to_csv(source, index=False)
    assert ridge.main(["fit", "--input", str(source), "--model", str(source_model)]) == 0
    assert ridge.main(["predict", "--input", str(EXAMPLE), "--model", str(source_model),
                       "--output", str(result)]) == 0
    packet = json.loads(result.read_text(encoding="utf-8"))
    assert packet["case_id"] == "SYN-001"
    assert packet["surgical_side"] == "right"
    assert packet["model_version"] == "Ridge2"
    assert packet["surgical_difficulty_threshold"] == DIFFICULTY_THRESHOLD
    assert "age" not in packet and "sex" not in packet and "difficult" not in packet
    assert build_public_deepdcr_result(packet).model_dump(mode="json") == packet
    bundle = ridge.joblib.load(source_model)
    bundle["threshold"] = 0.4
    ridge.joblib.dump(bundle, source_model)
    with pytest.raises(ValueError, match="Incompatible"):
        ridge.load_model(source_model)
