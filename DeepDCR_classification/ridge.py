"""Fit, evaluate and apply the research-use A2 Ridge difficulty classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from deepdcr_pericare.case_packet import build_public_deepdcr_result
from deepdcr_pericare.difficulty import (
    CLINICAL, DIFFICULTY_THRESHOLD, FEATURES, MODEL_VERSION, MORPHOLOGY,
)
from deepdcr_pericare.schemas import DeepDCRResult


def build_pipeline() -> Pipeline:
    # Keep the reference design-matrix order. Only symptoms are one-hot encoded.
    design = ColumnTransformer([
        ("demographics", "passthrough", list(CLINICAL[:3])),
        ("symptoms", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["symptoms"]),
        ("remaining", "passthrough", list(FEATURES[4:])),
    ])
    # sklearn 1.10 introduced alpha = 1/C for logistic regression.
    strength = {"alpha": 4.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.25}
    return Pipeline([
        ("design", design),
        ("scale", StandardScaler()),
        ("ridge", LogisticRegression(solver="lbfgs", max_iter=1000, **strength)),
    ])


def features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing A2 inputs: {', '.join(missing)}")
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("Expected nonempty rows with unique feature names")
    x = frame.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(x.values).all():
        raise ValueError("All 19 A2 inputs must contain finite numbers")
    for key, codes in {
        "surgical_eye": (1, 2),
        "sex": (1, 2),
        "symptoms": (1, 2, 3, 5, 6),
        "previous_treatment_history": (0, 1),
        "systemic_medical_history": (0, 1),
    }.items():
        if not x[key].isin(codes).all():
            raise ValueError(f"Invalid {key} code, expected one of {codes}")
    return x


def development_data(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray]:
    if "cohort" in frame and not frame["cohort"].fillna("").eq("Internal").all():
        raise ValueError("Use Internal development rows only for fit and evaluate")
    if target in FEATURES or target not in frame:
        raise ValueError("Supply a separate binary difficulty target column")
    y = pd.to_numeric(frame[target], errors="coerce")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("Difficulty labels must contain both 0 and 1 and no other values")
    return features(frame), y.to_numpy(dtype=int)


def fit(frame: pd.DataFrame, target: str = "difficult") -> Pipeline:
    x, y = development_data(frame, target)
    return build_pipeline().fit(x, y)


def out_of_fold(frame: pd.DataFrame, target: str = "difficult") -> tuple[np.ndarray, np.ndarray]:
    x, y = development_data(frame, target)
    if np.bincount(y).min() < 5:
        raise ValueError("Five-fold evaluation needs at least five rows per class")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(build_pipeline(), x, y, cv=folds, method="predict_proba")
    return y, probabilities[:, 1]


def evaluate(frame: pd.DataFrame, target: str = "difficult") -> dict:
    y, p = out_of_fold(frame, target)
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    # Exclude the no-positive sentinel and use the first maximum on ties.
    local = thresholds[1 + np.argmax((tpr - fpr)[1:])]
    tn, fp, fn, tp = confusion_matrix(y, p >= DIFFICULTY_THRESHOLD, labels=[0, 1]).ravel()
    return {
        "model_version": MODEL_VERSION,
        "n": len(y),
        "oof_auroc": float(roc_auc_score(y, p)),
        "oof_youden_threshold": float(local),
        "locked_threshold": DIFFICULTY_THRESHOLD,
        "at_locked_threshold": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def predict_case(model: Pipeline, frame: pd.DataFrame) -> DeepDCRResult:
    if len(frame) != 1 or "case_id" not in frame or pd.isna(frame["case_id"].iloc[0]):
        raise ValueError("Prediction requires one row with a pseudonymous case_id")
    x = features(frame)
    probability = float(model.predict_proba(x)[0, 1])
    # Export only approved summary fields. Clinical inputs stay local.
    return build_public_deepdcr_result({
        "case_id": str(frame["case_id"].iloc[0]),
        "surgical_side": {1: "right", 2: "left"}[x["surgical_eye"].iloc[0]],
        "model_version": MODEL_VERSION,
        "surgical_difficulty_probability": probability,
        "surgical_difficulty_threshold": DIFFICULTY_THRESHOLD,
        "morphometrics": x.loc[:, list(MORPHOLOGY)].iloc[0].to_dict(),
    })


def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model_version": MODEL_VERSION,
        "threshold": DIFFICULTY_THRESHOLD,
        "features": FEATURES,
        "pipeline": model,
    }, path)


def load_model(path: Path) -> Pipeline:
    """Load only trusted local artifacts. joblib files can execute code on load."""
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("model_version") != MODEL_VERSION
        or artifact.get("threshold") != DIFFICULTY_THRESHOLD
        or artifact.get("features") != FEATURES
    ):
        raise ValueError("Incompatible A2 Ridge artifact or threshold")
    model = artifact.get("pipeline")
    if (
        not isinstance(model, Pipeline)
        or not isinstance(model.named_steps.get("ridge"), LogisticRegression)
        or tuple(getattr(model, "feature_names_in_", ())) != FEATURES
        or not np.array_equal(getattr(model, "classes_", None), [0, 1])
    ):
        raise ValueError("Expected a fitted binary A2 Ridge pipeline")
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("fit", "evaluate", "predict"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--input", required=True, type=Path, help="Local CSV file")
        if action != "predict":
            cmd.add_argument("--target", default="difficult")
        if action != "evaluate":
            cmd.add_argument("--model", required=True, type=Path, help="Trusted private joblib file")
        if action == "predict":
            cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in vars(args).values() if isinstance(p, Path)]
    if len(paths) != len(set(paths)):
        parser.error("Input, model and output must be different files")
    try:
        frame = pd.read_csv(
            args.input, encoding="utf-8-sig", dtype={"case_id": str},
            float_precision="round_trip",
        )
        if args.action == "fit":
            save_model(fit(frame, args.target), args.model)
        elif args.action == "evaluate":
            print(json.dumps(evaluate(frame, args.target), indent=2))
        else:
            result = predict_case(load_model(args.model), frame)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
