import pickle
import pandas as pd
import numpy as np
from app.config import (
    MODEL_BUNDLE_PATH, MODEL_PATH, SCALER_PATH, ENCODER_PATH,
    GRADE_DESCRIPTIONS
)

# ── Singleton: load model once at startup ─────────────────────
_bundle = None


def _is_bundle(obj: dict) -> bool:

    """Return True if the pickle file is a full bundle dict."""
    return (
        isinstance(obj, dict)
        and "model" in obj
        and "scaler" in obj
        and "grade_encoder" in obj
    )


def load_model():
    """
    Load model from disk. Supports two modes automatically:

    Mode 1 — Bundle (student_grade_model.pkl contains everything):
        { model, scaler, grade_encoder, feature_names, model_name }

    Mode 2 — Three separate files:
        student_grade_model.pkl  → the classifier only
        scaler.pkl               → StandardScaler
        grade_encoder.pkl        → LabelEncoder
    """
    global _bundle

    # ── Try loading as a bundle first ────────────────────────
    with open(MODEL_BUNDLE_PATH, "rb") as f:
        obj = pickle.load(f)

    if _is_bundle(obj):
        # ✅ Mode 1: bundle already has everything
        _bundle = obj
        print("[OK] Loaded Mode 1 - full bundle")
        print(f"   Model   : {_bundle['model_name']}")
        print(f"   Features: {_bundle['feature_names']}")

    else:
        # ✅ Mode 2: student_grade_model.pkl is just the classifier
        print("[INFO] Detected separate files - loading scaler & encoder...")

        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        print("   [OK] scaler.pkl loaded")

        with open(ENCODER_PATH, "rb") as f:
            grade_encoder = pickle.load(f)
        print("   [OK] grade_encoder.pkl loaded")

        # Infer model name from class type
        model_name = type(obj).__name__

        # Infer feature names from scaler if available, else use defaults
        if hasattr(scaler, "feature_names_in_"):
            feature_names = list(scaler.feature_names_in_)
        else:
            feature_names = [
                "Gender", "AttendanceRate", "StudyHoursPerWeek",
                "PreviousGrade", "ExtracurricularActivities",
                "ParentalSupport", "FinalGrade",
                "Study Hours", "Attendance (%)", "Online Classes Taken",
            ]

        _bundle = {
            "model":         obj,
            "scaler":        scaler,
            "grade_encoder": grade_encoder,
            "feature_names": feature_names,
            "model_name":    model_name,
        }
        print(f"   Model   : {model_name}")
        print(f"   Features: {feature_names}")

    return _bundle


def get_bundle():
    """Return the loaded bundle; raise if not loaded yet."""
    if _bundle is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _bundle


def _build_dataframe(data: dict) -> pd.DataFrame:
    """
    Convert raw input dict → correctly ordered DataFrame.
    Missing optional features are filled with 0.
    """
    bundle  = get_bundle()
    features = bundle["feature_names"]
    row = {feat: data.get(feat, 0) for feat in features}
    return pd.DataFrame([row])[features]


def predict_single(data: dict) -> dict:
    """
    Predict grade for one student.
    Returns grade label, confidence, and full probability dict.
    """
    bundle     = get_bundle()
    df         = _build_dataframe(data)
    scaled     = bundle["scaler"].transform(df)
    pred_enc   = bundle["model"].predict(scaled)[0]
    proba      = bundle["model"].predict_proba(scaled)[0]
    grade      = bundle["grade_encoder"].inverse_transform([pred_enc])[0]
    confidence = float(proba.max())
    prob_dict  = {
        cls: round(float(p), 4)
        for cls, p in zip(bundle["grade_encoder"].classes_, proba)
    }
    return {
        "predicted_grade":       grade,
        "grade_description":     GRADE_DESCRIPTIONS.get(grade, grade),
        "confidence":            round(confidence, 4),
        "class_probabilities":   prob_dict,
        "model_used":            bundle["model_name"],
    }


def predict_batch(records: list[dict]) -> list[dict]:
    """Predict grades for a list of student records."""
    return [predict_single(r) for r in records]


def get_model_info() -> dict:
    """Return metadata about the loaded model."""
    bundle = get_bundle()
    return {
        "model_name":    bundle["model_name"],
        "feature_names": bundle["feature_names"],
        "grade_classes": list(bundle["grade_encoder"].classes_),
        "grade_scale":   GRADE_DESCRIPTIONS,
    }
