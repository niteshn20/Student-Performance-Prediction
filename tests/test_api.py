"""
Unit tests for the Student Performance Prediction API.
Run with:  pytest tests/test_api.py -v
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

# ─────────────────────────────────────────────────────────────
# Mock predict_single and predict_batch directly in app.model
# This completely bypasses the bundle/scaler/encoder chain and
# avoids ALL "list has no attribute max" issues.
# ─────────────────────────────────────────────────────────────

MOCK_SINGLE_RESULT = {
    "predicted_grade":     "A",
    "grade_description":   "Excellent   (80–89)",
    "confidence":          0.80,
    "class_probabilities": {"A": 0.80, "B": 0.05, "C": 0.05, "O": 0.05, "U": 0.05},
    "model_used":          "Gradient Boosting",
}

MOCK_MODEL_INFO = {
    "model_name":    "Gradient Boosting",
    "feature_names": [
        "Gender", "AttendanceRate", "StudyHoursPerWeek",
        "PreviousGrade", "ExtracurricularActivities",
        "ParentalSupport", "FinalGrade",
        "Study Hours", "Attendance (%)", "Online Classes Taken",
    ],
    "grade_classes": ["A", "B", "C", "O", "U"],
    "grade_scale": {
        "O": "Outstanding (≥ 90)",
        "A": "Excellent   (80–89)",
        "B": "Good        (70–79)",
        "C": "Average     (60–69)",
        "U": "Fail        (< 60)",
    },
}

# Patch at module level before importing the app
with patch("app.model.load_model",      return_value=None), \
     patch("app.model.get_model_info",  return_value=MOCK_MODEL_INFO), \
     patch("app.model.predict_single",  return_value=MOCK_SINGLE_RESULT), \
     patch("app.model.predict_batch",   return_value=[MOCK_SINGLE_RESULT]):

    from app.main import app


client = TestClient(app, raise_server_exceptions=False)

VALID_STUDENT = {
    "Gender":                    1,
    "AttendanceRate":            88.0,
    "StudyHoursPerWeek":         20.0,
    "PreviousGrade":             82.0,
    "ExtracurricularActivities": 2,
    "ParentalSupport":           2,
    "FinalGrade":                85.0,
    "Study Hours":               3.5,
    "Attendance (%)":            88.0,
    "Online Classes Taken":      1,
}


# ─────────────────────────────────────────────────────────────
# Fixtures: patch for every test method
# ─────────────────────────────────────────────────────────────
@pytest.fixture(autouse=True)
def mock_model_functions():
    with patch("app.main.load_model",     return_value=None), \
         patch("app.main.get_model_info", return_value=MOCK_MODEL_INFO), \
         patch("app.main.predict_single", return_value=MOCK_SINGLE_RESULT), \
         patch("app.main.predict_batch",  return_value=[MOCK_SINGLE_RESULT]):
        yield


# ─────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────
class TestHealthCheck:
    def test_health_returns_200(self):
        r = client.get("/")
        assert r.status_code == 200

    def test_health_status_ok(self):
        r = client.get("/")
        assert r.json()["status"] == "ok"

    def test_health_has_version(self):
        r = client.get("/")
        assert "version" in r.json()

    def test_health_has_model(self):
        r = client.get("/")
        assert "model" in r.json()


# ─────────────────────────────────────────────────────────────
# Model info
# ─────────────────────────────────────────────────────────────
class TestModelInfo:
    def test_model_info_returns_200(self):
        r = client.get("/model/info")
        assert r.status_code == 200

    def test_model_info_has_feature_names(self):
        r = client.get("/model/info")
        data = r.json()
        assert "feature_names" in data
        assert len(data["feature_names"]) == 10

    def test_model_info_has_grade_classes(self):
        r = client.get("/model/info")
        data = r.json()
        assert "grade_classes" in data
        assert set(data["grade_classes"]) == {"A", "B", "C", "O", "U"}


# ─────────────────────────────────────────────────────────────
# Single prediction
# ─────────────────────────────────────────────────────────────
class TestSinglePredict:
    def test_predict_returns_200(self):
        r = client.post("/predict", json=VALID_STUDENT)
        assert r.status_code == 200

    def test_predict_has_grade(self):
        r = client.post("/predict", json=VALID_STUDENT)
        data = r.json()
        assert "predicted_grade" in data
        assert data["predicted_grade"] in {"O", "A", "B", "C", "U"}

    def test_predict_has_confidence(self):
        r = client.post("/predict", json=VALID_STUDENT)
        data = r.json()
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_has_probabilities(self):
        r = client.post("/predict", json=VALID_STUDENT)
        data = r.json()
        assert "class_probabilities" in data
        assert len(data["class_probabilities"]) == 5

    def test_predict_has_description(self):
        r = client.post("/predict", json=VALID_STUDENT)
        data = r.json()
        assert "grade_description" in data

    def test_predict_missing_required_field(self):
        incomplete = {k: v for k, v in VALID_STUDENT.items() if k != "FinalGrade"}
        r = client.post("/predict", json=incomplete)
        assert r.status_code == 422

    def test_predict_invalid_gender(self):
        bad = {**VALID_STUDENT, "Gender": 5}
        r = client.post("/predict", json=bad)
        assert r.status_code == 422

    def test_predict_invalid_attendance(self):
        bad = {**VALID_STUDENT, "AttendanceRate": 150.0}
        r = client.post("/predict", json=bad)
        assert r.status_code == 422


# ─────────────────────────────────────────────────────────────
# Batch prediction
# ─────────────────────────────────────────────────────────────
class TestBatchPredict:
    def test_batch_returns_200(self):
        with patch("app.main.predict_batch",
                   return_value=[MOCK_SINGLE_RESULT, MOCK_SINGLE_RESULT]):
            payload = {"students": [VALID_STUDENT, VALID_STUDENT]}
            r = client.post("/predict/batch", json=payload)
        assert r.status_code == 200

    def test_batch_total_count(self):
        with patch("app.main.predict_batch",
                   return_value=[MOCK_SINGLE_RESULT] * 3):
            payload = {"students": [VALID_STUDENT] * 3}
            r = client.post("/predict/batch", json=payload)
        assert r.json()["total"] == 3

    def test_batch_predictions_length(self):
        with patch("app.main.predict_batch",
                   return_value=[MOCK_SINGLE_RESULT, MOCK_SINGLE_RESULT]):
            payload = {"students": [VALID_STUDENT, VALID_STUDENT]}
            r = client.post("/predict/batch", json=payload)
        assert len(r.json()["predictions"]) == 2

    def test_batch_single_student(self):
        with patch("app.main.predict_batch",
                   return_value=[MOCK_SINGLE_RESULT]):
            payload = {"students": [VALID_STUDENT]}
            r = client.post("/predict/batch", json=payload)
        assert r.json()["total"] == 1
