from dotenv import load_dotenv
import os

load_dotenv()

APP_NAME    = os.getenv("APP_NAME",    "Student Performance Prediction API")
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
DEBUG       = os.getenv("DEBUG",       "True").lower() == "true"

# ── Pickle file paths ─────────────────────────────────────────
# Mode 1: single bundle file (contains model + scaler + encoder)
MODEL_BUNDLE_PATH = os.getenv("MODEL_BUNDLE_PATH", "saved_models/student_grade_model.pkl")

# Mode 2: three separate files
MODEL_PATH        = os.getenv("MODEL_PATH",   "saved_models/student_grade_model.pkl")
SCALER_PATH       = os.getenv("SCALER_PATH",  "saved_models/scaler.pkl")
ENCODER_PATH      = os.getenv("ENCODER_PATH", "saved_models/grade_encoder.pkl")

GRADE_DESCRIPTIONS = {
    "O": "Outstanding (≥ 90)",
    "A": "Excellent   (80–89)",
    "B": "Good        (70–79)",
    "C": "Average     (60–69)",
    "U": "Fail        (< 60)",
}
