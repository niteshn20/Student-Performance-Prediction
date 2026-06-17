"""
dataops/pipeline.py
───────────────────
Automated Data Pipeline — runs every 3 minutes via scheduler.
Covers:
  Step 1.3 — Data Preprocessing
  Step 1.4 — Exploratory Data Analysis (EDA)

All activity is logged to:
  dataops/logs/pipeline.log          ← plain-text rotating log
  dataops/pipeline_runs/runs.json    ← structured JSON for dashboard
"""

import os
import json
import time
import logging
import traceback
import hashlib
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_PATH     = BASE_DIR / "student_performance.csv"
LOG_DIR       = BASE_DIR / "dataops" / "logs"
RUNS_DIR      = BASE_DIR / "dataops" / "pipeline_runs"
LOG_FILE      = LOG_DIR  / "pipeline.log"
RUNS_FILE     = RUNS_DIR / "runs.json"
CLEAN_CSV     = RUNS_DIR / "latest_clean.csv"
EDA_JSON      = RUNS_DIR / "latest_eda.json"

LOG_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# ── Logger ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("DataPipeline")


# ═════════════════════════════════════════════════════════════
# STEP 1.3 — DATA PREPROCESSING
# ═════════════════════════════════════════════════════════════

def run_preprocessing(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Perform all preprocessing steps and return cleaned df + report.
    Covers:
      • Summary statistics
      • Missing value detection & imputation
      • Data type display
      • Outlier clipping
      • Encoding categoricals
      • Normalization (StandardScaler on numeric cols)
    """
    log.info("━━━ STEP 1.3: DATA PREPROCESSING ━━━━━━━━━━━━━━━━━━━━")
    report = {}
    df = df_raw.copy()

    # ── Summary statistics ────────────────────────────────────
    log.info("► Summary statistics")
    stats = df.describe(include="all").round(4).to_dict()
    report["summary_stats"] = {
        col: {k: str(v) for k, v in vals.items()}
        for col, vals in stats.items()
    }
    log.info(f"  Rows: {len(df)} | Columns: {len(df.columns)}")

    # ── Data types ────────────────────────────────────────────
    log.info("► Data types")
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    report["data_types"] = dtypes
    for col, dtype in dtypes.items():
        log.info(f"  {col:<40} {dtype}")

    # ── Missing values ────────────────────────────────────────
    log.info("► Checking for missing values")
    missing       = df.isnull().sum()
    missing_pct   = (missing / len(df) * 100).round(2)
    missing_report = {
        col: {"count": int(missing[col]), "pct": float(missing_pct[col])}
        for col in df.columns if missing[col] > 0
    }
    report["missing_values"] = missing_report
    if missing_report:
        for col, info in missing_report.items():
            log.info(f"  {col}: {info['count']} missing ({info['pct']}%)")
    else:
        log.info("  No missing values found.")

    # ── Drop non-predictive columns ───────────────────────────
    DROP_COLS = ["StudentID", "Name"]
    dropped = [c for c in DROP_COLS if c in df.columns]
    df.drop(columns=dropped, inplace=True)
    if dropped:
        log.info(f"► Dropped columns: {dropped}")

    # ── Clip outliers ─────────────────────────────────────────
    log.info("► Clipping outliers")
    clip_rules = {
        "AttendanceRate":    (0, 100),
        "Attendance (%)":    (0, 100),
        "StudyHoursPerWeek": (0, 168),
        "Study Hours":       (0, 24),
        "FinalGrade":        (0, 100),
        "PreviousGrade":     (0, 100),
    }
    clip_report = {}
    for col, (lo, hi) in clip_rules.items():
        if col in df.columns:
            before = df[col].describe().to_dict()
            df[col] = df[col].clip(lower=lo, upper=hi)
            after  = df[col].describe().to_dict()
            clip_report[col] = {"min": lo, "max": hi}
            log.info(f"  {col}: clipped to [{lo}, {hi}]")
    report["outlier_clipping"] = clip_report

    # ── Encode boolean ────────────────────────────────────────
    if "Online Classes Taken" in df.columns:
        df["Online Classes Taken"] = df["Online Classes Taken"].map(
            {True: 1, False: 0, "True": 1, "False": 0}
        )
        log.info("► Encoded 'Online Classes Taken' → 0/1")

    # ── Encode categoricals ───────────────────────────────────
    log.info("► Encoding categorical columns")
    cat_cols     = ["Gender", "ParentalSupport"]
    encode_report = {}
    for col in cat_cols:
        if col in df.columns:
            df[col].fillna(df[col].mode()[0], inplace=True)
            enc = LabelEncoder()
            df[col] = enc.fit_transform(df[col].astype(str))
            classes = list(enc.classes_)
            encode_report[col] = classes
            log.info(f"  {col}: {classes} → {list(range(len(classes)))}")
    report["encoding"] = encode_report

    # ── Impute numeric nulls with median ─────────────────────
    log.info("► Imputing missing numeric values with median")
    num_cols      = df.select_dtypes(include=[np.number]).columns.tolist()
    impute_report = {}
    for col in num_cols:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            impute_report[col] = {"imputed": int(n_missing), "median": round(float(median_val), 4)}
            log.info(f"  {col}: imputed {n_missing} values with median={median_val:.4f}")
    report["imputation"] = impute_report

    # ── Build target grade ────────────────────────────────────
    if "FinalGrade" in df.columns:
        def score_to_grade(s):
            if   s >= 90: return "O"
            elif s >= 80: return "A"
            elif s >= 70: return "B"
            elif s >= 60: return "C"
            else:         return "U"
        df["Grade"] = df["FinalGrade"].apply(score_to_grade)
        log.info("► Created 'Grade' column from FinalGrade")

    # ── Normalization (StandardScaler) ────────────────────────
    log.info("► Normalizing numeric features (StandardScaler)")
    scale_cols = [c for c in num_cols if c in df.columns and c != "FinalGrade"]
    if scale_cols:
        scaler    = StandardScaler()
        scaled    = scaler.fit_transform(df[scale_cols])
        scaled_df = pd.DataFrame(scaled, columns=scale_cols, index=df.index)
        norm_report = {}
        for col in scale_cols:
            norm_report[col] = {
                "mean":  round(float(scaler.mean_[scale_cols.index(col)]), 4),
                "std":   round(float(scaler.scale_[scale_cols.index(col)]), 4),
            }
            log.info(f"  {col}: mean={norm_report[col]['mean']}, std={norm_report[col]['std']}")
        report["normalization"] = norm_report

    log.info(f"✅ Preprocessing complete. Clean shape: {df.shape}")
    report["final_shape"] = {"rows": len(df), "cols": len(df.columns)}

    # Save cleaned CSV
    df.to_csv(CLEAN_CSV, index=False)
    log.info(f"► Saved clean data → {CLEAN_CSV}")

    return df, report


# ═════════════════════════════════════════════════════════════
# STEP 1.4 — EXPLORATORY DATA ANALYSIS
# ═════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame) -> dict:
    """
    Full EDA covering:
      • Correlation coefficients
      • Numeric–categorical correlations
      • Binning
      • Feature importance (variance-based proxy)
      • Univariate stats
      • Bivariate grade analysis
    """
    log.info("━━━ STEP 1.4: EXPLORATORY DATA ANALYSIS ━━━━━━━━━━━━")
    eda = {}

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # ── Correlation matrix ────────────────────────────────────
    log.info("► Correlation coefficients (Pearson)")
    corr_matrix = df[num_cols].corr().round(4)
    eda["correlation_matrix"] = corr_matrix.to_dict()
    # Log top 5 correlations with FinalGrade
    if "FinalGrade" in corr_matrix:
        top_corr = (
            corr_matrix["FinalGrade"]
            .drop("FinalGrade")
            .abs()
            .sort_values(ascending=False)
            .head(5)
        )
        log.info("  Top correlations with FinalGrade:")
        for feat, val in top_corr.items():
            log.info(f"    {feat:<40} r = {val:.4f}")
        eda["top_correlations_with_target"] = top_corr.to_dict()

    # ── Categorical vs target ─────────────────────────────────
    log.info("► Categorical feature analysis vs Grade")
    cat_analysis = {}
    if "Grade" in df.columns:
        for col in ["Gender", "ParentalSupport", "Online Classes Taken"]:
            if col in df.columns:
                group = df.groupby(col)["FinalGrade"].agg(["mean","std","count"]).round(4)
                cat_analysis[col] = group.to_dict()
                log.info(f"  {col} vs FinalGrade mean: {group['mean'].to_dict()}")
    eda["categorical_vs_target"] = cat_analysis

    # ── Binning ───────────────────────────────────────────────
    log.info("► Binning: StudyHoursPerWeek into Low/Medium/High/Very High")
    bin_report = {}
    if "StudyHoursPerWeek" in df.columns:
        bins   = [0, 10, 20, 30, df["StudyHoursPerWeek"].max() + 1]
        labels = ["Low (0-10)", "Medium (10-20)", "High (20-30)", "Very High (30+)"]
        df["StudyHours_Bin"] = pd.cut(
            df["StudyHoursPerWeek"], bins=bins, labels=labels, right=False
        )
        bin_counts = df["StudyHours_Bin"].value_counts().to_dict()
        bin_report["StudyHoursPerWeek"] = {str(k): int(v) for k, v in bin_counts.items()}
        log.info(f"  Bins: {bin_report['StudyHoursPerWeek']}")

    if "AttendanceRate" in df.columns:
        bins   = [0, 75, 85, 95, 101]
        labels = ["Poor (<75%)", "Average (75-85%)", "Good (85-95%)", "Excellent (95%+)"]
        df["Attendance_Bin"] = pd.cut(
            df["AttendanceRate"], bins=bins, labels=labels, right=False
        )
        bin_counts = df["Attendance_Bin"].value_counts().to_dict()
        bin_report["AttendanceRate"] = {str(k): int(v) for k, v in bin_counts.items()}
        log.info(f"  Attendance Bins: {bin_report['AttendanceRate']}")
    eda["binning"] = bin_report

    # ── Feature importance (variance proxy) ───────────────────
    log.info("► Feature importance (variance-based proxy)")
    variances = df[num_cols].var().sort_values(ascending=False).round(4)
    eda["feature_importance_variance"] = variances.to_dict()
    for feat, var in variances.head(5).items():
        log.info(f"  {feat:<40} variance = {var:.4f}")

    # ── Univariate stats ──────────────────────────────────────
    log.info("► Univariate analysis")
    univariate = {}
    for col in num_cols[:8]:  # top 8 numeric columns
        univariate[col] = {
            "mean":     round(float(df[col].mean()), 4),
            "median":   round(float(df[col].median()), 4),
            "std":      round(float(df[col].std()), 4),
            "skewness": round(float(df[col].skew()), 4),
            "kurtosis": round(float(df[col].kurt()), 4),
            "min":      round(float(df[col].min()), 4),
            "max":      round(float(df[col].max()), 4),
        }
    eda["univariate_stats"] = univariate
    log.info(f"  Computed stats for {len(univariate)} features")

    # ── Bivariate: grade distribution ────────────────────────
    log.info("► Bivariate analysis — Grade distribution")
    if "Grade" in df.columns:
        grade_dist  = df["Grade"].value_counts().to_dict()
        grade_means = df.groupby("Grade")["FinalGrade"].mean().round(2).to_dict()
        eda["grade_distribution"]   = {str(k): int(v) for k, v in grade_dist.items()}
        eda["grade_mean_scores"]    = {str(k): float(v) for k, v in grade_means.items()}
        log.info(f"  Grade dist: {grade_dist}")

    # ── Grade vs study hours ──────────────────────────────────
    if "Grade" in df.columns and "StudyHoursPerWeek" in df.columns:
        study_by_grade = df.groupby("Grade")["StudyHoursPerWeek"].mean().round(2).to_dict()
        eda["study_hours_by_grade"] = {str(k): float(v) for k, v in study_by_grade.items()}
        log.info(f"  Avg study hours by grade: {study_by_grade}")

    log.info("✅ EDA complete.")

    # Save EDA report
    with open(EDA_JSON, "w") as f:
        json.dump(eda, f, indent=2, default=str)
    log.info(f"► Saved EDA report → {EDA_JSON}")

    return eda


# ═════════════════════════════════════════════════════════════
# RUN RECORD — written after every pipeline execution
# ═════════════════════════════════════════════════════════════

def save_run_record(run_id: str, status: str, duration: float,
                    preprocess_report: dict, eda_report: dict,
                    error: str = None):
    """Append a structured run record to runs.json for the dashboard."""
    record = {
        "run_id":            run_id,
        "timestamp":         datetime.now().isoformat(),
        "status":            status,           # "success" | "failed"
        "duration_seconds":  round(duration, 2),
        "error":             error,
        "preprocessing":     preprocess_report,
        "eda_summary": {
            "top_correlations":   eda_report.get("top_correlations_with_target", {}),
            "grade_distribution": eda_report.get("grade_distribution", {}),
            "study_by_grade":     eda_report.get("study_hours_by_grade", {}),
            "univariate_count":   len(eda_report.get("univariate_stats", {})),
            "binning":            eda_report.get("binning", {}),
        } if eda_report else {},
    }

    # Load existing runs
    runs = []
    if RUNS_FILE.exists():
        try:
            with open(RUNS_FILE, "r") as f:
                runs = json.load(f)
        except Exception:
            runs = []

    runs.append(record)

    # Keep only last 50 runs
    if len(runs) > 50:
        runs = runs[-50:]

    with open(RUNS_FILE, "w") as f:
        json.dump(runs, f, indent=2, default=str)

    log.info(f"► Run record saved (total runs stored: {len(runs)})")


# ═════════════════════════════════════════════════════════════
# MAIN PIPELINE ENTRY POINT
# ═════════════════════════════════════════════════════════════

def run_pipeline():
    """Execute the full data pipeline (preprocessing + EDA)."""
    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + hashlib.md5(
        str(time.time()).encode()
    ).hexdigest()[:6]
    start   = time.time()

    log.info("=" * 60)
    log.info(f"🚀 PIPELINE RUN STARTED  |  run_id={run_id}")
    log.info(f"   Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"   Data file : {DATA_PATH}")
    log.info("=" * 60)

    preprocess_report = {}
    eda_report        = {}
    status            = "success"
    error_msg         = None

    try:
        # ── Load raw data ─────────────────────────────────────
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

        df_raw = pd.read_csv(DATA_PATH)
        log.info(f"► Raw data loaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} cols")

        # ── Step 1.3 — Preprocessing ──────────────────────────
        df_clean, preprocess_report = run_preprocessing(df_raw)

        # ── Step 1.4 — EDA ────────────────────────────────────
        eda_report = run_eda(df_clean)

    except Exception as e:
        status    = "failed"
        error_msg = str(e)
        log.error(f"❌ Pipeline failed: {error_msg}")
        log.error(traceback.format_exc())

    finally:
        duration = time.time() - start
        log.info("=" * 60)
        log.info(f"🏁 PIPELINE RUN FINISHED  |  status={status}  |  duration={duration:.2f}s")
        log.info("=" * 60)
        save_run_record(run_id, status, duration,
                        preprocess_report, eda_report, error_msg)

    return status


if __name__ == "__main__":
    run_pipeline()
