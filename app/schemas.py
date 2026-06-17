from pydantic import BaseModel, Field
from typing import Optional


# ── Request Schemas ───────────────────────────────────────────

class StudentInput(BaseModel):
    """
    Input features for a single student.
    All fields match the column names from the training dataset.
    """
    Gender:                   int   = Field(...,  ge=0, le=1,   description="0=Female, 1=Male")
    AttendanceRate:           float = Field(...,  ge=0, le=100, description="Attendance rate %")
    StudyHoursPerWeek:        float = Field(...,  ge=0, le=168, description="Study hours per week")
    PreviousGrade:            float = Field(...,  ge=0, le=100, description="Previous exam score")
    ExtracurricularActivities:int   = Field(...,  ge=0, le=5,   description="Number of activities")
    ParentalSupport:          int   = Field(...,  ge=0,         description="Parental support (encoded)")
    FinalGrade:               float = Field(...,  ge=0, le=100, description="Numeric final/interim score")
    study_hours_daily:        Optional[float] = Field(None, alias="Study Hours",    ge=0)
    attendance_pct:           Optional[float] = Field(None, alias="Attendance (%)", ge=0, le=100)
    online_classes:           Optional[int]   = Field(None, alias="Online Classes Taken", ge=0, le=1)

    model_config = {"populate_by_name": True}


class BatchInput(BaseModel):
    students: list[StudentInput]


# ── Response Schemas ──────────────────────────────────────────

class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    predicted_grade:     str
    grade_description:   str
    confidence:          float
    class_probabilities: dict[str, float]
    model_used:          str


class BatchPredictionResponse(BaseModel):
    total:       int
    predictions: list[PredictionResponse]


class ModelInfoResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name:    str
    feature_names: list[str]
    grade_classes: list[str]
    grade_scale:   dict[str, str]


class HealthResponse(BaseModel):
    status:  str
    version: str
    model:   str
