from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import APP_NAME, APP_VERSION
from app.model import load_model, get_model_info, predict_single, predict_batch
from app.schemas import (
    StudentInput,
    BatchInput,
    PredictionResponse,
    BatchPredictionResponse,
    ModelInfoResponse,
    HealthResponse,
)


# ── Lifespan: load model on startup ──────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[INFO] Starting up - loading model...")
    load_model()
    yield
    print("[INFO] Shutting down.")


# ── App instance ──────────────────────────────────────────────
app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "Predicts student academic performance grades (O/A/B/C/U) "
        "using a trained Gradient Boosting classifier."
    ),
    lifespan=lifespan,
)

# ── CORS (allow Streamlit and any local frontend) ─────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Check that the API and model are running."""
    info = get_model_info()
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        model=info["model_name"],
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
def model_info():
    """Return metadata about the loaded ML model."""
    return get_model_info()


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentInput):
    """
    Predict the grade for a single student.

    **Grade Scale:**
    - O = Outstanding (≥ 90)
    - A = Excellent   (80–89)
    - B = Good        (70–79)
    - C = Average     (60–69)
    - U = Fail        (< 60)
    """
    try:
        data   = student.model_dump(by_alias=True)
        result = predict_single(data)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch_endpoint(payload: BatchInput):
    """Predict grades for multiple students in one request."""
    try:
        records = [s.model_dump(by_alias=True) for s in payload.students]
        results = predict_batch(records)
        return BatchPredictionResponse(
            total=len(results),
            predictions=[PredictionResponse(**r) for r in results],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
