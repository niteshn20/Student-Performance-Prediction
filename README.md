# 🎓 Cloud-Based Student Performance Prediction System

A production-ready ML system with a full DataOps pipeline, FastAPI backend, and Streamlit dashboards.

---

## 📁 Project Structure

```
student_performance/
│
├── app/
│   ├── __init__.py
│   ├── main.py                      # FastAPI app entry point
│   ├── model.py                     # Model loading & prediction logic
│   ├── schemas.py                   # Pydantic request/response models
│   └── config.py                    # App configuration
│
├── dataops/
│   ├── __init__.py
│   ├── pipeline.py                  # Step 1.3 + 1.4 automated pipeline
│   ├── scheduler.py                 # Runs pipeline every 3 minutes
│   ├── logs/
│   │   └── pipeline.log             # Auto-generated activity log
│   └── pipeline_runs/
│       ├── runs.json                # Structured run history for dashboard
│       ├── latest_clean.csv         # Output of latest preprocessing run
│       └── latest_eda.json          # Output of latest EDA run
│
├── streamlit_app/
│   ├── dashboard.py                 # ML prediction dashboard
│   └── dataops_dashboard.py         # ☁️ DataOps Cloud Dashboard
│
├── saved_models/
│   ├── student_grade_model.pkl      # ← paste your downloaded pickle here
│   ├── scaler.pkl
│   └── grade_encoder.pkl
│
├── tests/
│   └── test_api.py
│
├── student_performance.csv          # ← paste your dataset here
├── requirements.txt
├── .env
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your files
- Place `student_performance.csv` in the **project root**
- Place `student_grade_model.pkl`, `scaler.pkl`, `grade_encoder.pkl` in `saved_models/`

---

## 🚀 Running the Project

Open **4 separate terminals**, all with venv activated:

### Terminal 1 — FastAPI (ML API)
```bash
uvicorn app.main:app --reload --port 8000
```
→ API docs: http://127.0.0.1:8000/docs

### Terminal 2 — ML Prediction Dashboard
```bash
streamlit run streamlit_app/dashboard.py --server.port 8501
```
→ http://localhost:8501

### Terminal 3 — DataOps Scheduler (runs every 3 min)
```bash
python dataops/scheduler.py
```

### Terminal 4 — DataOps Cloud Dashboard
```bash
streamlit run streamlit_app/dataops_dashboard.py --server.port 8502
```
→ http://localhost:8502

### Run Tests
```bash
pytest tests/test_api.py -v
```

---

## 🔗 API Endpoints

| Method | Endpoint          | Description               |
|--------|------------------|---------------------------|
| GET    | `/`              | Health check              |
| GET    | `/model/info`    | Model metadata            |
| POST   | `/predict`       | Predict single student    |
| POST   | `/predict/batch` | Predict multiple students |

---

## 📊 DataOps Pipeline (Step 1.3 + 1.4)

### What runs every 3 minutes:
**Step 1.3 — Preprocessing:**
- Summary statistics display
- Missing value detection & median imputation
- Data type logging
- Outlier clipping
- Categorical encoding (LabelEncoder)
- Feature normalization (StandardScaler)

**Step 1.4 — EDA:**
- Pearson correlation coefficients
- Categorical vs numeric feature analysis
- Binning (Study Hours, Attendance)
- Feature importance (variance proxy)
- Univariate statistics (mean, median, std, skewness, kurtosis)
- Bivariate grade analysis

All activity logged to `dataops/logs/pipeline.log` and displayed on the Cloud Dashboard at http://localhost:8502

---

## 🏆 Grade Scale

| Grade | Meaning     | Score Range |
|-------|-------------|-------------|
| O     | Outstanding | ≥ 90        |
| A     | Excellent   | 80 – 89     |
| B     | Good        | 70 – 79     |
| C     | Average     | 60 – 69     |
| U     | Fail        | < 60        |
"# Student-Performance" 
