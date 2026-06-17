import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

API_URL = "http://127.0.0.1:8000"

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'DM Serif Display', serif !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f1b2d 0%, #1a3a5c 100%);
    }
    [data-testid="stSidebar"] * { color: #e8f4fd !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label { color: #a8c8e8 !important; }

    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2d5a8e);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    }
    .metric-card h1 { font-size: 2.8rem !important; margin: 0; color: #fff !important; }
    .metric-card p  { font-size: 0.9rem; color: #a8c8e8; margin: 4px 0 0 0; }

    .grade-badge {
        display: inline-block;
        padding: 8px 28px;
        border-radius: 50px;
        font-size: 2rem;
        font-weight: 700;
        font-family: 'DM Serif Display', serif;
        letter-spacing: 2px;
    }

    .result-box {
        background: linear-gradient(135deg, #0f1b2d, #1a3a5c);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        box-shadow: 0 16px 48px rgba(0,0,0,0.3);
    }

    /* Override Streamlit button */
    .stButton > button {
        background: linear-gradient(135deg, #1e6fbf, #0d4a8a) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 32px !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        width: 100%;
        transition: all 0.2s ease;
        box-shadow: 0 4px 16px rgba(30,111,191,0.4) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(30,111,191,0.6) !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
    }

    /* Main background */
    .main .block-container {
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

GRADE_COLORS = {
    "O": "#00c853",   # green
    "A": "#2979ff",   # blue
    "B": "#ff9100",   # orange
    "C": "#aa00ff",   # purple
    "U": "#d50000",   # red
}
GRADE_EMOJIS = {"O": "🏆", "A": "⭐", "B": "👍", "C": "📘", "U": "⚠️"}


# ── Helpers ───────────────────────────────────────────────────
def api_alive():
    try:
        r = requests.get(f"{API_URL}/", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def call_predict(payload: dict):
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to FastAPI. Run: `uvicorn app.main:app --reload`"
    except Exception as e:
        return None, str(e)


def call_batch(records: list):
    try:
        r = requests.post(f"{API_URL}/predict/batch",
                          json={"students": records}, timeout=30)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to FastAPI. Run: `uvicorn app.main:app --reload`"
    except Exception as e:
        return None, str(e)


def prob_bar_chart(probs: dict):
    grades = ["O", "A", "B", "C", "U"]
    values = [probs.get(g, 0) * 100 for g in grades]
    colors = [GRADE_COLORS[g] for g in grades]
    fig = go.Figure(go.Bar(
        x=grades, y=values,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8f4fd", family="DM Sans"),
        yaxis=dict(title="Probability (%)", range=[0, 110],
                   gridcolor="rgba(255,255,255,0.08)"),
        xaxis=dict(title="Grade"),
        showlegend=False,
        height=300,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎓 Student Predictor")
    st.markdown("---")

    alive = api_alive()
    if alive:
        st.success("🟢 API Online")
        try:
            info = requests.get(f"{API_URL}/model/info", timeout=3).json()
            st.markdown(f"**Model:** `{info['model_name']}`")
            st.markdown(f"**Features:** `{len(info['feature_names'])}`")
        except Exception:
            pass
    else:
        st.error("🔴 API Offline")
        st.caption("Start with:\n```\nuvicorn app.main:app --reload\n```")

    st.markdown("---")
    st.markdown("### 🏅 Grade Scale")
    for g, desc in {
        "O": "Outstanding ≥ 90",
        "A": "Excellent  80–89",
        "B": "Good       70–79",
        "C": "Average    60–69",
        "U": "Fail       < 60",
    }.items():
        color = GRADE_COLORS[g]
        st.markdown(
            f"<span style='color:{color};font-weight:700;font-size:1.1rem'>{g}</span>"
            f" — <span style='font-size:0.9rem'>{desc}</span>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.caption(f"© {datetime.now().year} Student Performance System")


# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════
st.markdown(
    "<h1 style='font-size:2.6rem;margin-bottom:0'>🎓 Student Performance Prediction</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#6b8cae;font-size:1.05rem;margin-top:4px'>"
    "Cloud-based ML system · FastAPI + Streamlit · Gradient Boosting</p>",
    unsafe_allow_html=True,
)
st.markdown("---")


# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📋 Batch Prediction", "📊 Analytics"])


# ──────────────────────────────────────────────────────────────
# TAB 1 — Single Prediction
# ──────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Enter Student Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📚 Academic**")
        final_grade    = st.slider("Final / Interim Score",   0, 100, 82)
        previous_grade = st.slider("Previous Grade",          0, 100, 78)
        study_hours    = st.slider("Study Hours / Week",      0, 60,  20)

    with col2:
        st.markdown("**🏫 Attendance & Activities**")
        attendance_rate = st.slider("Attendance Rate (%)",     0, 100, 88)
        attendance_pct  = st.slider("Attendance Alt (%)",      0, 100, 88)
        study_hrs_daily = st.slider("Study Hours (Daily)",     0, 10,  3)
        extra           = st.slider("Extracurricular Count",   0, 5,   2)
        online          = st.selectbox("Online Classes Taken", [0, 1],
                                       format_func=lambda x: "Yes" if x else "No")

    with col3:
        st.markdown("**👨‍👩‍👦 Background**")
        gender          = st.selectbox("Gender", [1, 0],
                                       format_func=lambda x: "Male" if x else "Female")
        parental_support = st.selectbox(
            "Parental Support",
            [0, 1, 2, 3],
            format_func=lambda x: ["Low", "Medium", "High", "Very High"][x],
        )

    st.markdown("")
    predict_btn = st.button("🔮 Predict Grade", use_container_width=True)

    if predict_btn:
        payload = {
            "Gender":                    gender,
            "AttendanceRate":            float(attendance_rate),
            "StudyHoursPerWeek":         float(study_hours),
            "PreviousGrade":             float(previous_grade),
            "ExtracurricularActivities": extra,
            "ParentalSupport":           parental_support,
            "FinalGrade":                float(final_grade),
            "Study Hours":               float(study_hrs_daily),
            "Attendance (%)":            float(attendance_pct),
            "Online Classes Taken":      online,
        }

        with st.spinner("Predicting..."):
            result, err = call_predict(payload)

        if err:
            st.error(err)
        else:
            grade = result["predicted_grade"]
            color = GRADE_COLORS.get(grade, "#fff")
            emoji = GRADE_EMOJIS.get(grade, "")
            conf  = result["confidence"] * 100

            st.markdown("---")
            r1, r2, r3 = st.columns([1, 1, 1])

            with r1:
                st.markdown(
                    f"""<div class="result-box">
                        <p style="color:#a8c8e8;margin-bottom:8px">Predicted Grade</p>
                        <span class="grade-badge" style="color:{color};
                              background:rgba(255,255,255,0.06)">
                            {emoji} {grade}
                        </span>
                        <p style="color:#e8f4fd;margin-top:12px;font-size:0.95rem">
                            {result['grade_description']}
                        </p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            with r2:
                st.markdown(
                    f"""<div class="metric-card">
                        <p>Confidence</p>
                        <h1>{conf:.1f}%</h1>
                        <p>Model: {result['model_used']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            with r3:
                st.markdown(
                    f"""<div class="metric-card">
                        <p>Input Score</p>
                        <h1>{final_grade}</h1>
                        <p>Attendance: {attendance_rate}%</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("")
            st.markdown("#### 📊 Grade Probability Distribution")
            st.plotly_chart(
                prob_bar_chart(result["class_probabilities"]),
                use_container_width=True,
            )


# ──────────────────────────────────────────────────────────────
# TAB 2 — Batch Prediction
# ──────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### Batch Prediction via CSV Upload")
    st.info(
        "Upload a CSV with columns matching the feature names. "
        "Required: `FinalGrade`, `AttendanceRate`, `StudyHoursPerWeek`, "
        "`PreviousGrade`, `Gender`, `ParentalSupport`, `ExtracurricularActivities`"
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.markdown(f"**Loaded {len(df)} records**")
        st.dataframe(df.head(5), use_container_width=True)

        if st.button("🚀 Run Batch Prediction", use_container_width=True):
            records = df.to_dict(orient="records")

            # Fill required fields with 0 if missing
            required = [
                "Gender", "AttendanceRate", "StudyHoursPerWeek",
                "PreviousGrade", "ExtracurricularActivities",
                "ParentalSupport", "FinalGrade",
                "Study Hours", "Attendance (%)", "Online Classes Taken",
            ]
            for rec in records:
                for field in required:
                    if field not in rec or pd.isna(rec.get(field)):
                        rec[field] = 0

            with st.spinner(f"Predicting {len(records)} students..."):
                result, err = call_batch(records)

            if err:
                st.error(err)
            else:
                preds = result["predictions"]
                df["Predicted Grade"] = [p["predicted_grade"] for p in preds]
                df["Confidence (%)"]  = [round(p["confidence"] * 100, 1) for p in preds]
                df["Description"]     = [p["grade_description"] for p in preds]

                st.success(f"✅ Predicted {result['total']} students")
                st.dataframe(df[["Predicted Grade", "Confidence (%)", "Description"]
                                 + [c for c in df.columns
                                    if c not in ["Predicted Grade","Confidence (%)","Description"]]
                                ].head(20),
                             use_container_width=True)

                # Grade distribution pie
                grade_counts = df["Predicted Grade"].value_counts().reset_index()
                grade_counts.columns = ["Grade", "Count"]
                fig = px.pie(
                    grade_counts, names="Grade", values="Count",
                    color="Grade",
                    color_discrete_map=GRADE_COLORS,
                    title="Predicted Grade Distribution",
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e8f4fd", family="DM Sans"),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Download
                csv_out = df.to_csv(index=False)
                st.download_button(
                    "⬇️ Download Results CSV",
                    data=csv_out,
                    file_name="predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    else:
        st.markdown("#### Or try a quick demo")
        if st.button("🎲 Generate 10 random students & predict"):
            import numpy as np
            rng = np.random.default_rng(42)
            demo = []
            for _ in range(10):
                fg = float(rng.integers(55, 100))
                demo.append({
                    "Gender":                    int(rng.integers(0, 2)),
                    "AttendanceRate":            float(rng.integers(60, 100)),
                    "StudyHoursPerWeek":         float(rng.integers(5, 35)),
                    "PreviousGrade":             float(rng.integers(55, 95)),
                    "ExtracurricularActivities": int(rng.integers(0, 4)),
                    "ParentalSupport":           int(rng.integers(0, 4)),
                    "FinalGrade":                fg,
                    "Study Hours":               float(round(rng.uniform(0, 6), 1)),
                    "Attendance (%)":            float(rng.integers(60, 100)),
                    "Online Classes Taken":      int(rng.integers(0, 2)),
                })

            with st.spinner("Predicting demo students..."):
                result, err = call_batch(demo)

            if err:
                st.error(err)
            else:
                rows = []
                for i, (rec, pred) in enumerate(zip(demo, result["predictions"])):
                    rows.append({
                        "Student":       f"Student {i+1}",
                        "Final Score":   rec["FinalGrade"],
                        "Grade":         pred["predicted_grade"],
                        "Confidence (%)":round(pred["confidence"] * 100, 1),
                        "Description":   pred["grade_description"],
                    })
                demo_df = pd.DataFrame(rows)
                st.dataframe(demo_df, use_container_width=True)


# ──────────────────────────────────────────────────────────────
# TAB 3 — Analytics
# ──────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 📊 Model Analytics & Grade Scale")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Grade Boundary Reference")
        boundaries = {
            "Grade": ["O", "A", "B", "C", "U"],
            "Min Score": [90, 80, 70, 60, 0],
            "Max Score": [100, 89, 79, 69, 59],
            "Label": ["Outstanding","Excellent","Good","Average","Fail"],
        }
        boundary_df = pd.DataFrame(boundaries)
        fig_bar = px.bar(
            boundary_df, x="Grade", y="Max Score",
            color="Grade",
            color_discrete_map=GRADE_COLORS,
            text="Label",
        )
        fig_bar.update_traces(textposition="inside")
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8f4fd", family="DM Sans"),
            showlegend=False,
            yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
            height=350,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.markdown("#### Score → Grade Mapping")
        scores = list(range(50, 101))
        grade_map = []
        for s in scores:
            if   s >= 90: grade_map.append("O")
            elif s >= 80: grade_map.append("A")
            elif s >= 70: grade_map.append("B")
            elif s >= 60: grade_map.append("C")
            else:          grade_map.append("U")

        scatter_df = pd.DataFrame({"Score": scores, "Grade": grade_map})
        fig_scatter = px.scatter(
            scatter_df, x="Score", y="Grade",
            color="Grade",
            color_discrete_map=GRADE_COLORS,
            category_orders={"Grade": ["O", "A", "B", "C", "U"]},
        )
        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8f4fd", family="DM Sans"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
            height=350,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Model Performance (from Colab Training)")
    perf_data = {
        "Model":     ["Logistic Regression", "Random Forest", "Gradient Boosting ✅"],
        "Accuracy":  ["91.00%", "94.00%", "94.00%"],
        "Precision": ["94.58%", "92.21%", "94.00%"],
        "Recall":    ["91.00%", "94.00%", "94.00%"],
        "F1 Score":  ["92.40%", "93.08%", "94.00%"],
        "CV F1":     ["94.91%", "97.90%", "97.22%"],
    }
    perf_df = pd.DataFrame(perf_data)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)
