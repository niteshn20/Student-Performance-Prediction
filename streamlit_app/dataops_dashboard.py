"""
streamlit_app/dataops_dashboard.py
────────────────────────────────────
Cloud Dashboard for DataOps Pipeline Monitoring.
Displays:
  • Live pipeline run history (status, duration, timestamps)
  • Preprocessing activity log
  • EDA results (correlations, grade distribution, binning)
  • Raw log file viewer
  • Auto-refresh every 30 seconds

Run with:
    streamlit run streamlit_app/dataops_dashboard.py
"""

import streamlit as st
import json
import os
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
RUNS_FILE  = BASE_DIR / "dataops" / "pipeline_runs" / "runs.json"
LOG_FILE   = BASE_DIR / "dataops" / "logs" / "pipeline.log"
EDA_JSON   = BASE_DIR / "dataops" / "pipeline_runs" / "latest_eda.json"
CLEAN_CSV  = BASE_DIR / "dataops" / "pipeline_runs" / "latest_clean.csv"

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="DataOps Cloud Dashboard",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=DM+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    code, pre, .log-line       { font-family: 'JetBrains Mono', monospace; }

    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0a1628 0%, #0f2744 100%);
    }
    [data-testid="stSidebar"] * { color: #cde4ff !important; }

    .status-success {
        background: #0d3320; color: #00e676;
        border: 1px solid #00e676; border-radius: 8px;
        padding: 4px 14px; font-weight: 600; font-size: 0.85rem;
        display: inline-block;
    }
    .status-failed {
        background: #3a0d0d; color: #ff5252;
        border: 1px solid #ff5252; border-radius: 8px;
        padding: 4px 14px; font-weight: 600; font-size: 0.85rem;
        display: inline-block;
    }
    .status-running {
        background: #1a2e0a; color: #ffeb3b;
        border: 1px solid #ffeb3b; border-radius: 8px;
        padding: 4px 14px; font-weight: 600; font-size: 0.85rem;
        display: inline-block;
    }
    .metric-tile {
        background: linear-gradient(135deg, #0f2744, #1a3a5c);
        border: 1px solid rgba(100,180,255,0.2);
        border-radius: 16px; padding: 20px; text-align: center;
    }
    .metric-tile h2 { color: #64b5f6 !important; font-size: 2.2rem; margin: 0; }
    .metric-tile p  { color: #90caf9; margin: 4px 0 0 0; font-size: 0.9rem; }

    .log-box {
        background: #0d1117; border: 1px solid #30363d;
        border-radius: 10px; padding: 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem; line-height: 1.7;
        max-height: 400px; overflow-y: auto;
        color: #e6edf3;
    }
    .log-success { color: #56d364; }
    .log-error   { color: #f85149; }
    .log-info    { color: #79c0ff; }
    .log-warn    { color: #e3b341; }

    .section-header {
        font-size: 1.1rem; font-weight: 700;
        color: #64b5f6; border-bottom: 2px solid #1a3a5c;
        padding-bottom: 6px; margin: 20px 0 12px 0;
    }
    .run-card {
        background: #0f1e35; border: 1px solid #1e3a5c;
        border-radius: 12px; padding: 14px 18px; margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

GRADE_COLORS = {
    "O": "#00c853", "A": "#2979ff",
    "B": "#ff9100", "C": "#aa00ff", "U": "#d50000"
}


# ── Helpers ───────────────────────────────────────────────────
def load_runs() -> list:
    if not RUNS_FILE.exists():
        return []
    try:
        with open(RUNS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def load_eda() -> dict:
    if not EDA_JSON.exists():
        return {}
    try:
        with open(EDA_JSON, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def load_log_tail(n_lines: int = 120) -> list[str]:
    if not LOG_FILE.exists():
        return ["No log file found. Run the scheduler first."]
    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return [l.rstrip() for l in lines[-n_lines:]]
    except Exception as e:
        return [f"Error reading log: {e}"]


def colorize_log_line(line: str) -> str:
    if "ERROR" in line or "❌" in line or "failed" in line.lower():
        return f'<span class="log-error">{line}</span>'
    elif "✅" in line or "SUCCESS" in line or "complete" in line.lower():
        return f'<span class="log-success">{line}</span>'
    elif "WARNING" in line or "⚠" in line:
        return f'<span class="log-warn">{line}</span>'
    else:
        return f'<span class="log-info">{line}</span>'


def fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y  %H:%M:%S")
    except Exception:
        return iso


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ☁️ DataOps Dashboard")
    st.markdown("---")

    runs = load_runs()
    total   = len(runs)
    success = sum(1 for r in runs if r.get("status") == "success")
    failed  = total - success

    st.markdown(f"**Total Runs:** `{total}`")
    st.markdown(f"**✅ Success:** `{success}`")
    st.markdown(f"**❌ Failed:** `{failed}`")

    if runs:
        last = runs[-1]
        st.markdown("---")
        st.markdown("**Last Run**")
        st.markdown(f"🕐 `{fmt_time(last['timestamp'])}`")
        status_color = "🟢" if last["status"] == "success" else "🔴"
        st.markdown(f"{status_color} `{last['status'].upper()}`")
        st.markdown(f"⚡ `{last['duration_seconds']}s`")

    st.markdown("---")
    auto_refresh = st.checkbox("🔄 Auto-refresh (30s)", value=True)
    if st.button("🔃 Refresh Now"):
        st.rerun()

    st.markdown("---")
    st.markdown("**Pipeline Schedule**")
    st.markdown("⏱ Every **3 minutes**")
    st.markdown("```\npython dataops/scheduler.py\n```")
    st.caption(f"Dashboard loaded: {datetime.now().strftime('%H:%M:%S')}")


# ── Auto-refresh ──────────────────────────────────────────────
if auto_refresh:
    st.markdown(
        '<meta http-equiv="refresh" content="30">',
        unsafe_allow_html=True
    )


# ── Header ────────────────────────────────────────────────────
st.markdown(
    "<h1 style='font-family:DM Sans;font-size:2.2rem;margin-bottom:0'>"
    "☁️ DataOps Cloud Dashboard</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#6b8cae;margin-top:4px'>"
    "Automated Data Pipeline · Runs every 3 minutes · "
    "Preprocessing + EDA Monitoring</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Check if any data exists ──────────────────────────────────
if not runs:
    st.warning(
        "⚠️ No pipeline runs found yet.\n\n"
        "**Start the scheduler in a new terminal:**\n"
        "```\npython dataops/scheduler.py\n```\n\n"
        "Or run a single pipeline execution:\n"
        "```\npython dataops/pipeline.py\n```"
    )
    st.stop()


# ═════════════════════════════════════════════════════════════
# ROW 1 — KPI tiles
# ═════════════════════════════════════════════════════════════
k1, k2, k3, k4, k5 = st.columns(5)

avg_dur  = round(sum(r["duration_seconds"] for r in runs) / len(runs), 2) if runs else 0
last_run = runs[-1] if runs else {}
success_rate = round(success / total * 100, 1) if total else 0

tiles = [
    (str(total),            "Total Pipeline Runs"),
    (str(success),          "✅ Successful Runs"),
    (str(failed),           "❌ Failed Runs"),
    (f"{avg_dur}s",         "Avg Duration"),
    (f"{success_rate}%",    "Success Rate"),
]
for col, (val, label) in zip([k1,k2,k3,k4,k5], tiles):
    col.markdown(
        f'<div class="metric-tile"><h2>{val}</h2><p>{label}</p></div>',
        unsafe_allow_html=True,
    )

st.markdown("")


# ═════════════════════════════════════════════════════════════
# TABS
# ═════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Run History",
    "🔬 Preprocessing Logs",
    "📊 EDA Results",
    "📄 Raw Log File",
])


# ─────────────────────────────────────────────────────────────
# TAB 1 — Run History
# ─────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Pipeline Run History</div>',
                unsafe_allow_html=True)

    col_chart, col_table = st.columns([1, 1])

    with col_chart:
        # Timeline chart — duration per run
        run_labels = [f"#{i+1}" for i in range(len(runs))]
        durations  = [r["duration_seconds"] for r in runs]
        colors_run = ["#00e676" if r["status"]=="success" else "#ff5252" for r in runs]

        fig = go.Figure(go.Bar(
            x=run_labels[-20:],
            y=durations[-20:],
            marker_color=colors_run[-20:],
            text=[f"{d}s" for d in durations[-20:]],
            textposition="outside",
        ))
        fig.update_layout(
            title="Run Duration (last 20 runs)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cde4ff", family="DM Sans"),
            yaxis=dict(title="Seconds", gridcolor="rgba(255,255,255,0.06)"),
            xaxis=dict(title="Run #"),
            height=320,
            margin=dict(l=10,r=10,t=40,b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_chart:
        # Success vs Failed pie
        fig2 = go.Figure(go.Pie(
            labels=["Success", "Failed"],
            values=[success, max(failed, 0)],
            marker_colors=["#00e676", "#ff5252"],
            hole=0.5,
        ))
        fig2.update_layout(
            title="Overall Status",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cde4ff", family="DM Sans"),
            height=320,
            margin=dict(l=10,r=10,t=40,b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Run table
    st.markdown('<div class="section-header">All Runs</div>',
                unsafe_allow_html=True)
    rows = []
    for i, r in enumerate(reversed(runs)):
        status_badge = (
            "✅ SUCCESS" if r["status"] == "success" else "❌ FAILED"
        )
        shape = ""
        if r.get("preprocessing", {}).get("final_shape"):
            s = r["preprocessing"]["final_shape"]
            shape = f"{s.get('rows','?')} × {s.get('cols','?')}"

        rows.append({
            "Run #":       len(runs) - i,
            "Timestamp":   fmt_time(r["timestamp"]),
            "Status":      status_badge,
            "Duration (s)":r["duration_seconds"],
            "Clean Shape": shape,
            "Error":       r.get("error") or "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────
# TAB 2 — Preprocessing Logs
# ─────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Latest Preprocessing Run Details</div>',
                unsafe_allow_html=True)

    last_success = next(
        (r for r in reversed(runs) if r["status"] == "success"), None
    )

    if not last_success:
        st.warning("No successful runs yet.")
    else:
        pp = last_success.get("preprocessing", {})
        ts = fmt_time(last_success["timestamp"])
        st.markdown(f"**Run timestamp:** `{ts}`  |  "
                    f"**Duration:** `{last_success['duration_seconds']}s`")

        c1, c2 = st.columns(2)

        with c1:
            # Missing values
            st.markdown("**🔍 Missing Values Detected**")
            missing = pp.get("missing_values", {})
            if missing:
                mv_df = pd.DataFrame([
                    {"Column": col, "Missing Count": v["count"], "Missing %": v["pct"]}
                    for col, v in missing.items()
                ])
                st.dataframe(mv_df, use_container_width=True, hide_index=True)
            else:
                st.success("No missing values found.")

            # Encoding
            st.markdown("**🏷️ Categorical Encoding**")
            enc = pp.get("encoding", {})
            if enc:
                for col, classes in enc.items():
                    mapping = {cls: i for i, cls in enumerate(classes)}
                    st.markdown(f"`{col}`: {mapping}")
            else:
                st.info("No encoding performed.")

        with c2:
            # Imputation
            st.markdown("**🩹 Imputed Values (Median)**")
            imp = pp.get("imputation", {})
            if imp:
                imp_df = pd.DataFrame([
                    {"Column": col, "Imputed Count": v["imputed"], "Median Used": v["median"]}
                    for col, v in imp.items()
                ])
                st.dataframe(imp_df, use_container_width=True, hide_index=True)
            else:
                st.success("No imputation needed.")

            # Normalization
            st.markdown("**📐 Normalization (StandardScaler)**")
            norm = pp.get("normalization", {})
            if norm:
                norm_df = pd.DataFrame([
                    {"Feature": col, "Mean": v["mean"], "Std Dev": v["std"]}
                    for col, v in norm.items()
                ])
                st.dataframe(norm_df, use_container_width=True, hide_index=True)

        # Final shape
        shape = pp.get("final_shape", {})
        if shape:
            st.success(
                f"✅ Clean dataset: **{shape.get('rows','?')} rows** × "
                f"**{shape.get('cols','?')} columns**"
            )

        # Data types
        st.markdown("**🗂️ Data Types**")
        dtypes = pp.get("data_types", {})
        if dtypes:
            dt_df = pd.DataFrame([
                {"Column": col, "Type": dtype}
                for col, dtype in dtypes.items()
            ])
            st.dataframe(dt_df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────
# TAB 3 — EDA Results
# ─────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Exploratory Data Analysis Results</div>',
                unsafe_allow_html=True)

    eda = load_eda()
    if not eda:
        st.warning("No EDA results yet. Run the pipeline first.")
    else:
        row1_left, row1_right = st.columns(2)

        # ── Grade distribution ────────────────────────────────
        with row1_left:
            st.markdown("**📊 Grade Distribution**")
            grade_dist = eda.get("grade_distribution", {})
            if grade_dist:
                grade_order = ["O", "A", "B", "C", "U"]
                grades  = [g for g in grade_order if g in grade_dist]
                counts  = [grade_dist[g] for g in grades]
                colors  = [GRADE_COLORS.get(g, "#fff") for g in grades]
                fig = go.Figure(go.Bar(
                    x=grades, y=counts,
                    marker_color=colors,
                    text=counts, textposition="outside",
                ))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cde4ff", family="DM Sans"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
                    height=300, margin=dict(l=10,r=10,t=10,b=10),
                )
                st.plotly_chart(fig, use_container_width=True)

        # ── Study hours by grade ──────────────────────────────
        with row1_right:
            st.markdown("**📚 Avg Study Hours by Grade**")
            study_grade = eda.get("study_hours_by_grade", {})
            if study_grade:
                grade_order = ["O", "A", "B", "C", "U"]
                grades  = [g for g in grade_order if g in study_grade]
                hrs     = [study_grade[g] for g in grades]
                colors  = [GRADE_COLORS.get(g, "#fff") for g in grades]
                fig2 = go.Figure(go.Bar(
                    x=grades, y=hrs,
                    marker_color=colors,
                    text=[f"{h:.1f}h" for h in hrs],
                    textposition="outside",
                ))
                fig2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cde4ff", family="DM Sans"),
                    yaxis=dict(title="Hours/week", gridcolor="rgba(255,255,255,0.06)"),
                    height=300, margin=dict(l=10,r=10,t=10,b=10),
                )
                st.plotly_chart(fig2, use_container_width=True)

        # ── Correlation with target ───────────────────────────
        st.markdown("**🔗 Top Feature Correlations with FinalGrade**")
        top_corr = eda.get("top_correlations_with_target", {})
        if top_corr:
            corr_df = pd.DataFrame([
                {"Feature": k, "Correlation (|r|)": round(abs(float(v)), 4)}
                for k, v in top_corr.items()
            ]).sort_values("Correlation (|r|)", ascending=False)

            fig3 = go.Figure(go.Bar(
                x=corr_df["Correlation (|r|)"],
                y=corr_df["Feature"],
                orientation="h",
                marker_color="#42a5f5",
                text=corr_df["Correlation (|r|)"].round(3),
                textposition="outside",
            ))
            fig3.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#cde4ff", family="DM Sans"),
                xaxis=dict(title="|r|", range=[0, 1.1],
                           gridcolor="rgba(255,255,255,0.06)"),
                height=300, margin=dict(l=10,r=10,t=10,b=10),
            )
            st.plotly_chart(fig3, use_container_width=True)

        row2_left, row2_right = st.columns(2)

        # ── Binning ───────────────────────────────────────────
        with row2_left:
            st.markdown("**🗂️ Binning — Study Hours**")
            binning = eda.get("binning", {})
            sh_bins = binning.get("StudyHoursPerWeek", {})
            if sh_bins:
                bin_df = pd.DataFrame([
                    {"Bin": k, "Count": v} for k, v in sh_bins.items()
                ])
                fig4 = px.pie(
                    bin_df, names="Bin", values="Count",
                    color_discrete_sequence=["#42a5f5","#66bb6a","#ffa726","#ab47bc"],
                )
                fig4.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cde4ff"),
                    height=300, margin=dict(l=10,r=10,t=10,b=10),
                )
                st.plotly_chart(fig4, use_container_width=True)

        with row2_right:
            st.markdown("**🗂️ Binning — Attendance Rate**")
            at_bins = binning.get("AttendanceRate", {})
            if at_bins:
                bin_df2 = pd.DataFrame([
                    {"Bin": k, "Count": v} for k, v in at_bins.items()
                ])
                fig5 = px.pie(
                    bin_df2, names="Bin", values="Count",
                    color_discrete_sequence=["#ef5350","#ff9100","#ffee58","#66bb6a"],
                )
                fig5.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cde4ff"),
                    height=300, margin=dict(l=10,r=10,t=10,b=10),
                )
                st.plotly_chart(fig5, use_container_width=True)

        # ── Univariate stats table ────────────────────────────
        st.markdown("**📈 Univariate Statistics**")
        univ = eda.get("univariate_stats", {})
        if univ:
            univ_df = pd.DataFrame(univ).T.reset_index()
            univ_df.rename(columns={"index": "Feature"}, inplace=True)
            st.dataframe(univ_df, use_container_width=True, hide_index=True)

        # ── Feature importance ────────────────────────────────
        st.markdown("**⭐ Feature Importance (Variance Proxy)**")
        fi = eda.get("feature_importance_variance", {})
        if fi:
            fi_df = pd.DataFrame([
                {"Feature": k, "Variance": round(float(v), 4)}
                for k, v in fi.items()
            ]).sort_values("Variance", ascending=True)

            fig6 = go.Figure(go.Bar(
                x=fi_df["Variance"],
                y=fi_df["Feature"],
                orientation="h",
                marker_color="#ab47bc",
            ))
            fig6.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#cde4ff", family="DM Sans"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
                height=350, margin=dict(l=10,r=10,t=10,b=10),
            )
            st.plotly_chart(fig6, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# TAB 4 — Raw Log File
# ─────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Live Pipeline Log File</div>',
                unsafe_allow_html=True)

    n_lines = st.slider("Lines to display", 30, 300, 100, step=10)
    lines   = load_log_tail(n_lines)

    colored = "<br>".join(colorize_log_line(l) for l in lines)
    st.markdown(
        f'<div class="log-box">{colored}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    if LOG_FILE.exists():
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            raw_log = f.read()
        st.download_button(
            "⬇️ Download Full Log",
            data=raw_log,
            file_name="pipeline.log",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.info("Log file not yet created. Start the scheduler to generate logs.")
