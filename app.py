
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ───────────────────────────────────────────────
# Page configuration
# ───────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Traffic Management",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ───────────────────────────────────────────────
# Custom CSS
# ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Main background ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* ── Hide sidebar toggle ── */
    [data-testid="stSidebar"] { display: none; }
    button[kind="header"] { display: none; }

    /* ── Input section card ── */
    .input-section {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 20px;
        padding: 30px 36px;
        backdrop-filter: blur(12px);
        margin-bottom: 24px;
    }
    .input-section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* ── Result banners ── */
    .result-needed {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        color: white;
        padding: 32px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 8px 40px rgba(255,65,108,0.35);
        animation: pulse 2s infinite;
    }
    .result-needed h2 { margin: 0; font-size: 1.8rem; }
    .result-needed p  { margin: 8px 0 0; font-size: 1rem; opacity: 0.9; }

    .result-medium {
        background: linear-gradient(135deg, #f7971e 0%, #ffd200 100%);
        color: #1a1a2e;
        padding: 32px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 8px 40px rgba(255,193,7,0.30);
        animation: pulse-medium 2.5s infinite;
    }
    .result-medium h2 { margin: 0; font-size: 1.8rem; }
    .result-medium p  { margin: 8px 0 0; font-size: 1rem; opacity: 0.85; }

    @keyframes pulse-medium {
        0%   { box-shadow: 0 0 0 0 rgba(255,193,7,0.35); }
        70%  { box-shadow: 0 0 0 12px rgba(255,193,7,0); }
        100% { box-shadow: 0 0 0 0 rgba(255,193,7,0); }
    }

    .result-not-needed {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 32px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 8px 40px rgba(56,239,125,0.30);
    }
    .result-not-needed h2 { margin: 0; font-size: 1.8rem; }
    .result-not-needed p  { margin: 8px 0 0; font-size: 1rem; opacity: 0.9; }

    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 rgba(255,65,108,0.4); }
        70%  { box-shadow: 0 0 0 14px rgba(255,65,108,0); }
        100% { box-shadow: 0 0 0 0 rgba(255,65,108,0); }
    }

    /* ── Recommendation cards ── */
    .rec-card {
        background: rgba(255,255,255,0.05);
        border-left: 4px solid #3a7bd5;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        color: #e2e8f0;
        font-size: 0.95rem;
        transition: background 0.2s;
    }
    .rec-card:hover { background: rgba(255,255,255,0.08); }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.35rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 2px solid rgba(58,123,213,0.4);
    }

    /* ── Hide default footer ── */
    footer { visibility: hidden; }

    /* ── Input label styling ── */
    .stNumberInput label, .stSelectbox label {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }

    /* ── Predict button ── */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #3a7bd5 0%, #00d2ff 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 14px 48px !important;
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px;
        transition: transform 0.2s, box-shadow 0.2s !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 24px rgba(58,123,213,0.4) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ───────────────────────────────────────────────
# Load model artefacts (cached)
# ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler


@st.cache_data
def load_dataset():
    return pd.read_csv("traffic_dataset.csv")


try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Could not load model files: {e}")

FEATURE_NAMES = [
    "vehicle_count",
    "average_speed",
    "lane_occupancy",
    "flow_rate",
    "time_of_day_evening",
    "time_of_day_morning",
    "time_of_day_night",
]


# ───────────────────────────────────────────────
# Prediction helper
# ───────────────────────────────────────────────
def run_prediction(vehicle_count, average_speed, lane_occupancy, flow_rate,
                   time_evening, time_morning, time_night):
    input_df = pd.DataFrame(
        {
            "vehicle_count": [vehicle_count],
            "average_speed": [average_speed],
            "lane_occupancy": [lane_occupancy],
            "flow_rate": [flow_rate],
            "time_of_day_evening": [time_evening],
            "time_of_day_morning": [time_morning],
            "time_of_day_night": [time_night],
        },
        columns=FEATURE_NAMES,
    )
    X_scaled = scaler.transform(input_df)
    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]
    return pred, proba


def get_recommendations(traffic_level, congestion, vc, avg_spd, lo, fr, t_eve, t_mor, t_nig):
    recs = []
    if traffic_level == "high":
        recs.append("🚨 High congestion detected — activate smart traffic management immediately.")
        if vc > 90:
            recs.append("🚥 Optimize signal timing at intersections to improve traffic flow.")
        if avg_spd < 20:
            recs.append("🐢 Investigate causes of congestion and deploy incident management.")
        if lo > 60:
            recs.append("🛣️ Consider dynamic lane usage or reversible lanes during peak hours.")
        if fr > 1200:
            recs.append("🔀 Implement traffic diversion strategies to distribute load across routes.")
        if t_eve == 1:
            recs.append("🌆 Adjust signal control for evening peak commuter flow and events.")
        elif t_mor == 1:
            recs.append("🌅 Prioritize inbound traffic and public transport for morning peak.")
        elif t_nig == 1:
            recs.append("🌙 Monitor late-night disruptions and adapt signals for lower volume.")
    elif traffic_level == "medium":
        recs.append("⚡ Moderate congestion detected — monitor traffic closely.")
        if vc > 70:
            recs.append("🚥 Consider adjusting signal timing to prevent further buildup.")
        if avg_spd < 30:
            recs.append("🐢 Speed is below average — watch for developing congestion.")
        if lo > 50:
            recs.append("🛣️ Lane occupancy is elevated — prepare dynamic lane strategies.")
        if fr > 1000:
            recs.append("🔀 Flow rate is high — consider preemptive diversion routes.")
        if t_eve == 1:
            recs.append("🌆 Evening peak approaching — enable adaptive signal control.")
        elif t_mor == 1:
            recs.append("🌅 Morning rush detected — prioritize public transport lanes.")
        elif t_nig == 1:
            recs.append("🌙 Night period — maintain monitoring for unexpected events.")
        if len(recs) == 1:
            recs.append("📡 Enable proactive monitoring and prepare contingency plans.")
    else:
        recs.append("✅ Traffic conditions are normal. Continue standard monitoring.")
        recs.append("📡 All parameters within acceptable range — no action required.")
    return recs


# ───────────────────────────────────────────────
# Header
# ───────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding: 16px 0 8px 0;">
        <h1 style="color:#e2e8f0; font-size:2.6rem; margin-bottom:0;">
            🚦 Smart Traffic Management System
        </h1>
        <p style="color:#94a3b8; font-size:1.05rem; margin-top:6px;">
            AI-powered traffic prediction &amp; intelligent recommendations
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ───────────────────────────────────────────────
# INPUT SECTION — Main page with number inputs
# ───────────────────────────────────────────────
st.markdown(
    '<div class="input-section"><div class="input-section-title">📝 Enter Traffic Parameters</div>',
    unsafe_allow_html=True,
)

# Row 1: four numeric inputs
c1, c2, c3, c4 = st.columns(4)

with c1:
    vehicle_count = st.number_input(
        "🚗 Vehicle Count",
        min_value=0, max_value=200, value=55, step=1,
        help="Number of vehicles detected in the area",
    )
with c2:
    average_speed = st.number_input(
        "⚡ Average Speed (km/h)",
        min_value=0.0, max_value=150.0, value=40.0, step=0.5, format="%.1f",
        help="Mean speed of vehicles",
    )
with c3:
    lane_occupancy = st.number_input(
        "📏 Lane Occupancy (%)",
        min_value=0.0, max_value=100.0, value=50.0, step=0.5, format="%.1f",
        help="Percentage of lane occupied by vehicles",
    )
with c4:
    flow_rate = st.number_input(
        "🔄 Flow Rate (veh/unit time)",
        min_value=0, max_value=3000, value=1000, step=10,
        help="Number of vehicles passing per unit time",
    )

# Row 2: time of day + predict button + congestion index
c5, c6, c7 = st.columns([1.5, 1, 1.5])

with c5:
    time_of_day = st.selectbox(
        "🕐 Time of Day",
        ["morning", "afternoon", "evening", "night"],
        index=2,
    )

time_evening = 1 if time_of_day == "evening" else 0
time_morning = 1 if time_of_day == "morning" else 0
time_night = 1 if time_of_day == "night" else 0

with c6:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    predict_btn = st.button("🔍  Predict Now", use_container_width=True, type="primary")  # noqa

with c7:
    # Quick congestion index
    congestion_score = (
        min(vehicle_count / 100, 1) * 0.3
        + max(1 - average_speed / 60, 0) * 0.25
        + min(lane_occupancy / 100, 1) * 0.25
        + min(flow_rate / 1500, 1) * 0.2
    ) * 100
    if congestion_score >= 70:
        score_color = "#ff416c"
        traffic_label = "🔴 High Traffic"
    elif congestion_score >= 60:
        score_color = "#ffc107"
        traffic_label = "🟡 Medium Traffic"
    else:
        score_color = "#38ef7d"
        traffic_label = "🟢 Low Traffic"

    st.markdown(
        f"""
        <div style="text-align:center; padding:8px 0;">
            <span style="color:#94a3b8; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;">
                Congestion Index
            </span><br>
            <span style="font-size:2rem; font-weight:800; color:{score_color};">
                {congestion_score:.0f}<span style="font-size:1rem;">%</span>
            </span><br>
            <span style="font-size:0.95rem; font-weight:700; color:{score_color}; letter-spacing:0.5px;">
                {traffic_label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)

# ───────────────────────────────────────────────
# PREDICTION RESULTS
# ───────────────────────────────────────────────
if predict_btn and model_loaded:
    pred, proba = run_prediction(
        vehicle_count, average_speed, lane_occupancy, flow_rate,
        time_evening, time_morning, time_night,
    )

    # Use congestion index to determine traffic level across the entire page
    if congestion_score >= 70:
        traffic_level = "high"
        level_color = "#ff416c"
        level_label = "🔴 High Traffic"
    elif congestion_score >= 60:
        traffic_level = "medium"
        level_color = "#ffc107"
        level_label = "🟡 Medium Traffic"
    else:
        traffic_level = "low"
        level_color = "#38ef7d"
        level_label = "🟢 Low Traffic"

    needs_intervention = traffic_level == "high"

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Result banner ──
    if traffic_level == "high":
        st.markdown(
            f"""
            <div class="result-needed">
                <h2>⚠️ High Traffic — Immediate Intervention Needed</h2>
                <p>Congestion Index: {congestion_score:.0f}% — Immediate intervention recommended</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif traffic_level == "medium":
        st.markdown(
            f"""
            <div class="result-medium">
                <h2>⚡ Medium Traffic — Monitor Closely</h2>
                <p>Congestion Index: {congestion_score:.0f}% — Traffic building up</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-not-needed">
                <h2>✅ Low Traffic — No Intervention Needed</h2>
                <p>Congestion Index: {congestion_score:.0f}% — Continue standard monitoring</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Summary cards row ──
    cols = st.columns(6)
    cards = [
        ("🚗", str(vehicle_count), "Vehicles",
         "🔴" if vehicle_count > 80 else ("🟡" if vehicle_count > 50 else "🟢")),
        ("⚡", f"{average_speed:.1f}", "Speed km/h",
         "🔴" if average_speed < 20 else ("🟡" if average_speed < 40 else "🟢")),
        ("📏", f"{lane_occupancy:.1f}%", "Occupancy",
         "🔴" if lane_occupancy > 70 else ("🟡" if lane_occupancy > 40 else "🟢")),
        ("🔄", str(flow_rate), "Flow Rate",
         "🔴" if flow_rate > 1400 else ("🟡" if flow_rate > 800 else "🟢")),
        ("🕐", time_of_day.title(), "Time",
         "🟡" if time_of_day in ["morning", "evening"] else "🟢"),
        ("📊", f"{congestion_score:.0f}%", "Traffic Level", level_label.split(" ", 1)[0]),
    ]
    for col, (icon, val, label, status) in zip(cols, cards):
        col.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:1.5rem;">{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label} {status}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two-column layout: gauge + recommendations ──
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="section-header">📊 Traffic Analysis</div>', unsafe_allow_html=True)

        # Gauge chart — congestion score
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=congestion_score,
                number={"suffix": "%", "font": {"size": 52, "color": "#e2e8f0"}},
                delta={"reference": 60, "increasing": {"color": "#ff416c"}, "decreasing": {"color": "#38ef7d"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "dtick": 20},
                    "bar": {"color": level_color, "thickness": 0.3},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 60], "color": "rgba(56,239,125,0.12)"},
                        {"range": [60, 70], "color": "rgba(255,193,7,0.15)"},
                        {"range": [70, 100], "color": "rgba(255,65,108,0.12)"},
                    ],
                    "threshold": {
                        "line": {"color": "#ffffff", "width": 3},
                        "thickness": 0.8,
                        "value": congestion_score,
                    },
                },
                title={"text": f"Congestion Index — {level_label}", "font": {"size": 14, "color": "#94a3b8"}},
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=310,
            margin=dict(t=60, b=20, l=30, r=30),
        )
        st.plotly_chart(fig_gauge, width="stretch")

        # Congestion bar
        fig_bar = px.bar(
            pd.DataFrame({
                "Zone": ["Low (0-60%)", "Medium (60-70%)", "High (70-100%)"],
                "Range": [60, 10, 30],
            }),
            x="Range", y="Zone", orientation="h",
            color="Zone",
            color_discrete_map={
                "Low (0-60%)": "#38ef7d",
                "Medium (60-70%)": "#ffc107",
                "High (70-100%)": "#ff416c",
            },
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=150,
            margin=dict(t=10, b=10, l=10, r=10),
            xaxis=dict(range=[0, 100], title="Congestion %", showgrid=False, color="#94a3b8"),
            yaxis=dict(title="", color="#e2e8f0"),
            font=dict(color="#e2e8f0"),
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, width="stretch")

    with col_right:
        st.markdown('<div class="section-header">💡 Recommendations</div>', unsafe_allow_html=True)

        recs = get_recommendations(
            traffic_level, congestion_score,
            vehicle_count, average_speed, lane_occupancy, flow_rate,
            time_evening, time_morning, time_night,
        )
        for r in recs:
            st.markdown(f'<div class="rec-card">{r}</div>', unsafe_allow_html=True)

        # Input summary table
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">📋 Input Summary</div>', unsafe_allow_html=True)
        summary_data = {
            "Parameter": ["Vehicle Count", "Average Speed", "Lane Occupancy", "Flow Rate", "Time of Day"],
            "Value": [
                str(vehicle_count),
                f"{average_speed:.1f} km/h",
                f"{lane_occupancy:.1f}%",
                str(flow_rate),
                time_of_day.title(),
            ],
            "Status": [
                "🔴 High" if vehicle_count > 80 else ("🟡 Medium" if vehicle_count > 50 else "🟢 Low"),
                "🔴 Slow" if average_speed < 20 else ("🟡 Moderate" if average_speed < 40 else "🟢 Good"),
                "🔴 High" if lane_occupancy > 70 else ("🟡 Medium" if lane_occupancy > 40 else "🟢 Low"),
                "🔴 Heavy" if flow_rate > 1400 else ("🟡 Moderate" if flow_rate > 800 else "🟢 Light"),
                "🟡 Peak" if time_of_day in ["morning", "evening"] else "🟢 Off-Peak",
            ],
        }
        st.dataframe(pd.DataFrame(summary_data), width="stretch", hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature importance ──
    st.markdown('<div class="section-header">🏆 Feature Importance (Random Forest)</div>', unsafe_allow_html=True)

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        feat_labels = [
            "Vehicle Count", "Avg Speed", "Lane Occupancy", "Flow Rate",
            "Evening", "Morning", "Night",
        ]
        imp_df = pd.DataFrame({
            "Feature": feat_labels,
            "Importance": importance,
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            color="Importance",
            color_continuous_scale=["#3a7bd5", "#00d2ff"],
            text=imp_df["Importance"].apply(lambda x: f"{x:.3f}"),
        )
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(t=10, b=10, l=10, r=10),
            coloraxis_showscale=False,
            xaxis=dict(title="Importance Score", color="#94a3b8", showgrid=False),
            yaxis=dict(title="", color="#e2e8f0"),
            font=dict(color="#e2e8f0"),
        )
        fig_imp.update_traces(textposition="outside")
        st.plotly_chart(fig_imp, width="stretch")


elif not predict_btn:
    # ── Landing state ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="text-align:center; padding:50px 20px; color:#94a3b8;">
            <div style="font-size:4rem; margin-bottom:16px;">⬆️</div>
            <h3 style="color:#e2e8f0; margin-bottom:8px;">
                Enter traffic data above and click <span style="color:#00d2ff;">Predict Now</span>
            </h3>
            <p style="max-width:500px; margin:0 auto;">
                Type values using your keyboard into the input fields, select the time of day, then hit the predict button to see results.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ───────────────────────────────────────────────
# Dataset Explorer (expandable)
# ───────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)

with st.expander("📂 Explore the Training Dataset"):
    try:
        df = load_dataset()
        tab1, tab2, tab3 = st.tabs(["📄 Data", "📊 Statistics", "📈 Distributions"])

        with tab1:
            st.dataframe(df.head(50), width="stretch", height=400)
            st.caption(f"Showing first 50 of {len(df)} rows")

        with tab2:
            st.dataframe(df.describe(), width="stretch")

        with tab3:
            num_col = st.selectbox(
                "Select feature to visualize:",
                ["vehicle_count", "average_speed", "lane_occupancy", "flow_rate", "waiting_time"],
            )
            fig_dist = px.histogram(
                df, x=num_col, nbins=30, marginal="box",
                color_discrete_sequence=["#3a7bd5"],
                title=f"Distribution of {num_col}",
            )
            fig_dist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                xaxis=dict(color="#94a3b8"),
                yaxis=dict(color="#94a3b8"),
            )
            st.plotly_chart(fig_dist, width="stretch")

    except FileNotFoundError:
        st.warning("Dataset file `traffic_dataset.csv` not found in the project directory.")

# ───────────────────────────────────────────────
# Footer
# ───────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding:30px 0 10px 0; color:#475569; font-size:0.85rem;">
        🚦 Smart Traffic Management System &nbsp;|&nbsp; Powered by Machine Learning &nbsp;|&nbsp; Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
