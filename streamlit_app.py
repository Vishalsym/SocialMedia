"""
Student Social Media Addiction Dashboard
========================================
A colorful, interactive Streamlit dashboard analyzing student social media
addiction patterns with data visualization, filtering, and ML prediction.

Run with: streamlit run streamlit_app.py
"""

import io
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Social Media Addiction Dashboard",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CUSTOM CSS — Colorful & Vibrant Theme (scoped to avoid breaking charts)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ==== APP BACKGROUND ==== */
    .stApp {
        background: #FAFAFC;
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* ==== HIDE STREAMLIT TOP BAR ==== */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0 !important;
    }
    [data-testid="stToolbar"] {
        display: none !important;
    }

    /* ==== BASE TEXT (only target markdown/widget text, NOT charts) ==== */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {
        color: #1F2937;
    }

    /* ==== MAIN HEADER ==== */
    .main-header {
        background: linear-gradient(90deg, #FF6B9D 0%, #C06EFF 50%, #6B9DFF 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(192, 110, 255, 0.25);
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: #FFFFFF !important;
        font-size: 2.2rem;
        margin: 0;
        font-weight: 800;
    }
    .main-header p {
        color: #FFFFFF !important;
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
        opacity: 0.95;
    }

    /* ==== SECTION HEADERS ==== */
    .section-header {
        background: linear-gradient(90deg, #FF6B9D, #C06EFF);
        color: #FFFFFF !important;
        padding: 0.7rem 1.3rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        box-shadow: 0 3px 10px rgba(192, 110, 255, 0.2);
    }

    /* ==== METRIC CARDS ==== */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-left: 5px solid #FF6B9D;
    }
    [data-testid="stMetricLabel"] p {
        font-weight: 600 !important;
        color: #6B46C1 !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: #1F2937 !important;
    }
    [data-testid="stMetricDelta"] {
        color: #6B7280 !important;
    }

    /* ==== INSIGHT CARDS ==== */
    .insight-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin: 0.7rem 0;
        border-left: 5px solid #10B981;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
    .insight-card h4 {
        margin: 0 0 0.5rem 0;
        color: #1F2937;
        font-size: 1.05rem;
    }
    .insight-card p, .insight-card li {
        color: #374151;
        margin: 0.3rem 0;
        line-height: 1.5;
    }
    .insight-card.warning { border-left-color: #F59E0B; }
    .insight-card.danger  { border-left-color: #EF4444; }
    .insight-card.info    { border-left-color: #3B82F6; }

    /* ==== SIDEBAR ==== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FDF2F8 0%, #EEF2FF 100%);
    }
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #1F2937 !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #6B46C1 !important;
    }

    /* ==== WIDGET LABELS ==== */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #1F2937 !important;
        font-weight: 600 !important;
    }

    /* ==== NUMBER INPUT ==== */
    .stNumberInput input {
        background-color: #FFFFFF !important;
        color: #1F2937 !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
    }
    .stNumberInput button {
        background-color: #F9FAFB !important;
        border: 1px solid #E5E7EB !important;
        color: #1F2937 !important;
    }
    .stNumberInput button:hover {
        background-color: #F3F4F6 !important;
    }
    .stNumberInput button svg {
        fill: #1F2937 !important;
        color: #1F2937 !important;
    }

    /* ==== TEXT INPUT & TEXTAREA ==== */
    .stTextInput input,
    .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #1F2937 !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
    }

    /* ==== SELECTBOX & MULTISELECT ==== */
    .stSelectbox [data-baseweb="select"] > div,
    .stMultiSelect [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-radius: 8px !important;
    }
    .stSelectbox [data-baseweb="select"] div[role="button"],
    .stMultiSelect [data-baseweb="select"] div[role="button"] {
        color: #1F2937 !important;
    }

    /* Multiselect tags */
    [data-baseweb="tag"] {
        background-color: #C06EFF !important;
    }
    [data-baseweb="tag"] span {
        color: #FFFFFF !important;
    }

    /* Dropdown menu */
    [data-baseweb="popover"] li {
        color: #1F2937 !important;
    }

    /* ==== SLIDER ==== */
    .stSlider [data-baseweb="slider"] > div > div > div {
        color: #1F2937 !important;
    }
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"] {
        color: #6B7280 !important;
    }

    /* ==== RADIO ==== */
    .stRadio [data-testid="stWidgetLabel"] p,
    .stRadio label p {
        color: #1F2937 !important;
    }

    /* ==== BUTTONS ==== */
    .stButton > button {
        background: linear-gradient(90deg, #FF6B9D, #C06EFF) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
    }
    .stButton > button p {
        color: #FFFFFF !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(192, 110, 255, 0.3) !important;
    }

    .stDownloadButton > button {
        background: linear-gradient(90deg, #10B981, #34D399) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stDownloadButton > button p {
        color: #FFFFFF !important;
    }

    /* ==== PREDICTION BOX ==== */
    .prediction-box {
        background: linear-gradient(135deg, #FF6B9D, #C06EFF);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(192, 110, 255, 0.3);
        margin: 1rem 0;
    }
    .prediction-box h2, .prediction-box h3, .prediction-box p {
        color: #FFFFFF !important;
    }
    .prediction-box h2 {
        margin: 0.5rem 0;
        font-size: 2rem;
    }
    .prediction-box.low    { background: linear-gradient(135deg, #10B981, #34D399); }
    .prediction-box.medium { background: linear-gradient(135deg, #F59E0B, #FBBF24); }
    .prediction-box.high   { background: linear-gradient(135deg, #EF4444, #F87171); }

    /* ==== TABS ==== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #FFFFFF;
        padding: 6px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 8px 16px;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #6B7280 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #FF6B9D, #C06EFF) !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #FFFFFF !important;
    }

    /* ==== DATAFRAME ==== */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }

    /* ==== ALERT ==== */
    .stAlert {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Vibrant color palette for charts
PALETTE = ["#FF6B9D", "#C06EFF", "#6B9DFF", "#10B981", "#F59E0B",
          "#EF4444", "#06B6D4", "#EC4899", "#8B5CF6", "#F97316",
          "#14B8A6", "#F43F5E"]


def style_chart(fig, height=400):
    """Apply consistent, readable styling to any Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="#F9FAFB",
        font=dict(color="#1F2937", size=12, family="sans-serif"),
        title_font=dict(color="#1F2937", size=14),
        xaxis=dict(
            title_font=dict(color="#1F2937", size=12),
            tickfont=dict(color="#374151", size=11),
            gridcolor="#E5E7EB",
            linecolor="#D1D5DB",
        ),
        yaxis=dict(
            title_font=dict(color="#1F2937", size=12),
            tickfont=dict(color="#374151", size=11),
            gridcolor="#E5E7EB",
            linecolor="#D1D5DB",
        ),
        legend=dict(
            font=dict(color="#1F2937", size=11),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#E5E7EB",
            borderwidth=1,
        ),
        margin=dict(t=40, b=50, l=50, r=20),
    )
    return fig


# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load and prepare the dataset."""
    df = pd.read_csv("Students_Social_Media_Addiction.csv")
    df.columns = df.columns.str.strip()
    # Strip whitespace from string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # Create addiction level categories based on Addicted_Score
    def categorize(score):
        if score <= 4:
            return "Low"
        elif score <= 7:
            return "Medium"
        else:
            return "High"

    df["Addiction_Level"] = df["Addicted_Score"].apply(categorize)
    return df


@st.cache_resource
def train_model(df):
    """Train a Logistic Regression model to predict addiction level."""
    data = df.copy()

    # Binary target: High addiction (score >= 8) vs Not High
    data["is_addicted"] = (data["Addicted_Score"] >= 7).astype(int)

    # Features
    features = ["Age", "Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night",
                "Mental_Health_Score", "Conflicts_Over_Social_Media"]

    # Encode academic level numerically
    academic_map = {"High School": 0, "Undergraduate": 1, "Graduate": 2}
    data["Academic_Num"] = data["Academic_Level"].map(academic_map).fillna(1)
    features.append("Academic_Num")

    X = data[features]
    y = data["is_addicted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    return {
        "model": model,
        "scaler": scaler,
        "features": features,
        "academic_map": academic_map,
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": report,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------
df = load_data()
model_data = train_model(df)

# -----------------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>📱 Student Social Media Addiction Dashboard</h1>
        <p>Analyzing digital habits, academic impact, and addiction patterns across students worldwide</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SIDEBAR — Navigation & Filters
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🎯 Navigation")
page = st.sidebar.radio(
    "Choose a section:",
    ["🏠 Home Dashboard", "📊 Data Visualization", "🔍 Interactive Filters",
     "🧠 Addiction Risk Analyzer", "🤖 ML Prediction",
     "🧪 Model Lab (ANN)", "🛡️ Regularization Lab", "🔎 Explainability (SHAP/LIME)", "🧑‍⚕️ RL Intervention Advisor",
     "💡 Key Insights", "📄 Download Report"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("## 🎛️ Global Filters")

gender_filter = st.sidebar.multiselect(
    "Gender",
    options=df["Gender"].unique(),
    default=df["Gender"].unique(),
)

age_range = st.sidebar.slider(
    "Age Range",
    int(df["Age"].min()),
    int(df["Age"].max()),
    (int(df["Age"].min()), int(df["Age"].max())),
)

academic_filter = st.sidebar.multiselect(
    "Academic Level",
    options=df["Academic_Level"].unique(),
    default=df["Academic_Level"].unique(),
)

platform_filter = st.sidebar.multiselect(
    "Most Used Platform",
    options=sorted(df["Most_Used_Platform"].unique()),
    default=sorted(df["Most_Used_Platform"].unique()),
)

# Apply filters
filtered_df = df[
    (df["Gender"].isin(gender_filter))
    & (df["Age"].between(age_range[0], age_range[1]))
    & (df["Academic_Level"].isin(academic_filter))
    & (df["Most_Used_Platform"].isin(platform_filter))
]

st.sidebar.markdown(f"**📌 Filtered:** `{len(filtered_df)}` / `{len(df)}` students")

st.sidebar.markdown("---")
st.sidebar.info("💖 Built with Streamlit • Colorful Dashboard Edition")


# =============================================================================
# SECTION 1: HOME DASHBOARD
# =============================================================================
if page == "🏠 Home Dashboard":
    st.markdown('<div class="section-header">🏠 Dashboard Overview</div>', unsafe_allow_html=True)

    # Top metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "👥 Total Students",
            f"{len(filtered_df):,}",
            delta=f"{len(filtered_df) - len(df)} vs total" if len(filtered_df) != len(df) else None,
        )
    with col2:
        avg_usage = filtered_df["Avg_Daily_Usage_Hours"].mean()
        st.metric("📱 Avg Screen Time", f"{avg_usage:.1f} hrs/day")
    with col3:
        avg_addiction = filtered_df["Addicted_Score"].mean()
        st.metric("⚠️ Avg Addiction Score", f"{avg_addiction:.1f} / 10")
    with col4:
        high_addict_pct = (filtered_df["Addiction_Level"] == "High").mean() * 100
        st.metric("🚨 % High Addiction", f"{high_addict_pct:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # Second row metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        avg_sleep = filtered_df["Sleep_Hours_Per_Night"].mean()
        st.metric("😴 Avg Sleep", f"{avg_sleep:.1f} hrs")
    with col2:
        avg_mental = filtered_df["Mental_Health_Score"].mean()
        st.metric("🧠 Avg Mental Health", f"{avg_mental:.1f} / 10")
    with col3:
        affected = (filtered_df["Affects_Academic_Performance"] == "Yes").mean() * 100
        st.metric("📚 Academic Impact", f"{affected:.1f}%")
    with col4:
        avg_conflicts = filtered_df["Conflicts_Over_Social_Media"].mean()
        st.metric("💢 Avg Conflicts", f"{avg_conflicts:.1f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Overview charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🎯 Addiction Level Distribution")
        level_counts = filtered_df["Addiction_Level"].value_counts().reindex(
            ["Low", "Medium", "High"]
        ).fillna(0)
        fig = px.pie(
            values=level_counts.values,
            names=level_counts.index,
            color=level_counts.index,
            color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
            hole=0.5,
        )
        fig.update_traces(textinfo="percent+label", textfont_size=14)
        style_chart(fig, height=350)
        fig.update_layout(margin=dict(t=20, b=20, l=20, r=20), paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 🌍 Top 10 Countries")
        top_countries = filtered_df["Country"].value_counts().head(10)
        fig = px.bar(
            x=top_countries.values,
            y=top_countries.index,
            orientation="h",
            color=top_countries.values,
            color_continuous_scale=["#FFB5D0", "#FF6B9D", "#C06EFF"],
            labels={"x": "Students", "y": "Country"},
        )
        style_chart(fig, height=350)
        fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# SECTION 2: DATA VISUALIZATION
# =============================================================================
elif page == "📊 Data Visualization":
    st.markdown('<div class="section-header">📊 Data Visualization</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📱 Usage Patterns", "👥 Demographics", "🎯 Platforms", "🔗 Correlations"]
    )

    # -- Tab 1: Usage Patterns --
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Screen Time Distribution")
            fig = px.histogram(
                filtered_df,
                x="Avg_Daily_Usage_Hours",
                nbins=25,
                color_discrete_sequence=["#FF6B9D"],
            )
            style_chart(fig, height=400)
            fig.update_layout(xaxis_title="Daily Usage (hours)", yaxis_title="Students")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Addiction Score Distribution")
            fig = px.histogram(
                filtered_df,
                x="Addicted_Score",
                nbins=9,
                color_discrete_sequence=["#C06EFF"],
            )
            style_chart(fig, height=400)
            fig.update_layout(xaxis_title="Addiction Score (1-10)", yaxis_title="Students")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Usage Hours vs Addiction Score")
        fig = px.scatter(
            filtered_df,
            x="Avg_Daily_Usage_Hours",
            y="Addicted_Score",
            color="Addiction_Level",
            size="Conflicts_Over_Social_Media",
            color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
            hover_data=["Age", "Gender", "Academic_Level"],
            trendline="ols",
        )
        style_chart(fig, height=450)
        st.plotly_chart(fig, use_container_width=True)

    # -- Tab 2: Demographics --
    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Gender Distribution")
            gender_counts = filtered_df["Gender"].value_counts()
            fig = px.bar(
                x=gender_counts.index,
                y=gender_counts.values,
                color=gender_counts.index,
                color_discrete_sequence=["#FF6B9D", "#6B9DFF"],
                labels={"x": "Gender", "y": "Count"},
            )
            style_chart(fig, height=380)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Academic Level")
            acad_counts = filtered_df["Academic_Level"].value_counts()
            fig = px.bar(
                x=acad_counts.index,
                y=acad_counts.values,
                color=acad_counts.index,
                color_discrete_sequence=["#C06EFF", "#10B981", "#F59E0B"],
                labels={"x": "Academic Level", "y": "Count"},
            )
            style_chart(fig, height=380)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Age vs Addiction Score (Box Plot)")
        fig = px.box(
            filtered_df,
            x="Age",
            y="Addicted_Score",
            color="Gender",
            color_discrete_sequence=["#FF6B9D", "#6B9DFF"],
        )
        style_chart(fig, height=450)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Addiction by Gender & Academic Level")
        fig = px.box(
            filtered_df,
            x="Academic_Level",
            y="Addicted_Score",
            color="Gender",
            color_discrete_sequence=["#FF6B9D", "#6B9DFF"],
        )
        style_chart(fig, height=450)
        st.plotly_chart(fig, use_container_width=True)

    # -- Tab 3: Platforms --
    with tab3:
        st.markdown("#### Most Used Platforms")
        platform_counts = filtered_df["Most_Used_Platform"].value_counts()
        fig = px.bar(
            x=platform_counts.index,
            y=platform_counts.values,
            color=platform_counts.index,
            color_discrete_sequence=PALETTE,
            labels={"x": "Platform", "y": "Users"},
        )
        style_chart(fig, height=420)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Avg Addiction Score by Platform")
        platform_addiction = (
            filtered_df.groupby("Most_Used_Platform")["Addicted_Score"]
            .mean()
            .sort_values(ascending=False)
        )
        fig = px.bar(
            x=platform_addiction.index,
            y=platform_addiction.values,
            color=platform_addiction.values,
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            labels={"x": "Platform", "y": "Avg Addiction Score"},
        )
        style_chart(fig, height=420)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # -- Tab 4: Correlations --
    with tab4:
        st.markdown("#### Correlation Heatmap")
        num_cols = ["Age", "Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night",
                   "Mental_Health_Score", "Conflicts_Over_Social_Media", "Addicted_Score"]
        corr = filtered_df[num_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale=["#6B9DFF", "#FFFFFF", "#FF6B9D"],
            zmin=-1, zmax=1,
            aspect="auto",
        )
        style_chart(fig, height=500)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Sleep vs Addiction")
            fig = px.scatter(
                filtered_df,
                x="Sleep_Hours_Per_Night",
                y="Addicted_Score",
                color="Addiction_Level",
                color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
                trendline="ols",
            )
            style_chart(fig, height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Mental Health vs Addiction")
            fig = px.scatter(
                filtered_df,
                x="Mental_Health_Score",
                y="Addicted_Score",
                color="Addiction_Level",
                color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
                trendline="ols",
            )
            style_chart(fig, height=400)
            st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# SECTION 3: INTERACTIVE FILTERS
# =============================================================================
elif page == "🔍 Interactive Filters":
    st.markdown('<div class="section-header">🔍 Interactive Filter Analysis</div>', unsafe_allow_html=True)

    st.info("💡 Use the **sidebar filters** to refine the dataset. All charts and tables below update dynamically.")

    # Filtered metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Filtered Students", f"{len(filtered_df):,}")
    col2.metric("Avg Usage", f"{filtered_df['Avg_Daily_Usage_Hours'].mean():.1f} hrs")
    col3.metric("Avg Addiction", f"{filtered_df['Addicted_Score'].mean():.1f}")
    col4.metric("Avg Sleep", f"{filtered_df['Sleep_Hours_Per_Night'].mean():.1f} hrs")

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Addiction Level Breakdown")
        level_counts = filtered_df["Addiction_Level"].value_counts().reindex(
            ["Low", "Medium", "High"]
        ).fillna(0)
        fig = px.bar(
            x=level_counts.index,
            y=level_counts.values,
            color=level_counts.index,
            color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
            labels={"x": "Level", "y": "Students"},
        )
        style_chart(fig, height=380)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Usage Hours Distribution")
        fig = px.violin(
            filtered_df,
            y="Avg_Daily_Usage_Hours",
            x="Gender",
            color="Gender",
            color_discrete_sequence=["#FF6B9D", "#6B9DFF"],
            box=True,
        )
        style_chart(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 📋 Filtered Data Preview")
    st.dataframe(
        filtered_df.head(50),
        use_container_width=True,
        height=400,
    )

    st.markdown(f"*Showing first 50 of {len(filtered_df)} filtered rows.*")


# =============================================================================
# SECTION 4: ADDICTION RISK ANALYZER
# =============================================================================
elif page == "🧠 Addiction Risk Analyzer":
    st.markdown('<div class="section-header">🧠 Addiction Risk Analyzer</div>', unsafe_allow_html=True)

    st.markdown(
        "Enter a student's information below to estimate their **addiction risk level** "
        "based on patterns observed in the dataset."
    )

    col1, col2 = st.columns(2)

    with col1:
        age_input = st.number_input("🎂 Age", min_value=15, max_value=35, value=20)
        usage_input = st.slider("📱 Daily Social Media Usage (hours)", 0.0, 12.0, 4.0, 0.5)
        sleep_input = st.slider("😴 Sleep Hours per Night", 3.0, 10.0, 7.0, 0.5)

    with col2:
        academic_input = st.selectbox(
            "🎓 Academic Level",
            ["High School", "Undergraduate", "Graduate"],
            index=1,
        )
        mental_input = st.slider("🧠 Mental Health Score (1-10)", 1, 10, 6)
        conflicts_input = st.slider("💢 Conflicts Over Social Media (0-5)", 0, 5, 2)

    if st.button("🔮 Analyze Risk", use_container_width=True):
        # Heuristic risk score
        risk = 0
        risk += min(usage_input / 12, 1) * 35   # usage weight
        risk += max(0, (8 - sleep_input) / 8) * 20  # low sleep
        risk += max(0, (10 - mental_input) / 10) * 20  # poor mental health
        risk += (conflicts_input / 5) * 15      # conflicts
        risk += 10 if academic_input == "High School" else (5 if academic_input == "Undergraduate" else 0)

        risk = min(risk, 100)

        if risk < 35:
            level, css_class, emoji = "LOW", "low", "✅"
            msg = "Healthy social media habits. Keep it up!"
        elif risk < 65:
            level, css_class, emoji = "MEDIUM", "medium", "⚠️"
            msg = "Moderate risk. Consider reducing screen time and monitoring habits."
        else:
            level, css_class, emoji = "HIGH", "high", "🚨"
            msg = "High risk of addiction. Consider professional guidance and digital detox."

        st.markdown(
            f"""
            <div class="prediction-box {css_class}">
                <div style="font-size: 3rem;">{emoji}</div>
                <h2>Risk Level: {level}</h2>
                <h3 style="margin: 0.5rem 0;">Score: {risk:.1f} / 100</h3>
                <p style="font-size: 1.1rem; margin: 0;">{msg}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Risk gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk,
            title={"text": "Addiction Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#C06EFF"},
                "steps": [
                    {"range": [0, 35], "color": "#D1FAE5"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": risk,
                },
            },
        ))
        style_chart(fig, height=350)
        st.plotly_chart(fig, use_container_width=True)

        # Comparison vs averages
        st.markdown("#### 📊 Your Inputs vs Dataset Averages")
        comparison = pd.DataFrame({
            "Metric": ["Daily Usage (hrs)", "Sleep (hrs)", "Mental Health", "Conflicts"],
            "You": [usage_input, sleep_input, mental_input, conflicts_input],
            "Average": [
                df["Avg_Daily_Usage_Hours"].mean(),
                df["Sleep_Hours_Per_Night"].mean(),
                df["Mental_Health_Score"].mean(),
                df["Conflicts_Over_Social_Media"].mean(),
            ],
        })
        fig = go.Figure(data=[
            go.Bar(name="You", x=comparison["Metric"], y=comparison["You"],
                  marker_color="#FF6B9D"),
            go.Bar(name="Dataset Average", x=comparison["Metric"], y=comparison["Average"],
                  marker_color="#6B9DFF"),
        ])
        style_chart(fig, height=380)
        fig.update_layout(barmode="group")
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# SECTION 5: ML PREDICTION
# =============================================================================
elif page == "🤖 ML Prediction":
    st.markdown('<div class="section-header">🤖 Machine Learning Prediction</div>', unsafe_allow_html=True)

    st.markdown(
        "A **Logistic Regression** model trained on the dataset to predict whether "
        "a student is **highly addicted** (addiction score ≥ 7)."
    )

    # Model performance metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("🎯 Model Accuracy", f"{model_data['accuracy']*100:.1f}%")
    col2.metric("📊 Training Samples", f"{int(len(df)*0.8)}")
    col3.metric("🧪 Test Samples", f"{len(model_data['X_test'])}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Prediction form
    st.markdown("### 🔮 Make a Prediction")

    col1, col2, col3 = st.columns(3)
    with col1:
        p_age = st.number_input("Age", 15, 35, 20, key="ml_age")
        p_usage = st.number_input("Daily Usage (hrs)", 0.0, 12.0, 4.0, 0.5, key="ml_usage")
    with col2:
        p_sleep = st.number_input("Sleep Hours", 3.0, 10.0, 7.0, 0.5, key="ml_sleep")
        p_mental = st.number_input("Mental Health (1-10)", 1, 10, 6, key="ml_mental")
    with col3:
        p_conflicts = st.number_input("Conflicts (0-5)", 0, 5, 2, key="ml_conflicts")
        p_academic = st.selectbox(
            "Academic Level",
            ["High School", "Undergraduate", "Graduate"],
            index=1, key="ml_academic",
        )

    if st.button("🚀 Predict", use_container_width=True):
        academic_num = model_data["academic_map"][p_academic]
        X_input = np.array([[p_age, p_usage, p_sleep, p_mental, p_conflicts, academic_num]])
        X_scaled = model_data["scaler"].transform(X_input)
        pred = model_data["model"].predict(X_scaled)[0]
        proba = model_data["model"].predict_proba(X_scaled)[0]

        if pred == 1:
            css_class, emoji, label = "high", "🚨", "ADDICTED"
            msg = f"Model predicts this student is likely addicted (probability: {proba[1]*100:.1f}%)"
        else:
            css_class, emoji, label = "low", "✅", "NOT ADDICTED"
            msg = f"Model predicts this student is likely not addicted (probability: {proba[0]*100:.1f}%)"

        st.markdown(
            f"""
            <div class="prediction-box {css_class}">
                <div style="font-size: 3rem;">{emoji}</div>
                <h2>Prediction: {label}</h2>
                <p style="font-size: 1.1rem; margin: 0;">{msg}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probability chart
        prob_df = pd.DataFrame({
            "Class": ["Not Addicted", "Addicted"],
            "Probability": [proba[0], proba[1]],
        })
        fig = px.bar(
            prob_df, x="Class", y="Probability",
            color="Class",
            color_discrete_map={"Not Addicted": "#10B981", "Addicted": "#EF4444"},
            text=prob_df["Probability"].apply(lambda x: f"{x*100:.1f}%"),
        )
        fig.update_traces(textposition="outside")
        style_chart(fig, height=380)
        fig.update_layout(showlegend=False, yaxis_range=[0, 1.1])
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📈 Model Evaluation")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Confusion Matrix")
        cm = model_data["confusion_matrix"]
        fig = px.imshow(
            cm,
            text_auto=True,
            x=["Not Addicted", "Addicted"],
            y=["Not Addicted", "Addicted"],
            color_continuous_scale=["#FFF5F7", "#FF6B9D", "#C06EFF"],
            labels={"x": "Predicted", "y": "Actual"},
        )
        style_chart(fig, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Feature Importance (Coefficients)")
        coef = model_data["model"].coef_[0]
        feat_df = pd.DataFrame({
            "Feature": model_data["features"],
            "Coefficient": coef,
        }).sort_values("Coefficient")
        fig = px.bar(
            feat_df, x="Coefficient", y="Feature",
            orientation="h",
            color="Coefficient",
            color_continuous_scale=["#6B9DFF", "#FFFFFF", "#FF6B9D"],
        )
        style_chart(fig, height=400)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # Classification report
    st.markdown("#### 📋 Classification Report")
    report_df = pd.DataFrame(model_data["report"]).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)


# =============================================================================
# SECTION 6: KEY INSIGHTS
# =============================================================================
elif page == "🧪 Model Lab (ANN)":
    import ml_lab
    ml_lab.render_model_lab(df, style_chart)

elif page == "🛡️ Regularization Lab":
    import ml_lab
    ml_lab.render_regularization_lab(df, style_chart)

elif page == "🔎 Explainability (SHAP/LIME)":
    import ml_lab
    ml_lab.render_explainability(df, style_chart)

elif page == "🧑‍⚕️ RL Intervention Advisor":
    import rl_advisor
    rl_advisor.render_rl_advisor(df, style_chart)

elif page == "💡 Key Insights":
    st.markdown('<div class="section-header">💡 Key Insights & Findings</div>', unsafe_allow_html=True)

    # Compute insights dynamically
    heavy_users = df[df["Avg_Daily_Usage_Hours"] > 6]
    light_users = df[df["Avg_Daily_Usage_Hours"] <= 3]
    heavy_high_pct = (heavy_users["Addiction_Level"] == "High").mean() * 100
    light_high_pct = (light_users["Addiction_Level"] == "High").mean() * 100
    uplift = heavy_high_pct / max(light_high_pct, 1e-9)

    low_sleep = df[df["Sleep_Hours_Per_Night"] < 6]
    low_sleep_addict = low_sleep["Addicted_Score"].mean()
    overall_addict = df["Addicted_Score"].mean()

    ug_addict = df[df["Academic_Level"] == "Undergraduate"]["Addicted_Score"].mean()
    grad_addict = df[df["Academic_Level"] == "Graduate"]["Addicted_Score"].mean()

    top_platform = df.groupby("Most_Used_Platform")["Addicted_Score"].mean().idxmax()
    top_platform_score = df.groupby("Most_Used_Platform")["Addicted_Score"].mean().max()

    affected_usage = df[df["Affects_Academic_Performance"] == "Yes"]["Avg_Daily_Usage_Hours"].mean()
    unaffected_usage = df[df["Affects_Academic_Performance"] == "No"]["Avg_Daily_Usage_Hours"].mean()

    corr_usage_addict = df["Avg_Daily_Usage_Hours"].corr(df["Addicted_Score"])
    corr_sleep_addict = df["Sleep_Hours_Per_Night"].corr(df["Addicted_Score"])
    corr_mental_addict = df["Mental_Health_Score"].corr(df["Addicted_Score"])

    insights = [
        ("danger", "🚨", "Heavy Usage Drives Addiction",
         f"Students using social media **more than 6 hours/day** are **{heavy_high_pct:.1f}%** "
         f"likely to be highly addicted — vs only **{light_high_pct:.1f}%** for light users "
         f"(≤3 hrs). That's a **{uplift:.1f}× higher risk**."),

        ("warning", "😴", "Less Sleep = Higher Addiction",
         f"Students sleeping less than 6 hours have an average addiction score of "
         f"**{low_sleep_addict:.2f}**, compared to **{overall_addict:.2f}** overall. "
         f"Correlation between sleep and addiction is **{corr_sleep_addict:.2f}** (negative)."),

        ("info", "🎓", "Academic Level Matters",
         f"**Undergraduates** show avg addiction score **{ug_addict:.2f}**, while "
         f"**Graduates** average **{grad_addict:.2f}** — undergrads tend to be more addicted."),

        ("danger", "📱", f"{top_platform} Has Highest Addiction",
         f"**{top_platform}** users have the highest average addiction score of "
         f"**{top_platform_score:.2f}** across all platforms."),

        ("warning", "📚", "Academic Impact is Real",
         f"Students reporting academic impact use social media **{affected_usage:.1f} hrs/day** on average, "
         f"vs **{unaffected_usage:.1f} hrs/day** for those unaffected — a **{affected_usage-unaffected_usage:.1f} hr** gap."),

        ("info", "🔗", "Strong Correlations Detected",
         f"• Usage hours ↔ Addiction: **{corr_usage_addict:.2f}** (strong positive)  \n"
         f"• Sleep hours ↔ Addiction: **{corr_sleep_addict:.2f}** (negative)  \n"
         f"• Mental health ↔ Addiction: **{corr_mental_addict:.2f}** (negative)"),
    ]

    for css_class, emoji, title, content in insights:
        st.markdown(
            f"""
            <div class="insight-card {css_class}">
                <h4>{emoji} {title}</h4>
                <p>{content}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Summary recommendations
    st.markdown('<div class="section-header">🎯 Recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="insight-card info">
            <h4>📌 For Students</h4>
            <ul>
                <li>Limit daily social media usage to <b>under 4 hours</b></li>
                <li>Maintain at least <b>7 hours of sleep</b> nightly</li>
                <li>Set app timers and use focus modes during study time</li>
                <li>Take regular digital detox breaks</li>
            </ul>
        </div>
        <div class="insight-card warning">
            <h4>🏫 For Educators</h4>
            <ul>
                <li>Monitor undergraduate students more closely — they show highest risk</li>
                <li>Integrate digital wellness programs in curriculum</li>
                <li>Encourage in-person collaborative learning</li>
            </ul>
        </div>
        <div class="insight-card danger">
            <h4>👪 For Parents</h4>
            <ul>
                <li>Watch for signs: low sleep + high screen time = red flag</li>
                <li>Encourage open conversations about online habits</li>
                <li>Set household rules for device-free time</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# SECTION 7: DOWNLOAD REPORT
# =============================================================================
elif page == "📄 Download Report":
    st.markdown('<div class="section-header">📄 Download Your Analysis</div>', unsafe_allow_html=True)

    st.markdown(
        "Download the filtered dataset or a complete summary report of your analysis."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Filtered Dataset")
        st.write(f"**Rows:** {len(filtered_df)}")
        st.write(f"**Columns:** {len(filtered_df.columns)}")

        csv = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download CSV",
            data=csv,
            file_name="filtered_students_addiction.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Excel download
        excel_buffer = io.BytesIO()
        filtered_df.to_excel(excel_buffer, index=False, engine="openpyxl")
        st.download_button(
            label="⬇️ Download Excel",
            data=excel_buffer.getvalue(),
            file_name="filtered_students_addiction.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with col2:
        st.markdown("### 📝 Analysis Summary Report")

        report_text = f"""
STUDENT SOCIAL MEDIA ADDICTION — ANALYSIS REPORT
==================================================

DATASET OVERVIEW
----------------
Total students in dataset: {len(df)}
Students after filtering:  {len(filtered_df)}

KEY METRICS (Filtered Data)
----------------------------
Average daily usage:     {filtered_df['Avg_Daily_Usage_Hours'].mean():.2f} hours
Average addiction score: {filtered_df['Addicted_Score'].mean():.2f} / 10
Average sleep hours:     {filtered_df['Sleep_Hours_Per_Night'].mean():.2f} hours
Average mental health:   {filtered_df['Mental_Health_Score'].mean():.2f} / 10
% High addiction:        {(filtered_df['Addiction_Level']=='High').mean()*100:.1f}%
% Academic impact:       {(filtered_df['Affects_Academic_Performance']=='Yes').mean()*100:.1f}%

ADDICTION LEVEL BREAKDOWN
--------------------------
Low:    {(filtered_df['Addiction_Level']=='Low').sum()} ({(filtered_df['Addiction_Level']=='Low').mean()*100:.1f}%)
Medium: {(filtered_df['Addiction_Level']=='Medium').sum()} ({(filtered_df['Addiction_Level']=='Medium').mean()*100:.1f}%)
High:   {(filtered_df['Addiction_Level']=='High').sum()} ({(filtered_df['Addiction_Level']=='High').mean()*100:.1f}%)

TOP PLATFORMS BY ADDICTION SCORE
---------------------------------
{filtered_df.groupby('Most_Used_Platform')['Addicted_Score'].mean().sort_values(ascending=False).head(5).to_string()}

ML MODEL PERFORMANCE
--------------------
Algorithm: Logistic Regression
Accuracy:  {model_data['accuracy']*100:.2f}%

KEY INSIGHTS
------------
1. Usage-Addiction correlation: {df['Avg_Daily_Usage_Hours'].corr(df['Addicted_Score']):.3f}
2. Sleep-Addiction correlation: {df['Sleep_Hours_Per_Night'].corr(df['Addicted_Score']):.3f}
3. Mental health-Addiction correlation: {df['Mental_Health_Score'].corr(df['Addicted_Score']):.3f}

Report generated by Student Social Media Addiction Dashboard
"""
        st.text_area("Preview", report_text, height=300)

        st.download_button(
            label="⬇️ Download Report (TXT)",
            data=report_text,
            file_name="addiction_analysis_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown("### 🔎 Dataset Preview")
    st.dataframe(filtered_df, use_container_width=True, height=400)


# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #6B46C1; padding: 1rem;">
        <p>📱 <b>Student Social Media Addiction Dashboard</b> •
        Built with ❤️ using Streamlit, Plotly & scikit-learn</p>
    </div>
    """,
    unsafe_allow_html=True,
)