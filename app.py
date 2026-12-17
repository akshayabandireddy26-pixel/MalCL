import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from backend.predictor import get_predictor, DEVICE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
META = ROOT / "data" / "metadata"

st.set_page_config(
    page_title="MalCL | AI Security Lab",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- FUTURISTIC DESIGN SYSTEM ----------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080B16;
    --panel: rgba(18, 25, 44, 0.78);
    --panel2: #11192B;
    --line: rgba(135, 160, 210, 0.15);
    --cyan: #45E5E1;
    --violet: #9A83FF;
    --muted: #8793AE;
    --white: #F0F4FF;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(69,229,225,.09), transparent 35%),
        radial-gradient(ellipse at 90% 15%, rgba(154,131,255,.11), transparent 35%),
        var(--bg);
    color: var(--white);
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: rgba(10, 15, 29, .97);
    border-right: 1px solid var(--line);
}

section[data-testid="stSidebar"] * {
    color: var(--white);
}

h1, h2, h3, p, label {
    color: var(--white);
}

h1 {
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    letter-spacing: -1.5px;
}

h2 {
    font-weight: 700 !important;
    letter-spacing: -.6px;
}

p, .stCaption {
    color: var(--muted);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(23,34,58,.94), rgba(13,20,37,.9));
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 20px 22px;
    box-shadow: 0 8px 35px rgba(0,0,0,.14);
}

div[data-testid="stMetricLabel"] {
    color: #9BAAC6;
    font-size: .82rem;
}

div[data-testid="stMetricValue"] {
    color: #F4F7FF;
    font-weight: 800;
}

.stButton button {
    background: linear-gradient(100deg, #35CFCB, #8270F5);
    color: #07111D;
    border: 0;
    border-radius: 10px;
    font-weight: 800;
    min-height: 43px;
    padding: 0 22px;
    transition: .2s ease;
}

.stButton button:hover {
    border: 1px solid var(--cyan);
    box-shadow: 0 0 22px rgba(69,229,225,.25);
    color: white;
}

.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    background: #11192B;
    color: white;
    border-color: var(--line);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}

hr {
    border-color: var(--line);
}

div[data-testid="stAlert"] {
    background: rgba(69,229,225,.06);
    border: 1px solid rgba(69,229,225,.2);
    border-radius: 12px;
}

#MainMenu, footer {
    visibility: hidden;
}

.brand {
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
}

.brand span {
    color: var(--cyan);
}

.brand-sub {
    font-family: 'DM Mono', monospace;
    font-size: .66rem;
    letter-spacing: 2px;
    color: #8190AE;
    margin-top: 3px;
}

.eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: .72rem;
    color: var(--cyan);
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero {
    background: linear-gradient(115deg, rgba(24,39,66,.96), rgba(27,24,57,.82));
    border: 1px solid rgba(110,145,210,.22);
    border-radius: 22px;
    padding: 30px 32px;
    margin-bottom: 24px;
    box-shadow: 0 15px 60px rgba(0,0,0,.18);
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
    margin: 9px 0;
}

.hero-text {
    color: #A9B6D0;
    font-size: .95rem;
    max-width: 650px;
    line-height: 1.7;
}

.panel {
    background: linear-gradient(145deg, rgba(21,31,53,.88), rgba(12,19,35,.92));
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 22px;
    height: 100%;
}

.panel-title {
    font-size: 1rem;
    font-weight: 700;
    color: #F2F5FF;
    margin-bottom: 8px;
}

.panel-sub {
    color: #8796B3;
    font-size: .82rem;
}

.big-number {
    font-size: 2rem;
    font-weight: 800;
    color: var(--cyan);
    margin-top: 12px;
}

.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    background: #45E5A2;
    border-radius: 50%;
    box-shadow: 0 0 12px #45E5A2;
    margin-right: 8px;
}

.mono {
    font-family: 'DM Mono', monospace;
    color: #9AA9C4;
    font-size: .78rem;
}

</style>
""", unsafe_allow_html=True)


# ---------- DATA AND MODEL LOADING ----------

@st.cache_resource
def load_predictor():
    return get_predictor()


@st.cache_data
def load_data():
    return {
        "X_test": np.load(DATA / "X_test.npy", mmap_mode="r"),
        "y_test": np.load(DATA / "y_test.npy", mmap_mode="r"),
        "X_binary_test": np.load(
            DATA / "X_binary_test.npy", mmap_mode="r"
        ),
        "y_binary_test": np.load(
            DATA / "y_binary_test.npy", mmap_mode="r"
        )
    }


@st.cache_data
def load_mapping():
    with open(META / "family_mapping.json") as f:
        return json.load(f)


try:
    predictor = load_predictor()
    data = load_data()
    mapping = load_mapping()
except Exception as e:
    st.error(f"Initialization error: {e}")
    st.stop()


# ---------- SIDEBAR ----------

with st.sidebar:
    st.markdown("""
    <div style="padding:12px 5px 24px 5px">
      <div class="brand">MAL<span>CL</span> ◈</div>
      <div class="brand-sub">INTELLIGENCE LAB / 01</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="eyebrow">WORKSPACE</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Binary Analysis",
            "Family Intelligence",
            "Dataset Laboratory",
            "Model Center"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown('<div class="eyebrow">SYSTEM STATUS</div>', unsafe_allow_html=True)
    st.markdown(
        '<p><span class="status-dot"></span>Models online</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="mono">COMPUTE / {str(DEVICE).upper()}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="mono">FEATURE SPACE / 2,381</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="mono">CLASSIFIER / CNN</div>',
        unsafe_allow_html=True
    )

    st.divider()
    st.caption("MALCL RESEARCH PROTOTYPE")
    st.caption("Version 1.0")


# ---------- HEADER ----------

left, right = st.columns([3, 1])

with left:
    st.markdown(
        '<div class="eyebrow">AI SECURITY RESEARCH / MALWARE INTELLIGENCE</div>',
        unsafe_allow_html=True
    )
    st.markdown("# MalCL Research Console")

with right:
    st.markdown(
        f'<div style="text-align:right;padding-top:20px" class="mono">'
        f'<span class="status-dot"></span> SYSTEM OPERATIONAL</div>',
        unsafe_allow_html=True
    )


# ---------- OVERVIEW ----------

if page == "Overview":

    st.markdown("""
    <div class="hero">
      <div class="eyebrow">NEXT-GENERATION MALWARE RESEARCH</div>
      <div class="hero-title">Intelligence beyond detection.</div>
      <div class="hero-text">
        An AI-powered research environment for malware classification,
        family intelligence and continual learning experimentation.
        Explore your trained neural networks through one unified workspace.
      </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Malware Families", "57")
    c2.metric("Family Test Samples", f"{len(data['y_test']):,}")
    c3.metric("Binary Test Samples", f"{len(data['y_binary_test']):,}")
    c4.metric("Feature Dimensions", "2,381")

    st.markdown("## Intelligence modules")

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">MODULE 01 / CNN</div>
          <div class="panel-title">Binary Analysis</div>
          <div class="panel-sub">
            Evaluate samples using the trained two-class neural network.
          </div>
          <div class="big-number">02</div>
          <div class="mono">OUTPUT CLASSES</div>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">MODULE 02 / CNN</div>
          <div class="panel-title">Family Intelligence</div>
          <div class="panel-sub">
            Identify predicted malware families across the 57-class model.
          </div>
          <div class="big-number">057</div>
          <div class="mono">KNOWN FAMILY LABELS</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## System architecture")

    a, b, c = st.columns(3)
    a.info("**Feature pipeline**\n\n2,381-dimensional feature vectors")
    b.info("**Neural engine**\n\nCNN classification models")
    c.info("**Compute layer**\n\nApple Silicon MPS acceleration")

    st.caption(
        "Current dashboard uses existing processed test samples. "
        "Live file extraction and scanning are separate future modules."
    )


# ---------- BINARY ANALYSIS ----------

elif page == "Binary Analysis":

    st.markdown("## Binary Analysis")
    st.caption("Two-class neural network inference laboratory.")

    index = st.number_input(
        "TEST SAMPLE INDEX",
        min_value=0,
        max_value=len(data["X_binary_test"]) - 1,
        value=0,
        step=1
    )

    if st.button("◈ EXECUTE ANALYSIS", use_container_width=False):

        with st.spinner("Running neural inference..."):
            result = predictor.predict_binary(
                data["X_binary_test"][index:index + 1]
            )[0]

        st.markdown("### Inference output")

        a, b, c = st.columns(3)
        a.metric("Predicted Class ID", result["class_id"])
        b.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        c.metric("Sample Index", int(index))

        st.caption(
            "Class IDs are shown without benign/malware labels until "
            "their original training-label mapping is confirmed."
        )

        chart = pd.DataFrame({
            "Class": ["Class 0", "Class 1"],
            "Probability": result["class_probabilities"]
        })

        fig = px.bar(
            chart,
            x="Class",
            y="Probability",
            color="Class",
            color_discrete_sequence=["#45E5E1", "#9A83FF"],
            template="plotly_dark",
            title="Neural Network Probability Distribution"
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#EAF0FF"
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------- FAMILY INTELLIGENCE ----------

elif page == "Family Intelligence":

    st.markdown("## Family Intelligence")
    st.caption("57-class malware family classification laboratory.")

    index = st.number_input(
        "TEST SAMPLE INDEX",
        min_value=0,
        max_value=len(data["X_test"]) - 1,
        value=0,
        step=1
    )

    if st.button("◈ IDENTIFY FAMILY", use_container_width=False):

        with st.spinner("Analyzing family signature..."):
            result = predictor.predict_family(
                data["X_test"][index:index + 1]
            )[0]

        a, b, c = st.columns(3)
        a.metric("Predicted Family", result["family"])
        b.metric("Class ID", result["class_id"])
        c.metric("Confidence", f"{result['confidence'] * 100:.2f}%")

        st.markdown("### Classification result")

        st.markdown(
            f"""
            <div class="panel">
              <div class="eyebrow">DETECTED MODEL CLASS</div>
              <div class="big-number">{result['family'].upper()}</div>
              <div class="mono">
                CLASS ID / {result['class_id']} &nbsp; | &nbsp;
                CONFIDENCE / {result['confidence'] * 100:.2f}%
              </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ---------- DATASET LABORATORY ----------

elif page == "Dataset Laboratory":

    st.markdown("## Dataset Laboratory")
    st.caption("Inspect the processed data used by the classification models.")

    a, b, c = st.columns(3)
    a.metric("Family Test Rows", f"{len(data['y_test']):,}")
    b.metric("Binary Test Rows", f"{len(data['y_binary_test']):,}")
    c.metric("Feature Dimensions", "2,381")

    st.markdown("### Family distribution")

    labels = np.asarray(data["y_test"])
    counts = pd.Series(labels).value_counts().sort_index()

    id_to_family = {
        int(class_id): family
        for family, class_id in mapping.items()
    }

    distribution = pd.DataFrame({
        "Family": [id_to_family[int(i)] for i in counts.index],
        "Samples": counts.values
    })

    fig = px.bar(
        distribution,
        x="Family",
        y="Samples",
        color="Samples",
        color_continuous_scale=["#3B7C98", "#45E5E1", "#9A83FF"],
        template="plotly_dark",
        title="Malware Family Distribution"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#EAF0FF",
        xaxis_tickangle=-50
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Dataset structure")

    table = pd.DataFrame([
        ["X_train", "(56849, 2381)"],
        ["X_test", str(data["X_test"].shape)],
        ["y_test", str(data["y_test"].shape)],
        ["X_binary_test", str(data["X_binary_test"].shape)],
        ["y_binary_test", str(data["y_binary_test"].shape)]
    ], columns=["Dataset", "Shape"])

    st.dataframe(table, use_container_width=True, hide_index=True)


# ---------- MODEL CENTER ----------

elif page == "Model Center":

    st.markdown("## Model Center")
    st.caption("Neural network checkpoint and inference environment.")

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">MODEL / 01</div>
          <div class="panel-title">Family CNN</div>
          <div class="big-number">57</div>
          <div class="mono">OUTPUT CLASSES</div>
          <br>
          <div class="panel-sub">Checkpoint: cnn_best.pth</div>
          <div class="panel-sub">Scaler: scaler.pkl</div>
          <div class="panel-sub">Input features: 2,381</div>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">MODEL / 02</div>
          <div class="panel-title">Binary CNN</div>
          <div class="big-number">02</div>
          <div class="mono">OUTPUT CLASSES</div>
          <br>
          <div class="panel-sub">Checkpoint: binary_cnn_best.pth</div>
          <div class="panel-sub">Scaler: binary_scaler.pkl</div>
          <div class="panel-sub">Input features: 2,381</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Runtime environment")

    st.code(
        f"Device: {DEVICE}\n"
        f"PyTorch: loaded\n"
        f"Family model: operational\n"
        f"Binary model: operational\n"
        f"Feature dimensions: 2381",
        language="text"
    )

    st.warning(
        "GAN checkpoint integration, generative replay and continual "
        "learning experiments have not yet been connected to this interface."
    )


st.divider()
st.markdown(
    '<div class="mono" style="text-align:center">'
    'MALCL ◈ AI SECURITY RESEARCH LAB / RESEARCH PROTOTYPE'
    '</div>',
    unsafe_allow_html=True
)
