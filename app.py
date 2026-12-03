"""
DeepShield — Deepfake Detection Platform
Main Streamlit entry point
"""

import streamlit as st

st.set_page_config(
    page_title="DeepShield | AI Deepfake Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "DeepShield v1.0 — Hybrid MTCNN + Xception + EfficientNet + LSTM",
    },
)

# ── inject global CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

/* ── root palette ── */
:root {
    --bg-primary:   #0a0e1a;
    --bg-card:      #111827;
    --bg-card2:     #1a2235;
    --accent-cyan:  #00d4ff;
    --accent-blue:  #3b82f6;
    --accent-green: #10b981;
    --accent-red:   #ef4444;
    --accent-amber: #f59e0b;
    --text-primary: #f1f5f9;
    --text-muted:   #64748b;
    --border:       rgba(255,255,255,0.07);
    --shadow:       0 25px 50px rgba(0,0,0,0.6);
}

/* ── global resets ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-primary) !important;
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1321 0%, #111827 100%) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stHeader"] { background: transparent !important; }

/* ── headings ── */
h1, h2, h3 { color: var(--text-primary) !important; letter-spacing: -0.02em; }

/* ── metric cards ── */
[data-testid="stMetric"] {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
[data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size: 0.8rem; }
[data-testid="stMetricValue"] { color: var(--text-primary) !important; font-family: 'JetBrains Mono'; }

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-blue), var(--accent-cyan)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.4rem !important;
    letter-spacing: 0.02em;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: .85; }

/* ── file uploader ── */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed rgba(0,212,255,0.3) !important;
    border-radius: 12px !important;
}

/* ── progress / spinner ── */
.stProgress > div > div { background: var(--accent-cyan) !important; }
.stSpinner > div { border-top-color: var(--accent-cyan) !important; }

/* ── tabs ── */
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    color: var(--accent-cyan) !important;
    border-bottom-color: var(--accent-cyan) !important;
}

/* ── expander ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
}

/* ── scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }

/* ── custom classes ── */
.shield-hero {
    background: linear-gradient(135deg, #0d1b3e 0%, #0a1628 50%, #0f172a 100%);
    border: 1px solid rgba(0,212,255,0.15);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.shield-hero::before {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(0,212,255,0.1) 0%, transparent 70%);
    pointer-events: none;
}
.shield-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00d4ff, #3b82f6, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin-bottom: 0.5rem;
}
.shield-sub {
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 400;
    max-width: 540px;
}
.verdict-real {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(16,185,129,0.05));
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.verdict-fake {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(239,68,68,0.05));
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.verdict-text { font-size: 2.5rem; font-weight: 700; margin: 0; }
.verdict-real .verdict-text  { color: #10b981; }
.verdict-fake .verdict-text  { color: #ef4444; }
.verdict-conf { font-size: 0.95rem; color: #94a3b8; margin-top: 0.4rem; }

.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}
.stat-row { display: flex; justify-content: space-between; align-items: center;
            padding: 0.3rem 0; border-bottom: 1px solid var(--border); }
.stat-row:last-child { border-bottom: none; }
.stat-label { color: var(--text-muted); font-size: 0.85rem; }
.stat-value { color: var(--text-primary); font-family: 'JetBrains Mono'; font-size: 0.9rem; }
.pill {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}
.pill-cyan  { background: rgba(0,212,255,0.15); color: #00d4ff; border: 1px solid rgba(0,212,255,0.3); }
.pill-green { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.pill-red   { background: rgba(239,68,68,0.15);  color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
.pill-amber { background: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }

.section-header {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 1.5rem 0 0.75rem;
}
</style>
""", unsafe_allow_html=True)

# ── sidebar navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 1.5rem;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.5rem;">
        <span style="font-size:1.8rem;">🛡️</span>
        <span style="font-size:1.3rem;font-weight:700;color:#f1f5f9;">DeepShield</span>
      </div>
      <span style="font-size:0.75rem;color:#64748b;font-family:'JetBrains Mono';">v1.0 — MTCNN·Xception·EfficientNet·LSTM</span>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Home", "🖼️ Image Detection", "🎬 Video Detection",
         "📊 Batch Analysis", "📈 Model Insights", "ℹ️ About"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown('<div class="section-header">Model Configuration</div>', unsafe_allow_html=True)
    checkpoint = st.text_input("Checkpoint path", value="checkpoints/best_model.pt",
                                help="Path to your trained .pt file")
    n_frames   = st.slider("Video frames to sample", 4, 32, 16, step=4)
    show_heatmap = st.toggle("Show GradCAM heatmap", value=True)
    st.markdown("---")
    st.markdown('<div style="color:#475569;font-size:0.72rem;line-height:1.6;">© 2024 DeepShield Research<br>For academic use only.</div>', unsafe_allow_html=True)

# ── page routing ───────────────────────────────────────────────────────────────
page_key = page.split(" ", 1)[1].strip()

if page_key == "Home":
    from pages import home
    home.render()
elif page_key == "Image Detection":
    from pages import image_detection
    image_detection.render(checkpoint=checkpoint, show_heatmap=show_heatmap)
elif page_key == "Video Detection":
    from pages import video_detection
    video_detection.render(checkpoint=checkpoint, n_frames=n_frames)
elif page_key == "Batch Analysis":
    from pages import batch_analysis
    batch_analysis.render(checkpoint=checkpoint)
elif page_key == "Model Insights":
    from pages import model_insights
    model_insights.render()
elif page_key == "About":
    from pages import about
    about.render()
