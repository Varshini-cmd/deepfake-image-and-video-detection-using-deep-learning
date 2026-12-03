"""Video Detection Page"""

import streamlit as st
import os, sys, tempfile
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


@st.cache_resource(show_spinner=False)
def _load_predictor(ckpt):
    from utils.inference import DeepfakePredictor
    return DeepfakePredictor(checkpoint=ckpt if os.path.exists(ckpt) else None)


def _frame_timeline(scores: list):
    x = list(range(1, len(scores) + 1))
    colors = ["#ef4444" if s >= 0.5 else "#10b981" for s in scores]
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, x1=len(scores) + 1, y0=0.5, y1=0.5,
                  line=dict(color="#f59e0b", width=1.5, dash="dash"))
    fig.add_trace(go.Scatter(
        x=x, y=scores, mode="lines+markers",
        line=dict(color="#3b82f6", width=2),
        marker=dict(color=colors, size=8, line=dict(color="#0a0e1a", width=1)),
        fill="tozeroy",
        fillcolor="rgba(59,130,246,0.08)",
        name="Fake probability",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Frame", color="#64748b", gridcolor="#1e293b"),
        yaxis=dict(title="Fake Probability", range=[0, 1], color="#64748b",
                   gridcolor="#1e293b", tickformat=".0%"),
        height=280,
        margin=dict(l=40, r=20, t=20, b=40),
        font=dict(color="#f1f5f9"),
        showlegend=False,
    )
    return fig


def render(checkpoint: str = "checkpoints/best_model.pt", n_frames: int = 16):
    st.markdown("## 🎬 Video Deepfake Detection")
    st.markdown('<p style="color:#64748b;margin-top:-0.5rem;">Upload a video to detect temporal manipulation patterns.</p>',
                unsafe_allow_html=True)

    with st.spinner("Loading model…"):
        predictor = _load_predictor(checkpoint)

    uploaded = st.file_uploader(
        "Drop your video here",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:#475569;">
            <div style="font-size:3rem;">🎬</div>
            <div style="margin-top:0.5rem;">Upload a video to begin analysis</div>
        </div>""", unsafe_allow_html=True)
        return

    # save temp
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1])
    tmp.write(uploaded.read())
    tmp.close()
    video_path = tmp.name

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="section-header">Input Video</div>', unsafe_allow_html=True)
        st.video(video_path)
        st.markdown(f"""
        <div class="info-card" style="margin-top:0.75rem;">
            <div class="stat-row">
                <span class="stat-label">Filename</span>
                <span class="stat-value">{uploaded.name}</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">File size</span>
                <span class="stat-value">{uploaded.size / (1024*1024):.2f} MB</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Frames sampled</span>
                <span class="stat-value">{n_frames}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-header">Analysis</div>', unsafe_allow_html=True)
        with st.spinner(f"🔍 Extracting {n_frames} frames and analysing…"):
            result = predictor.predict_video(video_path, n_frames=n_frames)

        if "error" in result:
            st.error(result["error"])
            os.unlink(video_path)
            return

        label = result["label"]
        conf  = result["confidence"]
        icon  = "✅" if label == "REAL" else "🚨"
        cls   = "verdict-real" if label == "REAL" else "verdict-fake"

        st.markdown(f"""
        <div class="{cls}">
            <div class="verdict-text">{icon} {label}</div>
            <div class="verdict-conf">Confidence: {conf*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("Real probability",  f"{result['prob_real']*100:.1f}%")
        m2.metric("Fake probability",  f"{result['prob_fake']*100:.1f}%")

        scores = result.get("frame_scores", [])
        if scores:
            fake_frames = sum(1 for s in scores if s >= 0.5)
            st.markdown(f"""
            <div class="info-card" style="margin-top:0.75rem;">
                <div class="stat-row">
                    <span class="stat-label">Frames analysed</span>
                    <span class="stat-value">{len(scores)}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Frames flagged fake</span>
                    <span class="stat-value">{fake_frames} / {len(scores)}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Mean fake score</span>
                    <span class="stat-value">{np.mean(scores)*100:.1f}%</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Peak fake score</span>
                    <span class="stat-value">{max(scores)*100:.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # frame timeline
    if result.get("frame_scores"):
        st.markdown("---")
        st.markdown('<div class="section-header">Per-Frame Temporal Analysis</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(_frame_timeline(result["frame_scores"]), use_container_width=True)
        st.caption("Yellow dashed line = 50% decision threshold. "
                   "🔴 Red markers = frames classified as fake. "
                   "🟢 Green markers = frames classified as real.")

    os.unlink(video_path)
