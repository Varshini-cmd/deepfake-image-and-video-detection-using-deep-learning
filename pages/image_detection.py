"""Image Detection Page"""

import streamlit as st
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import io, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


@st.cache_resource(show_spinner=False)
def _load_predictor(ckpt):
    from utils.inference import DeepfakePredictor
    return DeepfakePredictor(checkpoint=ckpt if os.path.exists(ckpt) else None)


def _confidence_gauge(conf: float, label: str):
    color = "#ef4444" if label == "FAKE" else "#10b981"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(conf * 100, 1),
        number={"suffix": "%", "font": {"color": color, "size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": color},
            "bgcolor": "#1a2235",
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 50],  "color": "rgba(16,185,129,0.08)"},
                {"range": [50, 100],"color": "rgba(239,68,68,0.08)"},
            ],
            "threshold": {
                "line": {"color": "#f59e0b", "width": 3},
                "thickness": 0.8,
                "value": 50,
            },
        },
        title={"text": "Confidence", "font": {"color": "#94a3b8", "size": 14}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
        font={"color": "#f1f5f9"},
    )
    return fig


def _prob_bar(prob_real: float, prob_fake: float):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[prob_real * 100], y=[""],
        orientation="h", name="Real",
        marker_color="#10b981",
        text=[f"Real {prob_real*100:.1f}%"],
        textposition="inside",
    ))
    fig.add_trace(go.Bar(
        x=[prob_fake * 100], y=[""],
        orientation="h", name="Fake",
        marker_color="#ef4444",
        text=[f"Fake {prob_fake*100:.1f}%"],
        textposition="inside",
    ))
    fig.update_layout(
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 100], showgrid=False, visible=False),
        yaxis=dict(showgrid=False, visible=False),
        showlegend=False,
        height=70,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig


def render(checkpoint: str = "checkpoints/best_model.pt", show_heatmap: bool = True):
    st.markdown("## 🖼️ Image Deepfake Detection")
    st.markdown('<p style="color:#64748b;margin-top:-0.5rem;">Upload a face image to analyse its authenticity.</p>',
                unsafe_allow_html=True)

    with st.spinner("Loading model…"):
        predictor = _load_predictor(checkpoint)

    uploaded = st.file_uploader(
        "Drop your image here",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:#475569;">
            <div style="font-size:3rem;">🖼️</div>
            <div style="margin-top:0.5rem;">Upload an image to begin analysis</div>
        </div>""", unsafe_allow_html=True)
        return

    img_pil = Image.open(uploaded).convert("RGB")
    img_np  = np.array(img_pil)

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="section-header">Input Image</div>', unsafe_allow_html=True)
        st.image(img_pil, use_column_width=True)
        info = f"""
        <div class="info-card" style="margin-top:0.75rem;">
            <div class="stat-row">
                <span class="stat-label">Dimensions</span>
                <span class="stat-value">{img_np.shape[1]} × {img_np.shape[0]}</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Channels</span>
                <span class="stat-value">RGB</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">File size</span>
                <span class="stat-value">{uploaded.size / 1024:.1f} KB</span>
            </div>
        </div>
        """
        st.markdown(info, unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-header">Analysis</div>', unsafe_allow_html=True)
        with st.spinner("🔍 Analysing…"):
            result = predictor.predict_image(img_np, generate_heatmap=show_heatmap)

        label = result["label"]
        conf  = result["confidence"]
        q     = result["quality"]

        # verdict banner
        cls   = "verdict-real" if label == "REAL" else "verdict-fake"
        icon  = "✅" if label == "REAL" else "🚨"
        st.markdown(f"""
        <div class="{cls}">
            <div class="verdict-text">{icon} {label}</div>
            <div class="verdict-conf">Confidence: {conf*100:.2f}%  ·  {q['quality_tag']} quality image</div>
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(_confidence_gauge(conf, label), use_container_width=True)
        st.plotly_chart(_prob_bar(result["prob_real"], result["prob_fake"]),
                        use_container_width=True)

        # quality
        face_tag = "✔ Detected" if result["face_found"] else "⚠ Estimated (no clear face)"
        st.markdown(f"""
        <div class="info-card">
            <div class="stat-row">
                <span class="stat-label">Face detection</span>
                <span class="stat-value">{face_tag}</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Sharpness (Laplacian)</span>
                <span class="stat-value">{q['sharpness']}</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Brightness</span>
                <span class="stat-value">{q['brightness']}</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Contrast (std)</span>
                <span class="stat-value">{q['contrast']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── GradCAM ──
    if show_heatmap and result.get("overlay") is not None:
        st.markdown("---")
        st.markdown('<div class="section-header">GradCAM Explainability</div>',
                    unsafe_allow_html=True)
        h1, h2, h3 = st.columns(3)
        with h1:
            st.markdown("**Face Crop**")
            st.image(result["face_crop"], use_column_width=True)
        with h2:
            st.markdown("**Attention Heatmap**")
            heat_img = (result["heatmap"] * 255).astype("uint8")
            import cv2
            heat_col = cv2.applyColorMap(heat_img, cv2.COLORMAP_JET)
            heat_col = cv2.cvtColor(heat_col, cv2.COLOR_BGR2RGB)
            st.image(heat_col, use_column_width=True)
        with h3:
            st.markdown("**Overlay**")
            st.image(result["overlay"], use_column_width=True)

        st.info("🔴 Red regions = areas the model found most suspicious. "
                "🔵 Blue regions = areas with low manipulation probability.")
