"""Batch Analysis Page"""

import streamlit as st
import os, sys, tempfile, time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


@st.cache_resource(show_spinner=False)
def _load_predictor(ckpt):
    from utils.inference import DeepfakePredictor
    return DeepfakePredictor(checkpoint=ckpt if os.path.exists(ckpt) else None)


def render(checkpoint: str = "checkpoints/best_model.pt"):
    st.markdown("## 📊 Batch Analysis")
    st.markdown('<p style="color:#64748b;margin-top:-0.5rem;">Analyse multiple images at once and export results.</p>',
                unsafe_allow_html=True)

    with st.spinner("Loading model…"):
        predictor = _load_predictor(checkpoint)

    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if not uploaded_files:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:#475569;">
            <div style="font-size:3rem;">📂</div>
            <div style="margin-top:0.5rem;">Upload multiple images to run batch analysis</div>
        </div>""", unsafe_allow_html=True)
        return

    if st.button(f"🚀 Analyse {len(uploaded_files)} images"):
        results = []
        progress = st.progress(0, text="Starting…")
        thumbs   = []

        for i, f in enumerate(uploaded_files):
            progress.progress((i + 1) / len(uploaded_files),
                              text=f"Processing {f.name} ({i+1}/{len(uploaded_files)})…")
            img = Image.open(f).convert("RGB")
            thumbs.append(img.resize((80, 80)))
            r   = predictor.predict_image(np.array(img), generate_heatmap=False)
            results.append({
                "Filename"     : f.name,
                "Verdict"      : r["label"],
                "Confidence %"  : round(r["confidence"] * 100, 2),
                "Prob Real %"   : round(r["prob_real"] * 100, 2),
                "Prob Fake %"   : round(r["prob_fake"] * 100, 2),
                "Face Found"    : "Yes" if r["face_found"] else "No",
                "Sharpness"     : r["quality"]["sharpness"],
                "Quality"       : r["quality"]["quality_tag"],
            })

        progress.empty()
        df = pd.DataFrame(results)

        # ── summary metrics ──
        n_fake = (df["Verdict"] == "FAKE").sum()
        n_real = (df["Verdict"] == "REAL").sum()
        avg_conf = df["Confidence %"].mean()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total analysed", len(df))
        s2.metric("Detected FAKE",  n_fake,  delta_color="inverse")
        s3.metric("Detected REAL",  n_real)
        s4.metric("Avg confidence", f"{avg_conf:.1f}%")

        st.markdown("---")

        # ── pie chart ──
        col_chart, col_table = st.columns([1, 2], gap="large")
        with col_chart:
            pie = go.Figure(go.Pie(
                labels=["REAL", "FAKE"],
                values=[n_real, n_fake],
                marker_colors=["#10b981", "#ef4444"],
                hole=0.55,
                textfont_size=14,
            ))
            pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f1f5f9"),
                showlegend=True,
                height=280,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(font=dict(color="#94a3b8")),
            )
            st.plotly_chart(pie, use_container_width=True)

        with col_table:
            st.dataframe(
                df.style.applymap(
                    lambda v: "color:#ef4444;font-weight:600" if v == "FAKE"
                    else "color:#10b981;font-weight:600",
                    subset=["Verdict"]
                ),
                use_container_width=True,
                height=280,
            )

        # ── confidence distribution ──
        st.markdown('<div class="section-header">Confidence Distribution</div>',
                    unsafe_allow_html=True)
        hist = px.histogram(
            df, x="Confidence %", color="Verdict",
            color_discrete_map={"REAL": "#10b981", "FAKE": "#ef4444"},
            nbins=20, barmode="overlay",
        )
        hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(color="#64748b", gridcolor="#1e293b"),
            yaxis=dict(color="#64748b", gridcolor="#1e293b"),
            font=dict(color="#f1f5f9"),
            height=220,
            margin=dict(l=40, r=20, t=10, b=40),
            legend=dict(font=dict(color="#94a3b8")),
        )
        st.plotly_chart(hist, use_container_width=True)

        # ── CSV export ──
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Results CSV", csv,
                           file_name="deepshield_batch_results.csv",
                           mime="text/csv")
