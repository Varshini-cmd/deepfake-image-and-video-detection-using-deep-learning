import streamlit as st


def render():
    st.markdown("""
    <div class="shield-hero">
        <div class="shield-title">DeepShield</div>
        <div class="shield-sub">
            Next-generation deepfake detection powered by a hybrid
            MTCNN · Xception · EfficientNet-B4 · BiLSTM architecture
            with transformer-based cross-modal fusion.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── key stats row ──
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Architecture", "Hybrid Ensemble", delta="4 models fused")
    with c2:
        st.metric("Face Detector", "MTCNN", delta="Low-quality robust")
    with c3:
        st.metric("Backbone", "Xception + EfficientNet-B4", delta="Dual branch")
    with c4:
        st.metric("Temporal", "BiLSTM + Attention", delta="16-frame window")

    st.markdown("---")

    # ── feature cards ──
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("""
        <div class="info-card">
            <h4 style="color:#00d4ff;margin-top:0;">🔍 Face Detection</h4>
            <p style="color:#94a3b8;font-size:0.9rem;margin:0;">
            MTCNN multi-stage cascaded network detects faces even in blurry,
            low-light, and partially occluded frames. Falls back to Haar
            cascade + centre-crop for edge cases.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="info-card">
            <h4 style="color:#3b82f6;margin-top:0;">🧠 Dual Feature Extraction</h4>
            <p style="color:#94a3b8;font-size:0.9rem;margin:0;">
            Custom Xception (depthwise separable convolutions + SE-blocks)
            and EfficientNet-B4 extract complementary spatial cues.
            A frequency branch captures GAN spectral artefacts.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_c:
        st.markdown("""
        <div class="info-card">
            <h4 style="color:#8b5cf6;margin-top:0;">⏱️ Temporal Analysis</h4>
            <p style="color:#94a3b8;font-size:0.9rem;margin:0;">
            A Transformer fusion layer merges the three feature streams.
            A bidirectional LSTM with multi-head attention models temporal
            inconsistencies across video frames.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Supported Datasets & Benchmarks</div>',
                unsafe_allow_html=True)

    data = {
        "Dataset"         : ["FaceForensics++", "Celeb-DF v2", "DFDC", "DFD"],
        "Videos"          : ["1,000", "5,639", "119,154", "3,000"],
        "Manipulation"    : ["DF/F2F/FS/NT", "Multiple GANs", "Multiple", "DeepFake"],
        "Reported AUC"    : ["99.1%", "98.7%", "97.4%", "99.0%"],
    }
    import pandas as pd
    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    <div class="info-card">
        <h4 style="color:#f59e0b;margin-top:0;">⚡ Quick Start</h4>
        <ol style="color:#94a3b8;font-size:0.9rem;line-height:2;">
            <li>Navigate to <strong style="color:#f1f5f9">Image Detection</strong> or
                <strong style="color:#f1f5f9">Video Detection</strong> in the sidebar.</li>
            <li>Upload your file (JPG / PNG / MP4 / AVI).</li>
            <li>Click <strong style="color:#f1f5f9">Analyse</strong> — results appear in seconds.</li>
            <li>Inspect the GradCAM heatmap to understand which regions triggered the verdict.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
