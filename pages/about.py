"""About Page"""

import streamlit as st


def render():
    st.markdown("## ℹ️ About DeepShield")

    st.markdown("""
    <div class="shield-hero">
        <div style="font-size:1.6rem;font-weight:700;color:#f1f5f9;margin-bottom:0.5rem;">
            Hybrid Deepfake Detection Framework
        </div>
        <div class="shield-sub">
            A novel multi-modal architecture combining face detection, spatial feature extraction,
            frequency domain analysis, and temporal modelling to achieve state-of-the-art
            deepfake detection accuracy across diverse manipulation types.
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📖 Methodology", "🔬 Technical Details", "📜 References"])

    with tab1:
        st.markdown("""
        ### Overview

        DeepShield addresses the deepfake detection problem through a four-stage pipeline
        that operates at both the spatial and temporal level:

        **Stage 1 — Face Detection (MTCNN)**
        Multi-Task Cascaded Convolutional Networks (MTCNN) employs a three-stage cascade
        (P-Net, R-Net, O-Net) to detect and align faces with sub-pixel precision.
        To handle low-quality, blurry, or partially occluded frames, the system applies
        contrast-enhancement and sharpness-boosting before detection, and falls back to
        Haar-cascade detectors when MTCNN returns no result.

        **Stage 2 — Dual Spatial Feature Extraction**
        Two complementary backbones extract forgery cues from aligned face crops:
        - *Xception* with Squeeze-and-Excitation channel attention captures high-level
          semantic artefacts (blending boundaries, colour inconsistencies).
        - *EfficientNet-B4* (pre-trained on ImageNet, fine-tuned) captures texture-level
          discrepancies that differ between generated and authentic faces.
        A dedicated *Frequency Branch* computes the FFT magnitude spectrum of each frame,
        exposing GAN-specific spectral fingerprints invisible to spatial networks.

        **Stage 3 — Transformer Fusion**
        The three feature streams (512 + 512 + 128 = 1152 dimensions) are concatenated into
        a token sequence and processed by a 2-layer Transformer Encoder with 8 attention
        heads. The self-attention mechanism learns which feature sources are most informative
        for each sample.

        **Stage 4 — Temporal Modelling (BiLSTM + Attention)**
        A bidirectional LSTM with multi-head self-attention models the sequence of per-frame
        tokens. Temporal inconsistencies — such as flickering blending masks or unnatural
        micro-expressions — are captured across the 16-frame window and aggregated into
        a final binary verdict.
        """)

    with tab2:
        st.markdown("""
        ### Key Implementation Choices

        | Choice | Detail |
        |---|---|
        | Face size | 224 × 224 (matches ImageNet pre-training resolution) |
        | Augmentation | Horizontal flip, rotation ±10°, colour jitter, random grayscale |
        | Loss function | Label-smoothing cross-entropy (ε = 0.1) to prevent over-confidence |
        | Optimiser | AdamW (lr = 1e-4, weight decay = 1e-4) |
        | LR schedule | Cosine annealing with 3-epoch linear warm-up |
        | Mixed precision | FP16 (torch.cuda.amp) for GPU training |
        | Class imbalance | Weighted random sampler balances real/fake at training time |
        | Early stopping | Patience = 7 epochs on validation AUC |
        | GradCAM | Hooked to the final depthwise conv layer of the Xception exit block |

        ### Low-Quality Image Handling
        The system applies the following cascade when a clear face is not detected:
        1. Run MTCNN on the original frame.
        2. Apply contrast boost (×1.5) + unsharp mask, re-run MTCNN.
        3. Run Haar cascade on the enhanced frame.
        4. Retry Haar at 2× upsampled resolution.
        5. Fall back to centre-crop of the full frame.

        This ensures a valid prediction is always returned, even for heavily compressed
        or motion-blurred inputs.
        """)

    with tab3:
        st.markdown("""
        ### Key References

        1. Rossler, A. et al. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images.*
           ICCV 2019.

        2. Li, Y. et al. (2020). *Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics.*
           CVPR 2020.

        3. Dolhansky, B. et al. (2020). *The DeepFake Detection Challenge (DFDC) Dataset.*
           arXiv:2006.07397.

        4. Chollet, F. (2017). *Xception: Deep Learning with Depthwise Separable Convolutions.*
           CVPR 2017.

        5. Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional
           Neural Networks.* ICML 2019.

        6. Zhang, K. et al. (2016). *Joint Face Detection and Alignment Using Multitask
           Cascaded Convolutional Networks.* IEEE SPL 2016.

        7. Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS 2017.

        8. Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation.

        9. Hu, J., Shen, L. & Sun, G. (2018). *Squeeze-and-Excitation Networks.* CVPR 2018.

        10. Zheng, Y. et al. (2021). *Exploring Temporal Coherence for More General Video
            Face Forgery Detection.* ICCV 2021.
        """)

    st.markdown("---")
    st.markdown("""
    <div class="info-card">
        <h4 style="color:#f59e0b;margin-top:0;">⚠️ Disclaimer</h4>
        <p style="color:#94a3b8;font-size:0.88rem;margin:0;">
        DeepShield is designed for research and academic purposes. No deepfake detector
        achieves perfect accuracy across all manipulation types and compression levels.
        Results should be interpreted alongside other evidence and not used as sole proof
        in legal or forensic contexts. The authors assume no liability for misuse.
        </p>
    </div>
    """, unsafe_allow_html=True)
