"""
DeepFake Detection Model Architecture
Hybrid: MTCNN Face Detection → Xception + EfficientNet Feature Extraction → LSTM Temporal Analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import timm
import numpy as np
from typing import Optional, Tuple, List


# ─────────────────────────────────────────────
# 1.  SQUEEZE-AND-EXCITATION CHANNEL ATTENTION
# ─────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


# ─────────────────────────────────────────────
# 2.  XCEPTION BRANCH  (custom depthwise block)
# ─────────────────────────────────────────────
class SeparableConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel, stride=stride,
                            padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.pw(self.dw(x))), inplace=True)


class XceptionBlock(nn.Module):
    def __init__(self, in_ch, out_ch, reps=3, stride=1, start_relu=True):
        super().__init__()
        layers = []
        for i in range(reps):
            layers += [SeparableConv2d(in_ch if i == 0 else out_ch, out_ch)]
        if stride > 1:
            layers += [nn.MaxPool2d(3, stride=stride, padding=1)]
        self.branch = nn.Sequential(*layers)
        self.skip   = (nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch or stride > 1 else nn.Identity())
        self.se = SEBlock(out_ch)

    def forward(self, x):
        return F.relu(self.se(self.branch(x)) + self.skip(x), inplace=True)


class XceptionFeatureExtractor(nn.Module):
    """Lightweight Xception backbone tuned for face forgery cues."""
    def __init__(self, feat_dim: int = 512):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            XceptionBlock(64,  128, stride=2),
            XceptionBlock(128, 256, stride=2),
            XceptionBlock(256, 512, stride=2),
            XceptionBlock(512, 728, stride=2),
        )
        self.middle = nn.Sequential(*[XceptionBlock(728, 728) for _ in range(4)])
        self.exit   = nn.Sequential(
            XceptionBlock(728, 1024, stride=2),
            SeparableConv2d(1024, 1536),
            SeparableConv2d(1536, 2048),
        )
        self.pool    = nn.AdaptiveAvgPool2d(1)
        self.project = nn.Sequential(
            nn.Linear(2048, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.entry(x)
        x = self.blocks(x)
        x = self.middle(x)
        x = self.exit(x)
        x = self.pool(x).flatten(1)
        return self.project(x)


# ─────────────────────────────────────────────
# 3.  EFFICIENTNET BRANCH
# ─────────────────────────────────────────────
class EfficientNetFeatureExtractor(nn.Module):
    def __init__(self, feat_dim: int = 512, variant: str = "efficientnet_b4"):
        super().__init__()
        self.backbone = timm.create_model(variant, pretrained=True,
                                          num_classes=0, global_pool="avg")
        in_dim = self.backbone.num_features
        self.project = nn.Sequential(
            nn.Linear(in_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.project(self.backbone(x))


# ─────────────────────────────────────────────
# 4.  MULTI-SCALE FREQUENCY ANALYSER
# ─────────────────────────────────────────────
class FrequencyBranch(nn.Module):
    """Detects GAN-specific spectral artefacts that survive JPEG compression."""
    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(8),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 64, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) → grayscale FFT magnitude
        gray = x.mean(dim=1, keepdim=True)
        fft  = torch.fft.fftshift(torch.fft.fft2(gray))
        mag  = torch.log1p(torch.abs(fft))
        # normalise per-sample
        mag  = (mag - mag.mean()) / (mag.std() + 1e-8)
        return self.fc(self.conv(mag))


# ─────────────────────────────────────────────
# 5.  CROSS-MODAL FUSION WITH TRANSFORMER
# ─────────────────────────────────────────────
class FusionTransformer(nn.Module):
    def __init__(self, dim: int, heads: int = 8, depth: int = 2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                                           dim_feedforward=dim * 4,
                                           dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:   # (B, T, D)
        return self.norm(self.enc(tokens))


# ─────────────────────────────────────────────
# 6.  TEMPORAL LSTM HEAD  (for video sequences)
# ─────────────────────────────────────────────
class TemporalLSTM(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512,
                 layers: int = 2, num_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, layers,
                            batch_first=True, dropout=0.3,
                            bidirectional=True)
        self.attn = nn.MultiheadAttention(hidden * 2, num_heads=8,
                                          dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 256),
            nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, D)
        out, _ = self.lstm(x)
        att, _ = self.attn(out, out, out)
        out     = self.norm(out + att)
        pooled  = out.mean(dim=1)                          # temporal mean-pool
        return self.head(pooled)


# ─────────────────────────────────────────────
# 7.  COMPLETE HYBRID DEEPFAKE DETECTOR
# ─────────────────────────────────────────────
class HybridDeepfakeDetector(nn.Module):
    """
    Pipeline
    --------
    Input (B, T, 3, H, W)  ← T frames (T=1 for images)
      │
      ├── XceptionFeatureExtractor    → (B, T, 512)
      ├── EfficientNetB4 branch       → (B, T, 512)
      └── FrequencyBranch             → (B, T, 128)
      │
      FusionTransformer               → (B, T, 1152)
      │
      TemporalLSTM (BiLSTM + Attn)   → (B, 2)
    """

    def __init__(self,
                 xception_dim: int = 512,
                 effnet_dim:   int = 512,
                 freq_dim:     int = 128,
                 lstm_hidden:  int = 512,
                 num_classes:  int = 2):
        super().__init__()
        self.xception = XceptionFeatureExtractor(xception_dim)
        self.effnet   = EfficientNetFeatureExtractor(effnet_dim)
        self.freq     = FrequencyBranch(freq_dim)

        fused_dim = xception_dim + effnet_dim + freq_dim    # 1152
        self.fusion = FusionTransformer(dim=fused_dim, heads=8, depth=2)
        self.lstm   = TemporalLSTM(fused_dim, lstm_hidden, num_classes=num_classes)

    # ── per-frame encoding ──────────────────────────────────
    def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """frame: (B, 3, H, W)  → (B, fused_dim)"""
        xf  = self.xception(frame)
        ef  = self.effnet(frame)
        ff  = self.freq(frame)
        tok = torch.cat([xf, ef, ff], dim=-1)              # (B, 1152)
        return tok

    # ── full forward ────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, 3, H, W)
        returns logits (B, 2)
        """
        B, T, C, H, W = x.shape
        frames = x.view(B * T, C, H, W)
        tokens = self.encode_frame(frames).view(B, T, -1)   # (B, T, 1152)
        tokens = self.fusion(tokens)                         # (B, T, 1152)
        logits = self.lstm(tokens)                           # (B, 2)
        return logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (labels, probabilities)."""
        self.eval()
        logits  = self.forward(x)
        probs   = F.softmax(logits, dim=-1).cpu().numpy()
        labels  = probs.argmax(axis=1)
        return labels, probs


# ─────────────────────────────────────────────
# 8.  LABEL-SMOOTHING LOSS
# ─────────────────────────────────────────────
class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            smooth = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        return -(smooth * log_probs).sum(dim=-1).mean()


# ─────────────────────────────────────────────
# 9.  MODEL FACTORY
# ─────────────────────────────────────────────
def build_model(device: str = "cpu") -> HybridDeepfakeDetector:
    model = HybridDeepfakeDetector()
    return model.to(device)


if __name__ == "__main__":
    dev   = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(dev)
    dummy = torch.randn(2, 8, 3, 224, 224).to(dev)          # 2 videos, 8 frames
    out   = model(dummy)
    print(f"Output shape : {out.shape}")                     # (2, 2)
    total = sum(p.numel() for p in model.parameters())
    print(f"Total params : {total:,}")
