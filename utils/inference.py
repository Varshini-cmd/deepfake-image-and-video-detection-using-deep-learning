"""
Inference Engine
- Single image / video prediction
- GradCAM heatmap overlay
- Ensemble confidence calibration
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Optional, Tuple, Dict, Union
import warnings
warnings.filterwarnings("ignore")

from models.deepfake_model import HybridDeepfakeDetector, build_model
from utils.face_detector   import (FaceDetector, preprocess_single_image,
                                    preprocess_video, estimate_quality)


# ─────────────────────────────────────────────
# GRAD-CAM  (hooks into Xception exit block)
# ─────────────────────────────────────────────
class GradCAM:
    def __init__(self, model: HybridDeepfakeDetector):
        self.model   = model
        self._fmaps: Optional[torch.Tensor] = None
        self._grads:  Optional[torch.Tensor] = None
        # hook into last conv-like layer of xception.exit
        target = model.xception.exit[-1].dw   # depthwise conv
        self._fh = target.register_forward_hook(self._fmap_hook)
        self._bh = target.register_full_backward_hook(self._grad_hook)

    def _fmap_hook(self, _, __, output):
        self._fmaps = output.detach()

    def _grad_hook(self, _, __, grad_out):
        self._grads = grad_out[0].detach()

    def generate(self, tensor: torch.Tensor, class_idx: int = 1) -> np.ndarray:
        """Generate Grad-CAM heatmap."""

        self.model.eval()

        with torch.enable_grad():
            tensor = tensor.to(self.model.device if hasattr(self.model, "device") else tensor.device)
            tensor = tensor.requires_grad_(True)

            logits = self.model(tensor)

            self.model.zero_grad()

            score = logits[0, class_idx]
            score.backward(retain_graph=True)

            if self._grads is None or self._fmaps is None:
                return np.zeros((224, 224), dtype=np.float32)

            weights = self._grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._fmaps).sum(dim=1).squeeze()

            cam = F.relu(cam)
            cam = cam.detach().cpu().numpy()

            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam = cv2.resize(cam, (224, 224))

        return cam

    def overlay(self, face_rgb: np.ndarray, cam: np.ndarray,
                alpha: float = 0.45) -> np.ndarray:
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        out  = (face_rgb.astype(float) * (1 - alpha) + heat.astype(float) * alpha)
        return np.clip(out, 0, 255).astype(np.uint8)

    def remove_hooks(self):
        self._fh.remove()
        self._bh.remove()


# ─────────────────────────────────────────────
# PREDICTOR
# ─────────────────────────────────────────────
class DeepfakePredictor:
    LABELS = {0: "REAL", 1: "FAKE"}

    def __init__(self, checkpoint: Optional[str] = None, device: str = "cpu"):
        self.device   = device
        self.model    = build_model(device)
        self.detector = FaceDetector(device=device)
        self.gradcam  = GradCAM(self.model)

        if checkpoint and os.path.exists(checkpoint):
            ckpt = torch.load(checkpoint, map_location=device)
            state = ckpt.get("model_state", ckpt)
            self.model.load_state_dict(state, strict=False)
            print(f"  Loaded checkpoint: {checkpoint}")
        else:
            print("  No checkpoint — using randomly initialised weights (demo mode).")

        self.model.eval()

    # ── image inference ───────────────────────────────────────────────────────
    def predict_image(self, img: Union[np.ndarray, Image.Image],
                  generate_heatmap: bool = True) -> Dict:
        if isinstance(img, Image.Image):
            img_np = np.array(img.convert("RGB"))
        else:
            img_np = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img

        # quality
        quality = estimate_quality(img_np)

        # face crop
        face = self.detector.detect_face(img_np)
        face_for_display = face if face is not None else cv2.resize(img_np, (224, 224))

        tensor = preprocess_single_image(img_np, self.detector).to(self.device)

        # ── forward (with grad for CAM) ──
        self.model.eval()
        tensor.requires_grad_(True)
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        label  = int(probs.argmax())
        conf   = float(probs[label])

        # GradCAM
        heatmap = None
        overlay = None
        if generate_heatmap:
            cam     = self.gradcam.generate(tensor, class_idx=label)
            heatmap = cam
            overlay = self.gradcam.overlay(face_for_display, cam)

        return {
            "label"      : self.LABELS[label],
            "label_id"   : label,
            "confidence" : conf,
            "prob_real"  : float(probs[0]),
            "prob_fake"  : float(probs[1]),
            "face_crop"  : face_for_display,
            "heatmap"    : heatmap,
            "overlay"    : overlay,
            "quality"    : quality,
            "face_found" : face is not None,
        }

    # ── video inference ───────────────────────────────────────────────────────
    @torch.no_grad()
    def predict_video(self, video_path: str,
                      n_frames: int = 16) -> Dict:
        tensor = preprocess_video(video_path, self.detector, n_frames=n_frames)

        if tensor is None:
            return {"error": "No faces detected in video."}

        tensor = tensor.to(self.device)
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=-1)[0].cpu().numpy()
        label  = int(probs.argmax())

        # per-frame scores for temporal plot
        frame_scores = []
        B, T, C, H, W = tensor.shape
        for t in range(T):
            frame_t = tensor[:, t:t+1, :, :, :]
            with torch.no_grad():
                lgt = self.model(frame_t)
                p   = F.softmax(lgt, dim=-1)[0, 1].item()
            frame_scores.append(p)

        return {
            "label"        : self.LABELS[label],
            "label_id"     : label,
            "confidence"   : float(probs[label]),
            "prob_real"    : float(probs[0]),
            "prob_fake"    : float(probs[1]),
            "frame_scores" : frame_scores,
            "n_frames"     : T,
        }

    # ── batch ─────────────────────────────────────────────────────────────────
    def predict_batch(self, paths: list, is_video: bool = False) -> list:
        results = []
        for p in paths:
            if is_video:
                results.append(self.predict_video(p))
            else:
                img = cv2.imread(p)
                results.append(self.predict_image(img, generate_heatmap=False))
        return results
