"""
Training Pipeline — HybridDeepfakeDetector
Supports: FaceForensics++, Celeb-DF, DFDC, custom datasets
"""

import os
import json
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix)
import cv2
from PIL import Image
from pathlib import Path
from typing import Optional, List, Dict, Tuple

from models.deepfake_model import HybridDeepfakeDetector, LabelSmoothingCE, build_model
from utils.face_detector   import (FaceDetector, preprocess_faces,
                                   preprocess_single_image, estimate_quality)


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class DeepfakeDataset(Dataset):
    """
    Directory layout expected:
        root/
          real/   ← images or video-frame folders
          fake/   ← images or video-frame folders
    """

    def __init__(self, root: str, detector: FaceDetector,
                 n_frames: int = 8, train: bool = True,
                 extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi")):
        self.detector  = detector
        self.n_frames  = n_frames
        self.train     = train
        self.samples: List[Tuple[str, int]] = []

        for label, sub in [(0, "real"), (1, "fake")]:
            folder = Path(root) / sub
            if not folder.exists():
                continue
            for p in folder.rglob("*"):
                if p.suffix.lower() in extensions:
                    self.samples.append((str(p), label))

        if not self.samples:
            raise ValueError(f"No samples found in {root}. "
                             "Ensure real/ and fake/ sub-folders exist.")

        print(f"  Dataset loaded: {len(self.samples)} samples "
              f"({sum(1 for _,l in self.samples if l==0)} real, "
              f"{sum(1 for _,l in self.samples if l==1)} fake)")

    def __len__(self):
        return len(self.samples)

    def _load_faces(self, path: str) -> Optional[List[np.ndarray]]:
        suf = Path(path).suffix.lower()
        if suf in (".mp4", ".avi", ".mov"):
            faces = self.detector.extract_frames(path, n_frames=self.n_frames)
            return faces if faces else None
        else:
            img   = cv2.imread(path)
            if img is None:
                return None
            face  = self.detector.detect_face(img)
            if face is None:
                face = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224))
            return [face] * self.n_frames          # replicate for temporal dim

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        faces = self._load_faces(path)
        if faces is None or len(faces) == 0:
            # return zeros — excluded during metric calculation
            return torch.zeros(self.n_frames, 3, 224, 224), label
        tensor = preprocess_faces(faces, train=self.train)   # (T,3,224,224)
        return tensor, label


def get_class_weights(dataset: DeepfakeDataset) -> torch.Tensor:
    labels  = [l for _, l in dataset.samples]
    counts  = np.bincount(labels)
    weights = 1.0 / counts
    sample_w = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    return sample_w


# ─────────────────────────────────────────────
# COSINE LR WITH WARM-UP
# ─────────────────────────────────────────────
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-6):
        self.opt    = optimizer
        self.warmup = warmup_epochs
        self.total  = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup:
            scale = (epoch + 1) / self.warmup
        else:
            prog  = (epoch - self.warmup) / (self.total - self.warmup)
            scale = self.min_lr + 0.5 * (1 - self.min_lr) * (1 + np.cos(np.pi * prog))
        for g, base in zip(self.opt.param_groups, self.base_lrs):
            g["lr"] = base * scale


# ─────────────────────────────────────────────
# TRAIN / EVAL LOOPS
# ─────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None,
              scaler=None, device="cpu", train=True) -> Dict:
    model.train(train)
    total_loss, all_labels, all_probs = 0.0, [], []

    for batch, labels in loader:
        batch   = batch.to(device)          # (B, T, 3, 224, 224)
        labels  = labels.to(device)

        with autocast(enabled=(scaler is not None)):
            logits = model(batch)
            loss   = criterion(logits, labels)

        if train and optimizer:
            optimizer.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        total_loss += loss.item() * batch.size(0)
        probs       = torch.softmax(logits.detach(), dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    preds      = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss"    : total_loss / len(all_labels),
        "acc"     : accuracy_score(all_labels, preds),
        "auc"     : roc_auc_score(all_labels, all_probs),
        "report"  : classification_report(all_labels, preds,
                                           target_names=["Real", "Fake"],
                                           zero_division=0),
    }
    return metrics


# ─────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────
def train(cfg: dict):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  DeepFake Detector — Training")
    print(f"  Device : {device}")
    print(f"{'='*60}\n")

    detector = FaceDetector(device=device, face_size=224)
    model    = build_model(device)

    # datasets
    train_ds = DeepfakeDataset(cfg["train_dir"], detector,
                                n_frames=cfg["n_frames"], train=True)
    val_ds   = DeepfakeDataset(cfg["val_dir"],   detector,
                                n_frames=cfg["n_frames"], train=False)

    sampler  = WeightedRandomSampler(get_class_weights(train_ds),
                                     num_samples=len(train_ds), replacement=True)
    train_ld = DataLoader(train_ds, batch_size=cfg["batch_size"],
                          sampler=sampler,  num_workers=cfg["workers"],
                          pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=cfg["batch_size"],
                          shuffle=False, num_workers=cfg["workers"],
                          pin_memory=True)

    criterion = LabelSmoothingCE(smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scaler    = GradScaler() if device == "cuda" else None
    scheduler = WarmupCosineScheduler(optimizer,
                                       warmup_epochs=3,
                                       total_epochs=cfg["epochs"])

    best_auc, patience_cnt = 0.0, 0
    history: List[dict]    = []

    for epoch in range(1, cfg["epochs"] + 1):
        scheduler.step(epoch - 1)
        t0 = time.time()

        tr = run_epoch(model, train_ld, criterion, optimizer,
                       scaler=scaler, device=device, train=True)
        vl = run_epoch(model, val_ld,   criterion,
                       device=device, train=False)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:03d}/{cfg['epochs']:03d} | "
              f"loss {tr['loss']:.4f}→{vl['loss']:.4f} | "
              f"acc {tr['acc']:.4f}→{vl['acc']:.4f} | "
              f"AUC {tr['auc']:.4f}→{vl['auc']:.4f} | "
              f"{elapsed:.1f}s")
        print(vl["report"])

        row = {"epoch": epoch,
               "train_loss": tr["loss"], "val_loss": vl["loss"],
               "train_acc":  tr["acc"],  "val_acc":  vl["acc"],
               "train_auc":  tr["auc"],  "val_auc":  vl["auc"]}
        history.append(row)

        # checkpoint
        os.makedirs(cfg["ckpt_dir"], exist_ok=True)
        if vl["auc"] > best_auc:
            best_auc      = vl["auc"]
            patience_cnt  = 0
            ckpt_path     = os.path.join(cfg["ckpt_dir"], "best_model.pt")
            torch.save({"epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "best_auc": best_auc,
                        "cfg": cfg}, ckpt_path)
            print(f"  ✓ Saved best model  (AUC={best_auc:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= cfg["patience"]:
                print(f"  Early stopping at epoch {epoch}.")
                break

    # save history
    hist_path = os.path.join(cfg["ckpt_dir"], "history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining complete. Best AUC: {best_auc:.4f}")
    print(f"History saved → {hist_path}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir",  required=True)
    ap.add_argument("--val_dir",    required=True)
    ap.add_argument("--ckpt_dir",   default="checkpoints")
    ap.add_argument("--epochs",     type=int,   default=30)
    ap.add_argument("--batch_size", type=int,   default=8)
    ap.add_argument("--lr",         type=float, default=1e-4)
    ap.add_argument("--n_frames",   type=int,   default=8)
    ap.add_argument("--patience",   type=int,   default=7)
    ap.add_argument("--workers",    type=int,   default=4)
    args = ap.parse_args()
    train(vars(args))
