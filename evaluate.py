"""
Evaluation Script
Computes Accuracy, AUC-ROC, AP, F1, Confusion Matrix on a held-out test set.
"""

import os, sys, argparse, json
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, roc_curve
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from utils.inference   import DeepfakePredictor
from utils.face_detector import FaceDetector
from train import DeepfakeDataset


def evaluate(args):
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = DeepfakePredictor(checkpoint=args.checkpoint, device=device)
    detector  = FaceDetector(device=device)

    from torch.utils.data import DataLoader
    ds = DeepfakeDataset(args.test_dir, detector,
                          n_frames=args.n_frames, train=False)
    ld = DataLoader(ds, batch_size=args.batch_size,
                    shuffle=False, num_workers=2)

    all_labels, all_probs = [], []
    predictor.model.eval()
    with torch.no_grad():
        for batch, labels in ld:
            batch  = batch.to(device)
            import torch.nn.functional as F
            logits = predictor.model(batch)
            probs  = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    preds      = (all_probs >= 0.5).astype(int)

    acc  = accuracy_score(all_labels, preds)
    auc  = roc_auc_score(all_labels, all_probs)
    ap   = average_precision_score(all_labels, all_probs)
    rep  = classification_report(all_labels, preds, target_names=["Real", "Fake"])
    cm   = confusion_matrix(all_labels, preds)

    print(f"\n{'='*55}")
    print(f"  Evaluation Results")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  Avg. Prec.: {ap:.4f}")
    print(f"\n{rep}")
    print(f"  Confusion Matrix:\n{cm}")

    # plots
    os.makedirs(args.out_dir, exist_ok=True)

    # ROC curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#3b82f6", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Real","Fake"]); ax.set_yticklabels(["Real","Fake"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    metrics = {"accuracy": acc, "auc": auc, "average_precision": ap}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nPlots + metrics saved → {args.out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir",   required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir",    default="eval_output")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_frames",   type=int, default=8)
    evaluate(ap.parse_args())
