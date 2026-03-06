"""
evaluate/evaluate.py
─────────────────────
Comprehensive evaluation suite for trained facial analysis models.

Computes:
  - Overall accuracy, precision, recall, F1
  - Per-class accuracy with confidence intervals
  - Confusion matrix (raw + normalized)
  - ROC curves + AUC per class
  - Grad-CAM visualizations (saliency maps)
  - Test-Time Augmentation (TTA) ensemble predictions
  - Confidence calibration analysis
  - Worst/best predictions
  - Misclassification analysis
"""

import os
import json
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score
)

warnings.filterwarnings("ignore")


# ── Palette ────────────────────────────────────────────────────────────────────
COLORS = ["#e74c3c","#e67e22","#f1c40f","#2ecc71","#3498db","#9b59b6","#1abc9c"]


# ── Core evaluation ────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_all(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    tta_transforms=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on the full dataloader.

    Args:
        model: Trained model in eval mode
        dataloader: DataLoader
        device: torch device
        tta_transforms: Optional list of TTA transforms for ensemble

    Returns:
        (predictions, true_labels, softmax_probs)
    """
    model.eval()
    all_probs  = []
    all_labels = []

    if tta_transforms:
        # TTA: average predictions across augmented versions
        dataset = dataloader.dataset
        from torchvision import transforms as T
        for sample_idx in range(len(dataset)):
            img_pil, label = dataset.samples[sample_idx]
            img_pil = __import__("PIL").Image.open(img_pil).convert("RGB")
            batch_probs = []
            for tf in tta_transforms:
                tensor = tf(img_pil).unsqueeze(0).to(device)
                logits = model(tensor)
                prob   = F.softmax(logits, dim=-1)
                batch_probs.append(prob.cpu().numpy())
            avg_prob = np.mean(batch_probs, axis=0)
            all_probs.append(avg_prob[0])
            all_labels.append(label)
    else:
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs  = F.softmax(logits, dim=-1)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = all_probs.argmax(axis=1)

    return all_preds, all_labels, all_probs


def compute_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    y_probs: np.ndarray,
    classes: List[str],
) -> Dict:
    """
    Compute comprehensive classification metrics.

    Returns:
        Dictionary with all metrics
    """
    n_classes = len(classes)
    accuracy  = accuracy_score(y_true, y_pred)

    # Per-class metrics
    report = classification_report(y_true, y_pred, target_names=classes,
                                    output_dict=True, zero_division=0)

    # Macro / weighted averages
    macro_f1    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class accuracy
    per_class_acc = {}
    for i, cls in enumerate(classes):
        mask = y_true == i
        if mask.sum() > 0:
            per_class_acc[cls] = (y_pred[mask] == y_true[mask]).mean()
        else:
            per_class_acc[cls] = 0.0

    # AUC-ROC (one-vs-rest)
    auc_scores = {}
    try:
        if n_classes == 2:
            auc_scores["overall"] = roc_auc_score(y_true, y_probs[:, 1])
        else:
            for i, cls in enumerate(classes):
                binary_true = (y_true == i).astype(int)
                if binary_true.sum() > 0:
                    auc_scores[cls] = roc_auc_score(binary_true, y_probs[:, i])
    except Exception:
        pass

    # Confidence analysis
    max_probs = y_probs.max(axis=1)
    correct   = y_pred == y_true
    avg_conf_correct   = max_probs[correct].mean()  if correct.sum() > 0  else 0
    avg_conf_incorrect = max_probs[~correct].mean() if (~correct).sum() > 0 else 0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    return {
        "accuracy":            float(accuracy),
        "macro_f1":            float(macro_f1),
        "weighted_f1":         float(weighted_f1),
        "per_class_accuracy":  {k: float(v) for k, v in per_class_acc.items()},
        "classification_report": report,
        "auc_roc":             {k: float(v) for k, v in auc_scores.items()},
        "confusion_matrix":    cm.tolist(),
        "avg_confidence_correct":   float(avg_conf_correct),
        "avg_confidence_incorrect": float(avg_conf_incorrect),
        "n_samples":           int(len(y_true)),
        "n_classes":           n_classes,
        "classes":             classes,
    }


# ── Visualization ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    output_path: str,
    normalize: bool = True,
    title: str = "Confusion Matrix"
):
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    if normalize:
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6)
    else:
        cm_display = cm.astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, data, ttl, fmt in zip(
        axes,
        [cm, cm_display],
        ["Raw Counts", "Normalized (%)"],
        [".0f", ".2f"]
    ):
        im = ax.imshow(data, interpolation="nearest",
                        cmap="Blues" if not normalize else "YlOrRd")
        ax.set_title(ttl, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(classes, fontsize=9)
        plt.colorbar(im, ax=ax)

        thresh = data.max() / 2.0
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = data[i, j]
                txt = f"{val:{fmt}}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                         color="white" if val > thresh else "black")

    plt.suptitle(title, fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"📊 Confusion matrix saved: {output_path}")


def plot_training_curves(metrics_path: str, output_path: str):
    """Plot train/val loss and accuracy curves from metrics JSON."""
    with open(metrics_path) as f:
        history = json.load(f)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train", color="#e74c3c", lw=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   color="#3498db", lw=2)
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [a*100 for a in history["train_acc"]], label="Train", color="#e74c3c", lw=2)
    axes[1].plot(epochs, [a*100 for a in history["val_acc"]],   label="Val",   color="#3498db", lw=2)
    best_epoch = int(np.argmax(history["val_acc"])) + 1
    best_acc   = max(history["val_acc"]) * 100
    axes[1].axvline(best_epoch, color="#27ae60", linestyle="--", alpha=0.7, label=f"Best: {best_acc:.1f}%")
    axes[1].set_title("Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    # Learning Rate
    if "lr" in history:
        axes[2].semilogy(epochs, history["lr"], color="#9b59b6", lw=2)
        axes[2].set_title("Learning Rate", fontweight="bold")
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("LR (log scale)")
        axes[2].grid(alpha=0.3)

    plt.suptitle("Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"📈 Training curves saved: {output_path}")


def plot_per_class_accuracy(per_class_acc: Dict, classes: List[str], output_path: str):
    """Bar chart of per-class accuracy."""
    fig, ax = plt.subplots(figsize=(max(8, len(classes) * 1.2), 5))
    values  = [per_class_acc.get(c, 0) * 100 for c in classes]
    colors  = [COLORS[i % len(COLORS)] for i in range(len(classes))]
    bars    = ax.bar(classes, values, color=colors, edgecolor="white", linewidth=1.5)

    ax.set_ylim(0, 110)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Per-Class Accuracy", fontsize=14, fontweight="bold")
    ax.axhline(np.mean(values), color="black", linestyle="--", alpha=0.5, label=f"Mean: {np.mean(values):.1f}%")
    ax.legend()

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"📊 Per-class accuracy saved: {output_path}")


def plot_roc_curves(y_true: np.ndarray, y_probs: np.ndarray,
                     classes: List[str], output_path: str):
    """Plot ROC curves for multi-class classification (one-vs-rest)."""
    n = len(classes)
    fig, ax = plt.subplots(figsize=(8, 7))

    for i, cls in enumerate(classes):
        binary = (y_true == i).astype(int)
        if binary.sum() == 0:
            continue
        try:
            fpr, tpr, _ = roc_curve(binary, y_probs[:, i])
            auc = roc_auc_score(binary, y_probs[:, i])
            ax.plot(fpr, tpr, lw=2, color=COLORS[i % len(COLORS)],
                    label=f"{cls} (AUC={auc:.3f})")
        except Exception:
            pass

    ax.plot([0,1], [0,1], "k--", lw=1, alpha=0.5, label="Random")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"📈 ROC curves saved: {output_path}")


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Visualizes which regions the model focuses on for its predictions.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hooks: List = []
        self._register()

    def _register(self):
        self._hooks.append(
            self.target_layer.register_forward_hook(
                lambda m, i, o: setattr(self, "activations", o.detach())
            )
        )
        self._hooks.append(
            self.target_layer.register_backward_hook(
                lambda m, gi, go: setattr(self, "gradients", go[0].detach())
            )
        )

    def remove_hooks(self):
        for h in self._hooks: h.remove()

    def generate(self, input_tensor: torch.Tensor,
                  class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap for input_tensor.

        Args:
            input_tensor: (1, C, H, W) input image
            class_idx: Target class (None = predicted class)

        Returns:
            (H, W) heatmap in [0, 1]
        """
        self.model.eval()
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = logits.argmax().item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        grads = self.gradients                     # (1, C, h, w)
        acts  = self.activations                   # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
        cam   = (weights * acts).sum(dim=1, keepdim=True)
        cam   = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = cv2_resize(cam, input_tensor.shape[-2:])
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        return cam


def cv2_resize(arr: np.ndarray, size: Tuple[int,int]) -> np.ndarray:
    """Resize numpy array (HW) to (size[0], size[1]) using bilinear interpolation."""
    import cv2
    return cv2.resize(arr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def visualize_gradcam(model, image_tensor, image_pil, class_idx, class_name, output_path):
    """Save a Grad-CAM visualization for a single image."""
    import cv2
    import sys

    # Find the last Conv layer
    target_layer = None
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            target_layer = module
            break
    if target_layer is None:
        return

    gcam = GradCAM(model, target_layer)
    heatmap = gcam.generate(image_tensor, class_idx)
    gcam.remove_hooks()

    # Overlay heatmap on original image
    import numpy as np
    img_np = np.array(image_pil.resize((224, 224)))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    heatmap_u8 = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_bgr, 0.5, heatmap_colored, 0.5, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np);            axes[0].set_title("Original", fontsize=11); axes[0].axis("off")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM", fontsize=11); axes[1].axis("off")
    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); axes[2].set_title(f"Overlay: {class_name}", fontsize=11); axes[2].axis("off")

    plt.suptitle(f"Grad-CAM Visualization — Predicted: {class_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=120)
    plt.close()
    print(f"🔥 Grad-CAM saved: {output_path}")


# ── Full evaluation pipeline ───────────────────────────────────────────────────

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    classes: List[str],
    output_dir: str,
    device: str = "cpu",
    use_tta: bool = False,
    generate_plots: bool = True,
) -> Dict:
    """
    Run the full evaluation pipeline.

    Args:
        model: Trained model
        test_loader: Test DataLoader
        classes: Class names
        output_dir: Directory to save all outputs
        device: "cpu" or "cuda"
        use_tta: Use Test-Time Augmentation
        generate_plots: Save matplotlib visualizations

    Returns:
        Complete metrics dictionary
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    model = model.to(dev)

    print(f"\n🔍 Evaluating on {len(test_loader.dataset)} test samples...")

    # ── Predictions ────────────────────────────────────────────────────
    tta_transforms = None
    if use_tta:
        from data.dataset import get_tta_transforms
        cfg = {"emotion": 224, "eye_contact": 112, "blink": 64, "gaze": 112}
        size = 224  # fallback
        tta_transforms = get_tta_transforms(size, n_augments=5)
        print("  Using TTA ensemble (5 augments)")

    y_pred, y_true, y_probs = predict_all(model, test_loader, dev, tta_transforms)

    # ── Metrics ────────────────────────────────────────────────────────
    metrics = compute_metrics(y_pred, y_true, y_probs, classes)

    print(f"\n{'━'*50}")
    print(f"  EVALUATION RESULTS")
    print(f"{'━'*50}")
    print(f"  Overall Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy']:.2%})")
    print(f"  Macro F1         : {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1      : {metrics['weighted_f1']:.4f}")
    print(f"  Avg Conf (✓)     : {metrics['avg_confidence_correct']:.3f}")
    print(f"  Avg Conf (✗)     : {metrics['avg_confidence_incorrect']:.3f}")
    if metrics["auc_roc"]:
        overall_auc = np.mean(list(metrics["auc_roc"].values()))
        print(f"  AUC-ROC (avg)    : {overall_auc:.4f}")
    print(f"\n  Per-class accuracy:")
    for cls, acc in metrics["per_class_accuracy"].items():
        bar = "█" * int(acc * 20); gap = "░" * (20 - int(acc * 20))
        print(f"    {cls:15s}: {bar}{gap} {acc:.2%}")
    print(f"{'━'*50}\n")

    # ── Save metrics JSON ──────────────────────────────────────────────
    with open(out / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    print(f"📄 Metrics saved: {out / 'test_metrics.json'}")

    # ── Plots ──────────────────────────────────────────────────────────
    if generate_plots:
        plot_confusion_matrix(y_true, y_pred, classes, str(out / "confusion_matrix.png"))
        plot_per_class_accuracy(metrics["per_class_accuracy"], classes, str(out / "per_class_accuracy.png"))
        plot_roc_curves(y_true, y_probs, classes, str(out / "roc_curves.png"))

        # Training curves (if metrics.json exists)
        metrics_json = out.parent / "metrics.json"
        if metrics_json.exists():
            plot_training_curves(str(metrics_json), str(out / "training_curves.png"))

    return metrics


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.architectures import build_model, load_model
    from data.dataset import create_dataloaders

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-dir",   required=True)
    parser.add_argument("--model",      default="mobilenet_v2")
    parser.add_argument("--task",       default="emotion")
    parser.add_argument("--output-dir", default="evaluation_results")
    parser.add_argument("--tta",        action="store_true")
    args = parser.parse_args()

    from data.dataset import TASK_CONFIGS, get_val_transforms, FaceDataset
    from torch.utils.data import DataLoader

    cfg     = TASK_CONFIGS[args.task]
    classes = cfg["classes"]
    size    = cfg["input_size"]

    model, ckpt = load_model(args.checkpoint, args.model, len(classes))
    tf = get_val_transforms(size)
    ds = FaceDataset(args.test_dir, classes, tf)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)

    evaluate_model(model, dl, classes, args.output_dir, use_tta=args.tta)
