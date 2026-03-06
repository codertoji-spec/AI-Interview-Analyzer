"""
train/trainer.py
────────────────
Core training engine with:
  - Training / validation loop
  - Learning rate scheduling (OneCycleLR, CosineAnnealing, StepLR)
  - Early stopping with patience
  - Gradient clipping
  - Mixed precision training (FP16)
  - Checkpoint saving (best + last)
  - TensorBoard / CSV logging
  - Warm-up scheduler
  - Label smoothing
  - Mixup augmentation
  - Class-weighted loss
"""

import os
import csv
import json
import time
import copy
import shutil
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np

warnings.filterwarnings("ignore")


# ── Loss functions ─────────────────────────────────────────────────────────────

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross entropy with label smoothing.
    Reduces overconfidence. Use smoothing=0.1 for most tasks.
    """
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        # One-hot with smoothing
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = (-smooth_targets * log_probs).sum(dim=-1)
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal loss for hard-example mining.
    Particularly useful for imbalanced datasets.
    gamma=2 is standard for facial emotion data.
    """
    def __init__(self, gamma: float = 2.0, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, weight=self.weights, reduction="none")
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce
        return focal.mean()


def build_criterion(loss_type: str = "cross_entropy",
                    class_weights: Optional[torch.Tensor] = None,
                    label_smoothing: float = 0.0) -> nn.Module:
    """
    Build loss function.

    Args:
        loss_type: "cross_entropy" | "focal" | "label_smoothing"
        class_weights: Per-class weights tensor (for imbalanced data)
        label_smoothing: Smoothing factor (0 = no smoothing)
    """
    if loss_type == "focal":
        return FocalLoss(gamma=2.0, class_weights=class_weights)
    elif loss_type == "label_smoothing" or label_smoothing > 0:
        return LabelSmoothingCrossEntropy(smoothing=label_smoothing or 0.1)
    else:
        return nn.CrossEntropyLoss(weight=class_weights)


# ── Scheduler factory ──────────────────────────────────────────────────────────

def build_scheduler(optimizer, scheduler_name: str, num_epochs: int,
                    steps_per_epoch: int, **kwargs):
    """
    Build LR scheduler.

    Recommended:
      "onecycle"   — best for training from scratch (superconvergence)
      "cosine"     — smooth annealing, great for fine-tuning
      "step"       — classic, stable
      "plateau"    — adapts to validation metric
    """
    if scheduler_name == "onecycle":
        max_lr = kwargs.get("max_lr", optimizer.param_groups[0]["lr"] * 10)
        return optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr,
            epochs=num_epochs, steps_per_epoch=steps_per_epoch,
            pct_start=0.3, anneal_strategy="cos"
        )
    elif scheduler_name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-6
        )
    elif scheduler_name == "cosine_warm":
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=num_epochs // 3, T_mult=2
        )
    elif scheduler_name == "step":
        return optim.lr_scheduler.StepLR(
            optimizer, step_size=kwargs.get("step_size", 10),
            gamma=kwargs.get("gamma", 0.5)
        )
    elif scheduler_name == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5,
            patience=kwargs.get("patience", 5), min_lr=1e-7
        )
    elif scheduler_name == "warmup_cosine":
        from torch.optim.lr_scheduler import LinearLR, SequentialLR
        warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                          total_iters=kwargs.get("warmup_epochs", 3) * steps_per_epoch)
        cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
        return SequentialLR(optimizer, schedulers=[warmup, cosine],
                            milestones=[kwargs.get("warmup_epochs", 3) * steps_per_epoch])
    else:
        return None


# ── Mixup augmentation ─────────────────────────────────────────────────────────

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """Apply Mixup augmentation to a mini-batch."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    bs  = x.size(0)
    idx = torch.randperm(bs, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, logits, y_a, y_b, lam):
    """Compute mixup loss."""
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


# ── Early Stopping ─────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Early stopping with patience and optional LR reduction trigger.
    Monitors validation accuracy or loss.
    """
    def __init__(self, patience: int = 10, min_delta: float = 0.001,
                 mode: str = "max", restore_best: bool = True):
        """
        Args:
            patience: Epochs to wait before stopping
            min_delta: Minimum improvement to count as progress
            mode: "max" (accuracy) or "min" (loss)
            restore_best: Restore weights to best epoch on stop
        """
        self.patience     = patience
        self.min_delta    = min_delta
        self.mode         = mode
        self.restore_best = restore_best
        self.counter      = 0
        self.best_value   = None
        self.best_weights = None
        self.stop         = False

    def __call__(self, value: float, model: nn.Module) -> bool:
        improved = False
        if self.best_value is None:
            improved = True
        elif self.mode == "max" and value > self.best_value + self.min_delta:
            improved = True
        elif self.mode == "min" and value < self.best_value - self.min_delta:
            improved = True

        if improved:
            self.best_value = value
            self.counter    = 0
            if self.restore_best:
                self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
                if self.restore_best and self.best_weights:
                    model.load_state_dict(self.best_weights)
        return self.stop


# ── Metrics tracking ───────────────────────────────────────────────────────────

class AverageMeter:
    """Computes and stores running average."""
    def __init__(self, name: str = ""):
        self.name = name; self.reset()

    def reset(self): self.val = self.avg = self.sum = self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


class MetricsTracker:
    """Track training metrics across epochs."""
    def __init__(self):
        self.history: Dict[str, List] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
            "lr": [], "epoch_time": []
        }

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.history:
                self.history[k].append(v)
            else:
                self.history[k] = [v]

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    def save_csv(self, path: str):
        keys = list(self.history.keys())
        rows = list(zip(*[self.history[k] for k in keys]))
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch"] + keys)
            for i, row in enumerate(rows):
                w.writerow([i + 1] + list(row))

    @property
    def best_val_acc(self): return max(self.history["val_acc"]) if self.history["val_acc"] else 0
    @property
    def best_epoch(self):   return int(np.argmax(self.history["val_acc"])) + 1 if self.history["val_acc"] else 1


# ── Main Trainer ───────────────────────────────────────────────────────────────

class Trainer:
    """
    Complete training engine for facial analysis models.

    Features:
      - Automatic GPU/CPU detection
      - Mixed precision (FP16) on GPU
      - Gradient clipping
      - Early stopping
      - LR scheduling
      - Mixup augmentation
      - Class-weighted loss
      - Checkpoint saving
      - Metrics logging (JSON + CSV)
      - Live progress printing
      - TensorBoard support (optional)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        classes: List[str],
        output_dir: str,
        # Optimiser
        optimizer_name: str = "adamw",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        # Scheduler
        scheduler_name: str = "onecycle",
        # Loss
        loss_type: str = "label_smoothing",
        label_smoothing: float = 0.1,
        use_class_weights: bool = True,
        # Augmentation
        mixup_alpha: float = 0.2,
        # Training control
        num_epochs: int = 50,
        early_stopping_patience: int = 12,
        gradient_clip: float = 1.0,
        # Hardware
        use_amp: bool = True,
        # Callbacks
        progress_callback: Optional[Callable] = None,
        log_interval: int = 10,
    ):
        self.model          = model
        self.train_loader   = train_loader
        self.val_loader     = val_loader
        self.classes        = classes
        self.num_classes    = len(classes)
        self.output_dir     = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_epochs     = num_epochs
        self.mixup_alpha    = mixup_alpha
        self.gradient_clip  = gradient_clip
        self.progress_cb    = progress_callback
        self.log_interval   = log_interval

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else
                                    "mps"  if torch.backends.mps.is_available() else "cpu")
        print(f"🖥️  Device: {self.device}")
        self.model.to(self.device)

        # Mixed precision
        self.use_amp = use_amp and str(self.device) == "cuda"
        self.scaler  = GradScaler() if self.use_amp else None

        # Class weights
        class_weights = None
        if use_class_weights and hasattr(train_loader.dataset, "get_class_weights"):
            class_weights = train_loader.dataset.get_class_weights().to(self.device)
            print(f"⚖️  Class weights: {class_weights.cpu().numpy().round(3)}")

        # Loss
        self.criterion = build_criterion(loss_type, class_weights, label_smoothing).to(self.device)

        # Optimiser
        params = [p for p in model.parameters() if p.requires_grad]
        if optimizer_name == "adam":
            self.optimizer = optim.Adam(params, lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "adamw":
            self.optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "sgd":
            self.optimizer = optim.SGD(params, lr=lr, momentum=0.9,
                                        weight_decay=weight_decay, nesterov=True)
        elif optimizer_name == "rmsprop":
            self.optimizer = optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        # Scheduler
        steps = len(train_loader)
        self.scheduler = build_scheduler(self.optimizer, scheduler_name, num_epochs, steps, max_lr=lr*10)
        self.scheduler_name = scheduler_name

        # Early stopping
        self.early_stop = EarlyStopping(patience=early_stopping_patience, mode="max")

        # Tracking
        self.metrics = MetricsTracker()
        self.best_val_acc = 0.0
        self.start_time   = None

        # TensorBoard (optional)
        self.tb_writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb_writer = SummaryWriter(str(self.output_dir / "tensorboard"))
            print("📊 TensorBoard enabled")
        except ImportError:
            pass

    # ── Training loop ──────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> Tuple[float, float]:
        self.model.train()
        loss_meter = AverageMeter("loss")
        acc_meter  = AverageMeter("acc")

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Mixup
            use_mixup = self.mixup_alpha > 0 and np.random.random() > 0.5
            if use_mixup:
                images, y_a, y_b, lam = mixup_data(images, labels, self.mixup_alpha)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    logits = self.model(images)
                    if use_mixup:
                        loss = mixup_criterion(self.criterion, logits, y_a, y_b, lam)
                    else:
                        loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                if use_mixup:
                    loss = mixup_criterion(self.criterion, logits, y_a, y_b, lam)
                else:
                    loss = self.criterion(logits, labels)
                loss.backward()
                if self.gradient_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.optimizer.step()

            # Step batch schedulers
            if self.scheduler and self.scheduler_name in ("onecycle", "warmup_cosine"):
                self.scheduler.step()

            # Accuracy (use non-mixed labels)
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct = (preds == labels).sum().item()
            bs = images.size(0)
            loss_meter.update(loss.item(), bs)
            acc_meter.update(correct / bs, bs)

            if batch_idx % self.log_interval == 0 and self.log_interval > 0:
                lr_now = self.optimizer.param_groups[0]["lr"]
                print(f"  E{epoch:3d} [{batch_idx:4d}/{len(self.train_loader)}] "
                      f"loss={loss_meter.avg:.4f} acc={acc_meter.avg:.3f} lr={lr_now:.2e}", end="\r")

        return loss_meter.avg, acc_meter.avg

    @torch.no_grad()
    def _val_epoch(self) -> Tuple[float, float, Dict]:
        self.model.eval()
        loss_meter = AverageMeter("val_loss")
        acc_meter  = AverageMeter("val_acc")

        all_preds  = []
        all_labels = []

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast():
                    logits = self.model(images)
                    loss   = nn.functional.cross_entropy(logits, labels)
            else:
                logits = self.model(images)
                loss   = nn.functional.cross_entropy(logits, labels)

            preds   = logits.argmax(dim=1)
            correct = (preds == labels).sum().item()
            bs      = images.size(0)

            loss_meter.update(loss.item(), bs)
            acc_meter.update(correct / bs, bs)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        # Per-class accuracy
        per_class = {}
        for cls_idx, cls_name in enumerate(self.classes):
            cls_mask = [l == cls_idx for l in all_labels]
            if sum(cls_mask) == 0:
                per_class[cls_name] = 0.0
                continue
            cls_correct = sum(p == l for p, l, m in zip(all_preds, all_labels, cls_mask) if m)
            per_class[cls_name] = cls_correct / sum(cls_mask)

        return loss_meter.avg, acc_meter.avg, per_class

    # ── Save / Load ────────────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, val_acc: float, is_best: bool):
        state = {
            "epoch":          epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc":        val_acc,
            "classes":        self.classes,
            "metrics_history": self.metrics.history,
        }
        # Always save last
        last_path = self.output_dir / "checkpoint_last.pt"
        torch.save(state, last_path)

        # Save best
        if is_best:
            best_path = self.output_dir / "checkpoint_best.pt"
            torch.save(state, best_path)
            print(f"  💾 Saved best checkpoint (val_acc={val_acc:.4f})")

    def save_model_config(self, model_name: str, task: str, extra: Dict = None):
        """Save model config for inference-time loading."""
        cfg = {
            "model_name":  model_name,
            "task":        task,
            "classes":     self.classes,
            "num_classes": self.num_classes,
            "best_val_acc": self.best_val_acc,
        }
        if extra:
            cfg.update(extra)
        with open(self.output_dir / "model_config.json", "w") as f:
            json.dump(cfg, f, indent=2)

    # ── Main train() ───────────────────────────────────────────────────────────

    def train(self) -> Dict:
        """
        Run the full training loop.

        Returns:
            Final metrics dictionary
        """
        print(f"\n{'='*60}")
        print(f"  TRAINING START | Epochs: {self.num_epochs} | Device: {self.device}")
        print(f"{'='*60}\n")

        self.start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()

            # ── Training step ──────────────────────────────────────────
            train_loss, train_acc = self._train_epoch(epoch)

            # ── Validation step ────────────────────────────────────────
            val_loss, val_acc, per_class_acc = self._val_epoch()

            # ── LR scheduling ──────────────────────────────────────────
            if self.scheduler:
                if self.scheduler_name == "plateau":
                    self.scheduler.step(val_acc)
                elif self.scheduler_name not in ("onecycle", "warmup_cosine"):
                    self.scheduler.step()

            current_lr   = self.optimizer.param_groups[0]["lr"]
            epoch_time   = time.time() - epoch_start
            is_best      = val_acc > self.best_val_acc

            if is_best:
                self.best_val_acc = val_acc

            # ── Metrics ────────────────────────────────────────────────
            self.metrics.update(
                train_loss=round(train_loss, 5), train_acc=round(train_acc, 5),
                val_loss=round(val_loss, 5),     val_acc=round(val_acc, 5),
                lr=current_lr, epoch_time=round(epoch_time, 2)
            )

            # ── TensorBoard ────────────────────────────────────────────
            if self.tb_writer:
                self.tb_writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
                self.tb_writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)
                self.tb_writer.add_scalar("LR", current_lr, epoch)
                for cls, acc in per_class_acc.items():
                    self.tb_writer.add_scalar(f"ClassAcc/{cls}", acc, epoch)

            # ── Print epoch summary ────────────────────────────────────
            star = "★ " if is_best else "  "
            print(f"\r{star}Epoch {epoch:3d}/{self.num_epochs} │ "
                  f"TLoss={train_loss:.4f} TAcc={train_acc:.3f} │ "
                  f"VLoss={val_loss:.4f} VAcc={val_acc:.3f} │ "
                  f"LR={current_lr:.2e} │ {epoch_time:.1f}s")

            if epoch % 5 == 0 or is_best:
                print(f"         Per-class val acc: " +
                      " | ".join(f"{k[:6]}={v:.2%}" for k, v in per_class_acc.items()))

            # ── Checkpoint ─────────────────────────────────────────────
            self._save_checkpoint(epoch, val_acc, is_best)

            # ── Progress callback ──────────────────────────────────────
            if self.progress_cb:
                self.progress_cb({
                    "epoch": epoch, "total_epochs": self.num_epochs,
                    "train_loss": train_loss, "train_acc": train_acc,
                    "val_loss": val_loss, "val_acc": val_acc,
                    "lr": current_lr, "is_best": is_best,
                    "per_class_acc": per_class_acc,
                })

            # ── Early stopping ─────────────────────────────────────────
            if self.early_stop(val_acc, self.model):
                print(f"\n⏹️  Early stopping at epoch {epoch} (best val_acc={self.best_val_acc:.4f})")
                break

        # ── Final stats ────────────────────────────────────────────────
        total_time = time.time() - self.start_time
        print(f"\n{'='*60}")
        print(f"  TRAINING COMPLETE")
        print(f"  Best Val Accuracy : {self.best_val_acc:.4f} ({self.best_val_acc:.2%})")
        print(f"  Best Epoch        : {self.metrics.best_epoch}")
        print(f"  Total Time        : {total_time/60:.1f} minutes")
        print(f"{'='*60}\n")

        # Save metrics
        self.metrics.save(str(self.output_dir / "metrics.json"))
        self.metrics.save_csv(str(self.output_dir / "metrics.csv"))

        if self.tb_writer:
            self.tb_writer.close()

        return {
            "best_val_acc":  self.best_val_acc,
            "best_epoch":    self.metrics.best_epoch,
            "total_epochs":  epoch,
            "total_time_min": round(total_time / 60, 2),
            "history":       self.metrics.history,
        }
