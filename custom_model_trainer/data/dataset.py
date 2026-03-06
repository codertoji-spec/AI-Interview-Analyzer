"""
dataset.py
──────────
PyTorch Dataset classes for all training tasks.

Datasets:
  FaceDataset      — general image classification (emotion, eye contact, blink)
  GazeDataset      — gaze direction classification
  AugmentedDataset — wraps any dataset with heavy augmentation
  FER2013Dataset   — loads the standard FER2013 CSV dataset

Augmentation pipeline uses torchvision transforms with:
  - Random horizontal flip
  - Random rotation
  - Color jitter (brightness, contrast, saturation)
  - Random erasing (occlusion simulation)
  - Gaussian blur
  - Normalisation (ImageNet stats)
"""

import os
import csv
import json
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import cv2
from PIL import Image


# ── ImageNet normalisation ─────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Per-task configs ───────────────────────────────────────────────────────────
TASK_CONFIGS = {
    "emotion":     {"classes": ["angry","disgust","fear","happy","neutral","sad","surprise"], "input_size": 224},
    "eye_contact": {"classes": ["eye_contact","no_eye_contact"],                              "input_size": 112},
    "blink":       {"classes": ["open","closed"],                                              "input_size": 64},
    "gaze":        {"classes": ["camera","left","right","down","up"],                          "input_size": 112},
}


# ── Transform factories ────────────────────────────────────────────────────────

def get_train_transforms(input_size: int = 224, aggressive: bool = False) -> transforms.Compose:
    """
    Build training augmentation pipeline.

    Args:
        input_size: Target image size (square)
        aggressive: Use more augmentations for small datasets
    """
    base = [
        transforms.Resize((input_size + 16, input_size + 16)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    if aggressive:
        base.insert(-2, transforms.RandomGrayscale(p=0.1))
        base.insert(-2, transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)))
        base.insert(-2, transforms.RandomPerspective(distortion_scale=0.2, p=0.3))
        base.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))

    return transforms.Compose(base)


def get_val_transforms(input_size: int = 224) -> transforms.Compose:
    """Build validation/test transform (no augmentation, only resize + normalize)."""
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_tta_transforms(input_size: int = 224, n_augments: int = 5) -> List[transforms.Compose]:
    """
    Test-Time Augmentation (TTA) transforms.
    Returns a list of transform variants for ensemble prediction.
    """
    base_transforms = [
        transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
        transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
    ]
    for _ in range(n_augments - 2):
        base_transforms.append(transforms.Compose([
            transforms.Resize((input_size + 20, input_size + 20)),
            transforms.RandomCrop(input_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]))
    return base_transforms


# ── Dataset classes ────────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    General-purpose face image dataset.

    Expects directory structure:
        root/
          class_a/
            img1.jpg
            img2.jpg
          class_b/
            img3.jpg

    Args:
        root: Root directory path
        classes: List of class names (subdirectory names)
        transform: torchvision transform pipeline
        max_per_class: Limit samples per class (for fast testing)
    """

    def __init__(self, root: str, classes: List[str],
                 transform: Optional[Callable] = None,
                 max_per_class: Optional[int] = None):
        self.root      = Path(root)
        self.classes   = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

        self.samples: List[Tuple[Path, int]] = []
        self._load_samples(max_per_class)

    def _load_samples(self, max_per_class):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for cls in self.classes:
            cls_dir = self.root / cls
            if not cls_dir.exists():
                print(f"⚠️  Class directory not found: {cls_dir}")
                continue
            files = [p for p in cls_dir.iterdir() if p.suffix.lower() in exts]
            if max_per_class:
                files = files[:max_per_class]
            idx = self.class_to_idx[cls]
            for f in files:
                self.samples.append((f, idx))

        print(f"📦 Dataset: {len(self.samples)} samples, {len(self.classes)} classes")
        # Print per-class breakdown
        counts = {}
        for _, idx in self.samples:
            counts[self.classes[idx]] = counts.get(self.classes[idx], 0) + 1
        for cls, cnt in counts.items():
            print(f"   {cls:20s}: {cnt}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for weighted loss."""
        counts = torch.zeros(len(self.classes))
        for _, label in self.samples:
            counts[label] += 1
        weights = 1.0 / (counts + 1e-6)
        weights = weights / weights.sum() * len(self.classes)
        return weights

    def get_sampler(self) -> WeightedRandomSampler:
        """
        Create WeightedRandomSampler for balanced mini-batch sampling.
        Useful when classes are imbalanced.
        """
        class_weights = self.get_class_weights()
        sample_weights = [class_weights[label] for _, label in self.samples]
        return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


class FER2013Dataset(Dataset):
    """
    FER2013 dataset loader.
    Download from: https://www.kaggle.com/datasets/msambare/fer2013

    CSV format: emotion, pixels, Usage
    emotions: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
    """

    # FER2013 label mapping (note: our order differs slightly)
    FER_TO_LABEL = {0:"angry", 1:"disgust", 2:"fear", 3:"happy",
                    4:"sad",   5:"surprise", 6:"neutral"}

    def __init__(self, csv_path: str, split: str = "Training",
                 classes: Optional[List[str]] = None,
                 transform: Optional[Callable] = None):
        self.classes = classes or ["angry","disgust","fear","happy","neutral","sad","surprise"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples: List[Tuple[np.ndarray, int]] = []

        self._load(csv_path, split)

    def _load(self, csv_path: str, split: str):
        print(f"📥 Loading FER2013 ({split}) from {csv_path}...")
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("Usage", "") != split:
                    continue
                fer_label = int(row["emotion"])
                label_name = self.FER_TO_LABEL.get(fer_label, "neutral")
                if label_name not in self.class_to_idx:
                    continue
                pixels = np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48)
                self.samples.append((pixels, self.class_to_idx[label_name]))
        print(f"   Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pixels, label = self.samples[idx]
        # Convert 48×48 grayscale → RGB PIL
        img = Image.fromarray(pixels).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class EyeRegionDataset(Dataset):
    """
    Dataset for eye-region specific tasks (blink detection, gaze).
    Crops left and right eye regions using MediaPipe landmarks.

    Expects same structure as FaceDataset but processes both eyes.
    """

    LEFT_EYE_INDICES  = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_INDICES = [33,  160, 158, 133, 153, 144]

    def __init__(self, root: str, classes: List[str],
                 transform: Optional[Callable] = None,
                 eye: str = "both"):
        """
        Args:
            eye: "left" | "right" | "both" (stacks both eyes)
        """
        self.root = Path(root)
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform
        self.eye = eye

        self.samples: List[Tuple[Path, int]] = []
        exts = {".jpg", ".jpeg", ".png"}
        for cls in classes:
            cls_dir = self.root / cls
            if not cls_dir.exists():
                continue
            for f in cls_dir.iterdir():
                if f.suffix.lower() in exts:
                    self.samples.append((f, self.class_to_idx[cls]))
        print(f"👁️  EyeRegionDataset: {len(self.samples)} images")

    def _extract_eye_region(self, frame: np.ndarray,
                             landmarks, indices: List[int],
                             img_w: int, img_h: int,
                             size: int = 64) -> Optional[np.ndarray]:
        """Extract and return eye region crop."""
        try:
            import mediapipe as mp
            pts = [(int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)) for i in indices]
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            x1, x2 = max(0, min(xs)-10), min(img_w, max(xs)+10)
            y1, y2 = max(0, min(ys)-8),  min(img_h, max(ys)+8)
            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]
                return cv2.resize(crop, (size, size))
        except Exception:
            pass
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class CombinedDataset(Dataset):
    """
    Combine multiple FaceDataset instances into one.
    Useful for combining custom + public datasets.
    """

    def __init__(self, datasets: List[Dataset]):
        self.datasets = datasets
        self.lengths  = [len(d) for d in datasets]
        self.cumlen   = [sum(self.lengths[:i+1]) for i in range(len(self.lengths))]

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, idx):
        for i, cum in enumerate(self.cumlen):
            if idx < cum:
                local_idx = idx - (self.cumlen[i-1] if i > 0 else 0)
                return self.datasets[i][local_idx]
        raise IndexError(idx)


# ── DataLoader factory ─────────────────────────────────────────────────────────

def create_dataloaders(
    train_dir: str,
    val_dir: str,
    task: str = "emotion",
    batch_size: int = 32,
    num_workers: int = 4,
    balanced_sampling: bool = True,
    aggressive_aug: bool = False,
    max_per_class: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Create train and validation DataLoaders for a given task.

    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        task: One of "emotion", "eye_contact", "blink", "gaze"
        batch_size: Mini-batch size
        num_workers: DataLoader workers
        balanced_sampling: Use WeightedRandomSampler for imbalanced data
        aggressive_aug: Use heavy augmentation (recommended for small datasets)
        max_per_class: Cap samples per class

    Returns:
        (train_loader, val_loader, class_names)
    """
    cfg     = TASK_CONFIGS[task]
    classes = cfg["classes"]
    size    = cfg["input_size"]

    train_tf = get_train_transforms(size, aggressive=aggressive_aug)
    val_tf   = get_val_transforms(size)

    train_ds = FaceDataset(train_dir, classes, train_tf, max_per_class)
    val_ds   = FaceDataset(val_dir,   classes, val_tf,   max_per_class)

    sampler = None
    shuffle = True
    if balanced_sampling and len(train_ds) > 0:
        sampler = train_ds.get_sampler()
        shuffle = False  # Can't use shuffle with sampler

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        sampler=sampler, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=True
    )

    print(f"\n✅ DataLoaders ready:")
    print(f"   Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")
    print(f"   Batch size: {batch_size} | Workers: {num_workers}")
    print(f"   Balanced sampling: {balanced_sampling}")

    return train_loader, val_loader, classes


def split_dataset(
    source_dir: str,
    output_dir: str,
    task: str = "emotion",
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42
) -> Dict:
    """
    Split a flat labeled dataset into train/val/test splits.

    Args:
        source_dir: Source directory with class subdirectories
        output_dir: Output directory for train/val/test splits
        task: Task name (for config lookup)
        val_split: Fraction for validation
        test_split: Fraction for test
        seed: Random seed

    Returns:
        Dict with split counts
    """
    import shutil
    random.seed(seed)
    np.random.seed(seed)

    cfg     = TASK_CONFIGS[task]
    classes = cfg["classes"]
    src     = Path(source_dir)
    out     = Path(output_dir)

    splits = {"train": 1.0 - val_split - test_split, "val": val_split, "test": test_split}
    counts = {sp: {cls: 0 for cls in classes} for sp in splits}
    exts   = {".jpg", ".jpeg", ".png", ".bmp"}

    for cls in classes:
        cls_dir = src / cls
        if not cls_dir.exists():
            print(f"⚠️  Missing class directory: {cls_dir}")
            continue

        files = [p for p in cls_dir.iterdir() if p.suffix.lower() in exts]
        random.shuffle(files)

        n     = len(files)
        n_val  = int(n * val_split)
        n_test = int(n * test_split)
        n_train = n - n_val - n_test

        for sp, sp_files in [("train", files[:n_train]),
                               ("val",   files[n_train:n_train+n_val]),
                               ("test",  files[n_train+n_val:])]:
            dst_dir = out / sp / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in sp_files:
                shutil.copy2(f, dst_dir / f.name)
                counts[sp][cls] += 1

    print("\n✅ Dataset split complete:")
    for sp in ["train","val","test"]:
        total = sum(counts[sp].values())
        print(f"   {sp:6s}: {total} samples  {counts[sp]}")

    # Save split config
    meta = {"task": task, "splits": splits, "counts": counts, "classes": classes}
    with open(out / "split_config.json", "w") as f:
        json.dump(meta, f, indent=2)

    return counts


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing dataset utilities...")

    # Verify transforms work
    tf = get_train_transforms(224, aggressive=True)
    dummy = Image.fromarray(np.random.randint(0, 255, (256,256,3), dtype=np.uint8))
    tensor = tf(dummy)
    print(f"✅ Transform output shape: {tensor.shape}")
    print(f"   Min: {tensor.min():.3f} | Max: {tensor.max():.3f}")

    # TTA
    tta = get_tta_transforms(224, n_augments=5)
    print(f"✅ TTA transforms: {len(tta)} variants")
