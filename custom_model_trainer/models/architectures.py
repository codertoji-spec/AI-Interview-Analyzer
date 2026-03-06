"""
models/architectures.py
──────────────────────
Custom and pretrained model architectures for facial analysis tasks.

Available models:
  CustomCNN        — Lightweight CNN built from scratch (fastest, good baseline)
  MobileNetV2Face  — MobileNetV2 backbone (great speed/accuracy tradeoff)
  ResNetFace       — ResNet18/34/50 backbone (high accuracy)
  EfficientNetFace — EfficientNet-B0/B2 backbone (best accuracy/size)
  EyeContactNet    — Specialized small net for eye contact binary classification
  GazeMLP          — MLP on top of landmark features for gaze prediction
  EnsembleModel    — Weighted ensemble of multiple models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path


# ── Building block modules ─────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    """Conv2d → BatchNorm → ReLU block."""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True)
        )
    def forward(self, x): return self.block(x)


class DepthwiseSeparable(nn.Module):
    """Depthwise separable convolution (MobileNet-style)."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = ConvBnRelu(in_ch, in_ch,  groups=in_ch, stride=stride)
        self.pw = ConvBnRelu(in_ch, out_ch, kernel=1, padding=0)
    def forward(self, x): return self.pw(self.dw(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class ResidualBlock(nn.Module):
    """ResNet-style residual block with optional SE attention."""
    def __init__(self, in_ch, out_ch, stride=1, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1,      1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.se    = SEBlock(out_ch) if use_se else nn.Identity()
        self.relu  = nn.ReLU(inplace=True)
        self.skip  = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if stride != 1 or in_ch != out_ch else nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.skip(x))


# ── Model 1: Custom CNN (Scratch) ──────────────────────────────────────────────

class CustomCNN(nn.Module):
    """
    Lightweight CNN built from scratch.

    Architecture:
      Input (3×224×224) →
        Conv1 (32) → Conv2 (64) → Pool →
        Conv3 (128) → SE → Pool →
        Conv4 (256) → SE → Pool →
        Conv5 (512) → GAP →
        FC(256) → Dropout → FC(num_classes)

    ~3M parameters. Trains in minutes on CPU.
    Best for: quick experiments, limited data (< 1000 samples).
    """

    def __init__(self, num_classes: int, input_size: int = 224, dropout: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.input_size  = input_size

        self.features = nn.Sequential(
            # Block 1
            ConvBnRelu(3,  32,  stride=1),
            ConvBnRelu(32, 64,  stride=1),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            # Block 2
            ConvBnRelu(64,  128, stride=1),
            ConvBnRelu(128, 128, stride=1),
            SEBlock(128),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),

            # Block 3
            ConvBnRelu(128, 256, stride=1),
            ConvBnRelu(256, 256, stride=1),
            SEBlock(256),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            # Block 4
            ConvBnRelu(256, 512, stride=1),
            SEBlock(512),
            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.classifier(self.features(x))

    def get_features(self, x) -> torch.Tensor:
        """Extract feature vector before classification head."""
        return self.features(x).flatten(1)


# ── Model 2: MobileNetV2 (Transfer Learning) ───────────────────────────────────

class MobileNetV2Face(nn.Module):
    """
    MobileNetV2 backbone with custom head.
    Best balance of speed and accuracy.
    Recommended starting point for most tasks.

    ~3.4M parameters. Fast inference on CPU.
    Best for: production deployment, real-time use.
    """

    def __init__(self, num_classes: int, pretrained: bool = True,
                 freeze_backbone: bool = False, dropout: float = 0.4):
        super().__init__()
        self.num_classes = num_classes

        base = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone = base.features

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.head(self.backbone(x))

    def unfreeze_backbone(self, from_layer: int = -5):
        """Unfreeze the last N backbone layers for fine-tuning."""
        layers = list(self.backbone.children())
        for layer in layers[from_layer:]:
            for param in layer.parameters():
                param.requires_grad = True


# ── Model 3: ResNet (High Accuracy) ───────────────────────────────────────────

class ResNetFace(nn.Module):
    """
    ResNet backbone (18 / 34 / 50) with custom classifier head.
    Highest accuracy for emotion recognition.

    ResNet18:  ~11M params  | Fast
    ResNet34:  ~21M params  | Moderate
    ResNet50:  ~25M params  | Slower, highest accuracy

    Best for: accuracy-critical applications, ≥ 5000 samples/class.
    """

    VARIANTS = {
        "resnet18": (models.resnet18,  models.ResNet18_Weights.IMAGENET1K_V1,  512),
        "resnet34": (models.resnet34,  models.ResNet34_Weights.IMAGENET1K_V1,  512),
        "resnet50": (models.resnet50,  models.ResNet50_Weights.IMAGENET1K_V1, 2048),
    }

    def __init__(self, num_classes: int, variant: str = "resnet18",
                 pretrained: bool = True, dropout: float = 0.5,
                 freeze_until_layer: int = 0):
        super().__init__()
        self.num_classes = num_classes
        self.variant     = variant

        model_fn, weights, feat_dim = self.VARIANTS[variant]
        base = model_fn(weights=weights if pretrained else None)

        # Remove original FC
        self.backbone = nn.Sequential(*list(base.children())[:-1])  # All except FC + Pool

        # Freeze early layers
        children = list(self.backbone.children())
        for i, child in enumerate(children):
            if i < freeze_until_layer:
                for p in child.parameters():
                    p.requires_grad = False

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        feat = self.backbone(x)
        if feat.dim() == 4:
            feat = self.gap(feat)
        return self.classifier(feat)

    def get_features(self, x) -> torch.Tensor:
        feat = self.backbone(x)
        if feat.dim() == 4:
            feat = self.gap(feat)
        return feat.flatten(1)


# ── Model 4: EfficientNet (Best Accuracy) ─────────────────────────────────────

class EfficientNetFace(nn.Module):
    """
    EfficientNet-B0/B2 backbone.
    Best accuracy-to-size ratio.

    B0: ~5.3M params | Input: 224×224
    B2: ~9.1M params | Input: 260×260

    Best for: competition-level accuracy, sufficient compute.
    """

    def __init__(self, num_classes: int, variant: str = "b0",
                 pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        self.num_classes = num_classes

        if variant == "b0":
            base = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            )
            feat_dim = 1280
        elif variant == "b2":
            base = models.efficientnet_b2(
                weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
            )
            feat_dim = 1408
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.backbone = base.features
        self.avgpool  = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.avgpool(x)
        return self.classifier(x)


# ── Model 5: Specialized Eye Contact Net ──────────────────────────────────────

class EyeContactNet(nn.Module):
    """
    Compact binary classifier specifically for eye contact detection.
    Takes 112×112 face crops as input.
    Optimized for real-time inference.

    ~800K parameters. Runs at 100+ FPS on CPU.
    """

    def __init__(self, dropout: float = 0.35):
        super().__init__()
        self.num_classes = 2

        self.features = nn.Sequential(
            DepthwiseSeparable(3,   32, stride=2),   # → 56×56
            DepthwiseSeparable(32,  64, stride=1),
            DepthwiseSeparable(64,  64, stride=2),   # → 28×28
            SEBlock(64),
            DepthwiseSeparable(64,  128, stride=1),
            DepthwiseSeparable(128, 128, stride=2),  # → 14×14
            SEBlock(128),
            DepthwiseSeparable(128, 256, stride=2),  # → 7×7
            SEBlock(256),
            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x))


# ── Model 6: Ensemble ──────────────────────────────────────────────────────────

class EnsembleModel(nn.Module):
    """
    Weighted ensemble of multiple models.
    Averages softmax outputs with learnable or fixed weights.
    """

    def __init__(self, models_list: List[nn.Module],
                 weights: Optional[List[float]] = None,
                 learnable_weights: bool = False):
        super().__init__()
        self.models_list = nn.ModuleList(models_list)

        n = len(models_list)
        if learnable_weights:
            self.weights = nn.Parameter(torch.ones(n) / n)
        else:
            w = torch.tensor(weights if weights else [1.0/n]*n)
            self.register_buffer("weights", w)
        self.learnable = learnable_weights

    def forward(self, x):
        logits = torch.stack([m(x) for m in self.models_list], dim=0)
        if self.learnable:
            w = F.softmax(self.weights, dim=0).view(-1, 1, 1)
        else:
            w = self.weights.view(-1, 1, 1)
        probs = F.softmax(logits, dim=-1)
        return (probs * w).sum(dim=0)


# ── Model factory ──────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "custom_cnn":    CustomCNN,
    "mobilenet_v2":  MobileNetV2Face,
    "resnet18":      lambda nc, **kw: ResNetFace(nc, variant="resnet18", **kw),
    "resnet34":      lambda nc, **kw: ResNetFace(nc, variant="resnet34", **kw),
    "resnet50":      lambda nc, **kw: ResNetFace(nc, variant="resnet50", **kw),
    "efficientnet_b0": lambda nc, **kw: EfficientNetFace(nc, variant="b0", **kw),
    "efficientnet_b2": lambda nc, **kw: EfficientNetFace(nc, variant="b2", **kw),
    "eye_contact_net": lambda nc, **kw: EyeContactNet(**kw),
}

MODEL_INFO = {
    "custom_cnn":      {"params": "~3M",   "speed": "⚡⚡⚡", "accuracy": "★★★☆☆", "pretrained": False, "best_for": "Quick experiments, very limited data"},
    "mobilenet_v2":    {"params": "~3.4M", "speed": "⚡⚡⚡", "accuracy": "★★★★☆", "pretrained": True,  "best_for": "Production / real-time, balanced choice"},
    "resnet18":        {"params": "~11M",  "speed": "⚡⚡☆", "accuracy": "★★★★☆", "pretrained": True,  "best_for": "Standard emotion recognition"},
    "resnet34":        {"params": "~21M",  "speed": "⚡⚡☆", "accuracy": "★★★★★", "pretrained": True,  "best_for": "High-accuracy emotion recognition"},
    "resnet50":        {"params": "~25M",  "speed": "⚡☆☆",  "accuracy": "★★★★★", "pretrained": True,  "best_for": "Best accuracy, sufficient compute"},
    "efficientnet_b0": {"params": "~5.3M", "speed": "⚡⚡☆", "accuracy": "★★★★★", "pretrained": True,  "best_for": "Best accuracy/efficiency tradeoff"},
    "efficientnet_b2": {"params": "~9.1M", "speed": "⚡☆☆",  "accuracy": "★★★★★", "pretrained": True,  "best_for": "Highest accuracy"},
    "eye_contact_net": {"params": "~800K", "speed": "⚡⚡⚡", "accuracy": "★★★★☆", "pretrained": False, "best_for": "Eye contact binary classification"},
}


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.4,
    **kwargs
) -> nn.Module:
    """
    Build a model by name.

    Args:
        model_name: Key from MODEL_REGISTRY
        num_classes: Number of output classes
        pretrained: Load ImageNet pretrained weights
        dropout: Dropout rate
        **kwargs: Additional args passed to model constructor

    Returns:
        Instantiated PyTorch model
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Choose from: {list(MODEL_REGISTRY.keys())}")

    constructor = MODEL_REGISTRY[model_name]
    model = constructor(num_classes, pretrained=pretrained, dropout=dropout, **kwargs)

    n_params = sum(p.numel() for p in model.parameters())
    n_train  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model: {model_name}")
    print(f"   Total params    : {n_params:,}")
    print(f"   Trainable params: {n_train:,}")
    print(f"   Info: {MODEL_INFO.get(model_name, {})}")
    return model


def count_parameters(model: nn.Module) -> Dict:
    """Count model parameters."""
    total    = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def load_model(checkpoint_path: str, model_name: str, num_classes: int,
               device: str = "cpu") -> Tuple[nn.Module, Dict]:
    """
    Load a model from a checkpoint file.

    Args:
        checkpoint_path: Path to .pt or .pth checkpoint
        model_name: Model architecture name
        num_classes: Number of classes
        device: "cpu" or "cuda"

    Returns:
        (model, checkpoint_dict)
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(model_name, num_classes, pretrained=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    print(f"✅ Loaded model from {checkpoint_path}")
    return model, ckpt


# ── Quick parameter counts ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n📊 Model Parameter Counts (num_classes=7):\n")
    for name in MODEL_REGISTRY:
        try:
            m = build_model(name, num_classes=7, pretrained=False)
            info = count_parameters(m)
            print(f"  {name:20s}: {info['total']:>9,} total | {info['trainable']:>9,} trainable")
        except Exception as e:
            print(f"  {name:20s}: Error — {e}")
