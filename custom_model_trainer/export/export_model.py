"""
export/export_model.py
──────────────────────
Export trained models for deployment:

  1. TorchScript (.pt)   — Pure Python-free, deployable anywhere PyTorch runs
  2. ONNX (.onnx)        — Cross-platform inference (C++, Java, .NET, mobile)
  3. Quantized INT8       — 4× smaller, 2–4× faster CPU inference
  4. CoreML (.mlmodel)   — Apple devices (iOS/macOS) via coremltools
  5. Standalone Predictor — Single Python class for use in interview analyzer
"""

import os
import json
import time
import warnings
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import transforms

warnings.filterwarnings("ignore")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── TorchScript export ─────────────────────────────────────────────────────────

def export_torchscript(
    model: nn.Module,
    input_size: int,
    output_path: str,
    optimize: bool = True
) -> str:
    """
    Export model as TorchScript (trace-based).

    Args:
        model: Trained PyTorch model
        input_size: Input image size (square)
        output_path: .pt output file path
        optimize: Apply torch.jit.optimize_for_inference

    Returns:
        Path to exported file
    """
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size)

    print(f"📦 Exporting TorchScript to {output_path}...")
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy)
        if optimize:
            traced = torch.jit.optimize_for_inference(traced)

    torch.jit.save(traced, output_path)
    size_mb = Path(output_path).stat().st_size / 1024 / 1024
    print(f"✅ TorchScript saved: {output_path} ({size_mb:.1f} MB)")

    # Verify
    loaded = torch.jit.load(output_path)
    with torch.no_grad():
        out = loaded(dummy)
    print(f"   Verification: input {tuple(dummy.shape)} → output {tuple(out.shape)}")
    return output_path


# ── ONNX export ────────────────────────────────────────────────────────────────

def export_onnx(
    model: nn.Module,
    input_size: int,
    output_path: str,
    opset_version: int = 14,
    dynamic_batch: bool = True,
    simplify: bool = True
) -> str:
    """
    Export model to ONNX format.

    Args:
        model: Trained PyTorch model
        input_size: Input image size
        output_path: .onnx output file path
        opset_version: ONNX opset (14 recommended)
        dynamic_batch: Allow variable batch size
        simplify: Run onnx-simplifier for optimization

    Returns:
        Path to exported file
    """
    try:
        import onnx
    except ImportError:
        print("❌ onnx not installed. Run: pip install onnx")
        return ""

    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}}

    print(f"📦 Exporting ONNX to {output_path}...")
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, output_path,
            opset_version=opset_version,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            export_params=True,
        )

    # Verify ONNX
    model_onnx = onnx.load(output_path)
    onnx.checker.check_model(model_onnx)
    size_mb = Path(output_path).stat().st_size / 1024 / 1024
    print(f"✅ ONNX model saved: {output_path} ({size_mb:.1f} MB)")

    # Simplify
    if simplify:
        try:
            from onnxsim import simplify as onnx_simplify
            simplified, ok = onnx_simplify(model_onnx)
            if ok:
                onnx.save(simplified, output_path)
                print("✅ ONNX model simplified")
        except ImportError:
            print("ℹ️  onnxsim not installed (optional simplification skipped)")

    return output_path


# ── INT8 Quantization ──────────────────────────────────────────────────────────

def export_quantized(
    model: nn.Module,
    calibration_loader,
    output_path: str,
    input_size: int = 224,
    backend: str = "fbgemm"   # "fbgemm" for x86 CPU, "qnnpack" for ARM
) -> str:
    """
    Export INT8 quantized model using PyTorch static quantization.
    Reduces model size by ~4× and speeds up CPU inference by 2–4×.

    Args:
        model: Trained FP32 model
        calibration_loader: DataLoader for calibration (100-200 samples)
        output_path: Output .pt path
        backend: Quantization backend
    """
    print(f"🔢 Quantizing model (INT8, backend={backend})...")

    model.eval()
    model.cpu()
    torch.backends.quantized.engine = backend

    # Fuse Conv-BN-ReLU for quantization
    try:
        model_fused = torch.quantization.fuse_modules(
            model,
            [["conv", "bn", "relu"]],  # Adjust to actual module names
            inplace=False
        )
    except Exception:
        model_fused = model  # Skip fusion if module names don't match

    # Prepare for calibration
    model_fused.qconfig = torch.quantization.get_default_qconfig(backend)
    model_prepared = torch.quantization.prepare(model_fused, inplace=False)

    # Calibration run
    print("   Calibrating with sample data...")
    model_prepared.eval()
    with torch.no_grad():
        for i, (images, _) in enumerate(calibration_loader):
            model_prepared(images.cpu())
            if i >= 20:  # 20 batches enough for calibration
                break

    # Convert to INT8
    quantized_model = torch.quantization.convert(model_prepared, inplace=False)

    # Save
    torch.jit.save(torch.jit.script(quantized_model), output_path)
    size_mb = Path(output_path).stat().st_size / 1024 / 1024
    print(f"✅ Quantized model saved: {output_path} ({size_mb:.1f} MB)")

    return output_path


# ── Benchmark ──────────────────────────────────────────────────────────────────

def benchmark_model(
    model_path: str,
    input_size: int = 224,
    n_runs: int = 100,
    batch_size: int = 1,
    model_type: str = "torchscript",
) -> Dict:
    """
    Benchmark inference speed of an exported model.

    Args:
        model_path: Path to exported model file
        input_size: Input image size
        n_runs: Number of inference runs
        batch_size: Batch size for testing
        model_type: "torchscript" | "onnx"

    Returns:
        Dict with latency statistics
    """
    dummy = torch.randn(batch_size, 3, input_size, input_size)

    if model_type == "torchscript":
        model = torch.jit.load(model_path)
        model.eval()

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                model(dummy)

        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(n_runs):
                t0 = time.perf_counter()
                model(dummy)
                times.append((time.perf_counter() - t0) * 1000)

    elif model_type == "onnx":
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(model_path,
                                         providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name

            # Warmup
            inp = dummy.numpy()
            for _ in range(10):
                sess.run(None, {inp_name: inp})

            # Benchmark
            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                sess.run(None, {inp_name: inp})
                times.append((time.perf_counter() - t0) * 1000)
        except ImportError:
            print("❌ onnxruntime not installed")
            return {}
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    stats = {
        "mean_ms":   round(np.mean(times), 3),
        "std_ms":    round(np.std(times),  3),
        "min_ms":    round(np.min(times),  3),
        "max_ms":    round(np.max(times),  3),
        "p95_ms":    round(np.percentile(times, 95), 3),
        "fps":       round(1000 / np.mean(times), 1),
        "n_runs":    n_runs,
        "batch_size": batch_size,
    }

    print(f"\n⚡ Benchmark Results ({model_type}):")
    print(f"   Mean latency : {stats['mean_ms']:.3f} ms")
    print(f"   P95 latency  : {stats['p95_ms']:.3f} ms")
    print(f"   Throughput   : {stats['fps']:.1f} FPS")

    return stats


# ── Standalone Predictor ───────────────────────────────────────────────────────

def create_predictor_class(
    classes: List[str],
    task: str,
    input_size: int,
    output_path: str,
    model_name: str = "custom_model"
):
    """
    Generate a standalone Python predictor class file
    that wraps the exported model for easy use in the interview analyzer.
    """
    class_list_str = str(classes)
    predictor_code = f'''"""
{model_name}_predictor.py
Auto-generated predictor for: {task}
Classes: {classes}
"""
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from typing import Dict, List, Optional

CLASSES = {class_list_str}
INPUT_SIZE = {input_size}

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

_TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

class {task.title().replace("_","")}Predictor:
    """
    Production predictor for {task} task.
    Wraps TorchScript exported model.
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.device  = torch.device(device)
        self.model   = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()
        self.classes = CLASSES
        print(f"✅ Loaded {{task}} model | {{len(CLASSES)}} classes | device={{device}}")

    @torch.no_grad()
    def predict(self, image) -> Dict:
        """
        Predict from PIL Image, numpy array (BGR or RGB), or file path.

        Returns:
            dict with 'class', 'confidence', 'scores'
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)

        tensor = _TRANSFORM(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=-1)[0]

        top_idx = probs.argmax().item()
        return {{
            "class":      CLASSES[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "scores":     {{c: round(float(probs[i]), 4) for i, c in enumerate(CLASSES)}},
            "class_idx":  top_idx,
        }}

    def predict_batch(self, images: List) -> List[Dict]:
        """Predict for a list of images."""
        return [self.predict(img) for img in images]

    def predict_video_frame(self, frame: np.ndarray,
                             face_box: Optional[tuple] = None) -> Dict:
        """
        Predict from a video frame with optional face bounding box.
        If face_box (x,y,w,h) given, crops face region first.
        """
        if face_box is not None:
            x, y, w, h = face_box
            pad_x, pad_y = int(w * 0.2), int(h * 0.2)
            H, W = frame.shape[:2]
            x1 = max(0, x - pad_x); y1 = max(0, y - pad_y)
            x2 = min(W, x + w + pad_x); y2 = min(H, y + h + pad_y)
            frame = frame[y1:y2, x1:x2]
        return self.predict(frame)


# Quick test
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python predictor.py <model.pt> <image_or_video>")
        sys.exit(1)

    predictor = {task.title().replace("_","")}Predictor(sys.argv[1])
    path = sys.argv[2]

    if path.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
        cap = cv2.VideoCapture(path)
        frame_count = 0
        while cap.isOpened() and frame_count < 30:
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1
            if frame_count % 10 != 0: continue
            result = predictor.predict(frame)
            print(f"Frame {{frame_count:3d}}: {{result[\'class\']:15s}} ({{result[\'confidence\']:.2%}})")
        cap.release()
    else:
        result = predictor.predict(path)
        print(f"Result: {{result[\'class\']}} (confidence: {{result[\'confidence\']:.2%}})")
        for cls, score in sorted(result[\'scores\'].items(), key=lambda x: -x[1]):
            print(f"  {{cls:20s}}: {{score:.3f}}")
'''

    with open(output_path, "w") as f:
        f.write(predictor_code)
    print(f"✅ Predictor class saved: {output_path}")
    return output_path


# ── Full export pipeline ───────────────────────────────────────────────────────

def export_all(
    model: nn.Module,
    classes: List[str],
    task: str,
    input_size: int,
    output_dir: str,
    model_name: str = "custom_model",
    calibration_loader=None,
    benchmark: bool = True,
) -> Dict:
    """
    Run full export pipeline: TorchScript + ONNX + Predictor + Benchmark.

    Args:
        model: Trained model
        classes: Class names
        task: Task name
        input_size: Input image size
        output_dir: Output directory
        model_name: Name prefix for files
        calibration_loader: Optional loader for INT8 quantization
        benchmark: Run inference benchmarks

    Returns:
        Export summary dict
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model.eval()
    model.cpu()

    results = {}

    # 1. TorchScript
    ts_path = str(out / f"{model_name}_{task}_torchscript.pt")
    export_torchscript(model, input_size, ts_path)
    results["torchscript"] = ts_path

    # 2. ONNX
    onnx_path = str(out / f"{model_name}_{task}.onnx")
    export_onnx(model, input_size, onnx_path)
    results["onnx"] = onnx_path

    # 3. Quantized
    if calibration_loader is not None:
        q_path = str(out / f"{model_name}_{task}_int8.pt")
        try:
            export_quantized(model, calibration_loader, q_path, input_size)
            results["quantized"] = q_path
        except Exception as e:
            print(f"⚠️  Quantization failed: {e}")

    # 4. Predictor
    pred_path = str(out / f"{model_name}_{task}_predictor.py")
    create_predictor_class(classes, task, input_size, pred_path, model_name)
    results["predictor"] = pred_path

    # 5. Model config
    cfg = {
        "model_name": model_name, "task": task,
        "classes": classes, "num_classes": len(classes),
        "input_size": input_size,
        "exports": {k: str(v) for k, v in results.items()},
    }
    cfg_path = out / "export_config.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    results["config"] = str(cfg_path)

    # 6. Benchmark
    if benchmark and Path(ts_path).exists():
        bm = benchmark_model(ts_path, input_size, n_runs=50, model_type="torchscript")
        results["benchmark_torchscript"] = bm

    print(f"\n✅ Export complete → {out}")
    print(f"   Files: {list(results.keys())}")
    return results


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.architectures import build_model, load_model

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--model",       default="mobilenet_v2")
    parser.add_argument("--task",        default="emotion")
    parser.add_argument("--output-dir",  default="exported_models")
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args()

    from data.dataset import TASK_CONFIGS
    cfg = TASK_CONFIGS[args.task]
    classes    = cfg["classes"]
    input_size = cfg["input_size"]

    model, ckpt = load_model(args.checkpoint, args.model, len(classes))
    export_all(model, classes, args.task, input_size, args.output_dir,
               benchmark=not args.no_benchmark)
