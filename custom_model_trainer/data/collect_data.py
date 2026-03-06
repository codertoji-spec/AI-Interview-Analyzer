"""
collect_data.py
───────────────
Interactive data collection tool for training custom facial models.

Supports 3 collection modes:
  1. WEBCAM LIVE — capture frames from webcam with key-press labeling
  2. VIDEO IMPORT — extract labeled frames from existing videos
  3. DATASET DOWNLOAD — download FER2013 / AffectNet / Kaggle datasets

Collects data for:
  • Emotion Recognition  (7 classes)
  • Eye Contact Detection (2 classes)
  • Blink Detection       (2 classes)
  • Head Pose Estimation  (regression labels)
"""

import os
import cv2
import json
import time
import shutil
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# ── Labels ────────────────────────────────────────────────────────────────────
EMOTION_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EYE_CONTACT_CLASSES = ["eye_contact", "no_eye_contact"]
BLINK_CLASSES = ["open", "closed"]
GAZE_CLASSES  = ["camera", "left", "right", "down", "up"]

# Keyboard shortcuts for live labeling
EMOTION_KEYS = {
    ord('a'): "angry",    ord('d'): "disgust",  ord('f'): "fear",
    ord('h'): "happy",    ord('n'): "neutral",  ord('s'): "sad",
    ord('u'): "surprise"
}
EYE_KEYS = {ord('e'): "eye_contact", ord('x'): "no_eye_contact"}
BLINK_KEYS = {ord('o'): "open", ord('c'): "closed"}


class FaceDetector:
    """Lightweight face detector using MediaPipe or OpenCV Haar cascade."""

    def __init__(self):
        self.mp_detector = None
        self.haar_detector = None
        self._load()

    def _load(self):
        try:
            import mediapipe as mp
            self.mp_face = mp.solutions.face_detection
            self.mp_detector = self.mp_face.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )
            print("✅ Using MediaPipe face detector")
        except ImportError:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar_detector = cv2.CascadeClassifier(cascade_path)
            print("✅ Using OpenCV Haar cascade detector")

    def detect(self, frame: np.ndarray) -> List[Tuple[int,int,int,int]]:
        """
        Detect faces in frame.
        Returns list of (x, y, w, h) bounding boxes.
        """
        if self.mp_detector:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_detector.process(rgb)
            boxes = []
            if results.detections:
                h, w = frame.shape[:2]
                for det in results.detections:
                    bb = det.location_data.relative_bounding_box
                    x = max(0, int(bb.xmin * w))
                    y = max(0, int(bb.ymin * h))
                    fw = int(bb.width * w)
                    fh = int(bb.height * h)
                    boxes.append((x, y, fw, fh))
            return boxes
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.haar_detector.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
            return [tuple(f) for f in faces] if len(faces) else []

    def crop_face(self, frame: np.ndarray, box: Tuple, pad: float = 0.25,
                  size: int = 224) -> Optional[np.ndarray]:
        """Crop and resize face region with padding."""
        x, y, w, h = box
        H, W = frame.shape[:2]
        px, py = int(w * pad), int(h * pad)
        x1 = max(0, x - px)
        y1 = max(0, y - py)
        x2 = min(W, x + w + px)
        y2 = min(H, y + h + py)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        return cv2.resize(crop, (size, size))


class DataCollector:
    """Main data collection class."""

    def __init__(self, output_dir: str, task: str = "emotion"):
        """
        Args:
            output_dir: Root directory for collected data
            task: "emotion" | "eye_contact" | "blink" | "gaze"
        """
        self.output_dir = Path(output_dir)
        self.task = task
        self.face_det = FaceDetector()

        # Set up label map
        self.label_map = {
            "emotion":     (EMOTION_CLASSES,     EMOTION_KEYS),
            "eye_contact": (EYE_CONTACT_CLASSES, EYE_KEYS),
            "blink":       (BLINK_CLASSES,       BLINK_KEYS),
            "gaze":        (GAZE_CLASSES,        {}),
        }
        self.classes, self.key_map = self.label_map.get(task, ([], {}))

        # Create output directories
        for cls in self.classes:
            (self.output_dir / task / cls).mkdir(parents=True, exist_ok=True)

        # Stats tracking
        self.stats = {cls: 0 for cls in self.classes}
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        print(f"📁 Output directory: {self.output_dir / task}")
        print(f"🏷️  Classes: {self.classes}")

    def _save_sample(self, frame: np.ndarray, label: str, face_only: bool = True):
        """Save a labeled sample to disk."""
        if label not in self.classes:
            return False

        if face_only:
            boxes = self.face_det.detect(frame)
            if not boxes:
                return False
            crop = self.face_det.crop_face(frame, boxes[0])
            if crop is None:
                return False
            save_frame = crop
        else:
            save_frame = frame

        ts = int(time.time() * 1000)
        filename = f"{self.session_id}_{ts}.jpg"
        path = self.output_dir / self.task / label / filename
        cv2.imwrite(str(path), save_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.stats[label] = self.stats.get(label, 0) + 1
        return True

    def collect_webcam(self, camera_id: int = 0, face_only: bool = True,
                       auto_capture: bool = False, auto_interval: float = 0.5):
        """
        Interactive webcam collection.

        Controls:
          [task keys] — label and save current frame
          [SPACE]     — save with last label (repeat)
          [q]         — quit
          [r]         — reset stats
        """
        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n" + "="*55)
        print(f"  WEBCAM COLLECTION — {self.task.upper()}")
        print("="*55)
        print("  Key shortcuts:")
        for key, label in self.key_map.items():
            print(f"    [{chr(key)}] → {label}")
        print("  [SPACE] = repeat last label")
        print("  [q] = quit")
        print("="*55 + "\n")

        last_label = None
        last_auto  = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            h, w = display.shape[:2]

            # Draw face boxes
            boxes = self.face_det.detect(frame)
            for (x, y, fw, fh) in boxes:
                cv2.rectangle(display, (x,y), (x+fw, y+fh), (0,255,0), 2)

            # HUD overlay
            cv2.rectangle(display, (0, 0), (w, 110), (0,0,0), -1)
            cv2.putText(display, f"Task: {self.task.upper()} | Face: {'✓' if boxes else '✗'}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(display, f"Last label: {last_label or 'None'}",
                        (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)

            y_stat = 85
            stat_str = "  ".join(f"{k}:{v}" for k,v in self.stats.items())
            cv2.putText(display, f"Stats: {stat_str}",
                        (10, y_stat), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

            # Key legend
            legend_parts = [f"{chr(k)}={l[:3]}" for k, l in self.key_map.items()]
            cv2.putText(display, "  ".join(legend_parts) + "  SPC=repeat  q=quit",
                        (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

            cv2.imshow("AI Interview Analyzer — Data Collector", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                self.stats = {cls: 0 for cls in self.classes}
            elif key == ord(' ') and last_label:
                saved = self._save_sample(frame, last_label, face_only)
                if saved:
                    print(f"  Saved: {last_label} (total: {self.stats[last_label]})")
            elif key in self.key_map:
                label = self.key_map[key]
                last_label = label
                saved = self._save_sample(frame, label, face_only)
                if saved:
                    print(f"  Saved: {label} (total: {self.stats[label]})")

            # Auto-capture mode
            if auto_capture and last_label and boxes:
                if time.time() - last_auto >= auto_interval:
                    self._save_sample(frame, last_label, face_only)
                    last_auto = time.time()

        cap.release()
        cv2.destroyAllWindows()
        self._print_summary()

    def collect_from_video(self, video_path: str, label: str,
                           sample_every_n_frames: int = 10, face_only: bool = True):
        """
        Extract labeled frames from a video file.

        Args:
            video_path: Path to video file
            label: Label to assign to all extracted frames
            sample_every_n_frames: Extract 1 frame every N frames
            face_only: Only save frames where a face is detected
        """
        if label not in self.classes:
            print(f"❌ Invalid label '{label}'. Valid: {self.classes}")
            return

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS)
        saved = 0
        frame_idx = 0

        print(f"📹 Processing: {Path(video_path).name}")
        print(f"   Frames: {total} | FPS: {fps:.1f} | Label: {label}")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % sample_every_n_frames != 0:
                continue

            if self._save_sample(frame, label, face_only):
                saved += 1
                if saved % 50 == 0:
                    pct = frame_idx / total * 100
                    print(f"   [{pct:.0f}%] Saved {saved} frames...")

        cap.release()
        print(f"✅ Done. Saved {saved} frames with label '{label}'")
        self._print_summary()

    def collect_from_image_folder(self, folder_path: str, label: str,
                                   face_only: bool = True):
        """
        Import images from a folder and label them.

        Args:
            folder_path: Folder containing images
            label: Label for all images
            face_only: Only save if face detected
        """
        folder = Path(folder_path)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images = [p for p in folder.iterdir() if p.suffix.lower() in exts]

        print(f"📁 Importing {len(images)} images as '{label}'...")
        saved = 0
        for img_path in images:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            if self._save_sample(frame, label, face_only):
                saved += 1

        print(f"✅ Saved {saved}/{len(images)} images")
        self._print_summary()

    def _print_summary(self):
        print("\n" + "─"*40)
        print("  COLLECTION SUMMARY")
        print("─"*40)
        total = sum(self.stats.values())
        for cls, count in self.stats.items():
            bar = "█" * (count // max(total // 30, 1))
            print(f"  {cls:18s}: {count:5d}  {bar}")
        print(f"  {'TOTAL':18s}: {total:5d}")
        print("─"*40)

    def get_dataset_stats(self) -> Dict:
        """Return current dataset statistics."""
        stats = {}
        for cls in self.classes:
            class_dir = self.output_dir / self.task / cls
            if class_dir.exists():
                count = len(list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")))
                stats[cls] = count
        return stats

    def balance_dataset(self, strategy: str = "undersample"):
        """
        Balance class distribution.

        Args:
            strategy: "undersample" (remove majority) | "oversample" (duplicate minority)
        """
        stats = self.get_dataset_stats()
        if not stats:
            return

        min_count = min(stats.values())
        max_count = max(stats.values())

        print(f"\n⚖️  Balancing dataset (strategy: {strategy})...")
        print(f"   Before: min={min_count}, max={max_count}")

        for cls in self.classes:
            class_dir = self.output_dir / self.task / cls
            if not class_dir.exists():
                continue

            files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            current = len(files)

            if strategy == "undersample" and current > min_count:
                # Remove excess files
                import random
                random.shuffle(files)
                for f in files[min_count:]:
                    f.unlink()
                print(f"   {cls}: {current} → {min_count}")

            elif strategy == "oversample" and current < max_count:
                # Duplicate files with augmentation
                need = max_count - current
                idx = 0
                for _ in range(need):
                    src = files[idx % len(files)]
                    img = cv2.imread(str(src))
                    if img is not None:
                        # Light augmentation
                        img = self._augment_single(img)
                        ts = int(time.time() * 1000) + idx
                        dst = class_dir / f"aug_{ts}.jpg"
                        cv2.imwrite(str(dst), img)
                    idx += 1
                print(f"   {cls}: {current} → {max_count}")

        print("✅ Balancing complete")

    @staticmethod
    def _augment_single(img: np.ndarray) -> np.ndarray:
        """Apply simple augmentation to a single image."""
        ops = np.random.choice(["flip","bright","contrast"], size=2, replace=False)
        for op in ops:
            if op == "flip":
                img = cv2.flip(img, 1)
            elif op == "bright":
                factor = np.random.uniform(0.7, 1.3)
                img = np.clip(img * factor, 0, 255).astype(np.uint8)
            elif op == "contrast":
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
                lab = cv2.merge([clahe.apply(l), a, b])
                img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return img


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect training data for facial models")
    parser.add_argument("--task",    choices=["emotion","eye_contact","blink","gaze"],
                        default="emotion", help="What to label")
    parser.add_argument("--mode",    choices=["webcam","video","folder"], default="webcam")
    parser.add_argument("--output",  default="datasets/raw", help="Output root directory")
    parser.add_argument("--source",  help="Video file or image folder path (for video/folder mode)")
    parser.add_argument("--label",   help="Label for video/folder mode")
    parser.add_argument("--camera",  type=int, default=0, help="Camera ID")
    parser.add_argument("--skip",    type=int, default=10, help="Sample every N frames (video mode)")
    parser.add_argument("--face-only", action="store_true", default=True, help="Crop faces only")
    parser.add_argument("--balance", choices=["undersample","oversample"], help="Balance dataset after collection")
    args = parser.parse_args()

    collector = DataCollector(args.output, args.task)

    if args.mode == "webcam":
        collector.collect_webcam(camera_id=args.camera, face_only=args.face_only)
    elif args.mode == "video":
        if not args.source or not args.label:
            print("❌ --source and --label required for video mode"); exit(1)
        collector.collect_from_video(args.source, args.label, args.skip, args.face_only)
    elif args.mode == "folder":
        if not args.source or not args.label:
            print("❌ --source and --label required for folder mode"); exit(1)
        collector.collect_from_image_folder(args.source, args.label, args.face_only)

    if args.balance:
        collector.balance_dataset(args.balance)
