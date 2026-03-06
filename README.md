#  AI Interview Analyzer

A production-grade AI system that analyzes interview recordings across **speech, vision, and language** dimensions — evaluating candidate performance using OpenAI Whisper, MediaPipe, DeepFace, HuggingFace BERT, and Claude AI.

Includes a full **custom model training system** so you can train your own facial expression, eye contact, blink, and gaze detection models from your own data.

---

## 🚀 Features

| Feature | Technology | Description |
|---------|------------|-------------|
| 🎙️ Speech Transcription | OpenAI Whisper | Converts audio/video to accurate timestamped text |
| ⚠️ Filler Word Detection | Custom NLP | Detects 30+ fillers: "um", "uh", "like", "you know", etc. |
| ⚡ Speaking Speed | Librosa + Math | WPM calculation with pace classification |
| 🎭 Sentiment Analysis | HuggingFace BERT | 3-class sentiment + tone markers + progression |
| 🏗️ Answer Structure | Rule-based NLP | STAR method detection, confidence indicators |
| 📚 Vocabulary Richness | Type-Token Ratio | Linguistic diversity measurement |
| 👁️ Eye Contact Detection | MediaPipe FaceMesh | Gaze direction, blink rate, attention timeline |
| 😮 Emotion Detection | DeepFace + BERT NLP | Facial expressions from video + transcript emotions |
| 🤖 AI Evaluation | Anthropic Claude | Expert HR scoring with hiring recommendation |
| 📊 Dashboard | Streamlit | 7-tab interactive results interface |
| 🧠 Custom Model Trainer | PyTorch | Train your own models from scratch or fine-tune pretrained ones |

---

## 📁 Project Structure

```
ai_interview_analyzer/
│
├── app.py                        # Streamlit dashboard — main entry point (7 tabs)
├── transcribe_audio.py           # OpenAI Whisper speech-to-text
├── analyze_speech.py             # Filler words, WPM, vocabulary, STAR structure
├── sentiment_analysis.py         # BERT sentiment analysis + tone markers
├── eye_contact_detector.py       # MediaPipe FaceMesh eye contact & gaze tracking
├── emotion_detector.py           # DeepFace facial + HuggingFace text emotion
├── interview_evaluator.py        # Claude AI evaluation report generator
├── requirements.txt              # Runtime dependencies
│
├── utils/
│   ├── filler_words.py           # Filler word lexicon & severity scoring
│   └── speech_metrics.py        # WPM, acoustic features, fluency profiling
│
└── custom_model_trainer/         # Train your own models
    ├── train_app.py              # Streamlit training dashboard (5 tabs)
    ├── quick_train.py            # One-command CLI training script
    ├── requirements_train.txt    # Training-specific dependencies
    │
    ├── data/
    │   ├── collect_data.py       # Webcam / video / folder data collection
    │   └── dataset.py            # PyTorch Datasets, augmentations, DataLoaders
    │
    ├── models/
    │   └── architectures.py      # 8 model architectures (CNN to EfficientNet)
    │
    ├── train/
    │   └── trainer.py            # Full training engine with callbacks
    │
    ├── evaluate/
    │   └── evaluate.py           # Metrics, confusion matrix, Grad-CAM, ROC curves
    │
    └── export/
        └── export_model.py       # TorchScript, ONNX, INT8 quantization, benchmark
```

---

## ⚙️ Installation

### 1. Set up environment

```bash
cd ai_interview_analyzer
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 2. Install runtime dependencies

```bash
pip install -r requirements.txt
```

### 3. Install ffmpeg (required for video files)

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows — download from https://ffmpeg.org and add to PATH
```

### 4. Install vision dependencies

```bash
pip install mediapipe deepface fer tf-keras
```

### 5. Set Claude API key (optional — enables AI evaluation)

```bash
export ANTHROPIC_API_KEY="your-api-key-here"   # Linux/macOS
set ANTHROPIC_API_KEY=your-api-key-here         # Windows
```

> Without the API key the system falls back to rule-based scoring automatically.

---

## 🏃 Running the Application

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 📖 Usage

1. **Upload** an interview audio (MP3, WAV, M4A, FLAC) or video (MP4, MKV, MOV, AVI)
   — OR — paste a transcript directly in the text tab
2. **Configure** analysis settings in the sidebar
3. **Click** "🚀 Analyze Interview"
4. **View** results across **7 tabs**:

| Tab | Content |
|-----|---------|
| 📝 Transcript | Full timestamped transcript with word count and duration |
| 🗣️ Speech Metrics | WPM, filler words, vocabulary richness, STAR structure |
| 🎭 Sentiment | Sentiment score, tone markers, progression chart |
| 👁️ Eye Contact | Gaze distribution, attention timeline, blink rate, head pose |
| 😮 Emotions | Facial emotions (video) + transcript emotions (NLP), coaching feedback |
| 🤖 AI Evaluation | Claude-generated scores, strengths, weaknesses, hiring recommendation |
| 📄 Report | Full summary table + JSON export download |

---

## 📊 Full Analysis Pipeline

```
Audio / Video Input
        │
        ▼
┌─────────────────────────────┐
│  Whisper Transcription       │  → Timestamped transcript
└─────────────────────────────┘
        │
        ├──────────────────────────────────────────────────┐
        ▼                                                  ▼
┌─────────────────────────┐                  ┌────────────────────────┐
│  Speech / Text Analysis  │                  │  Vision Analysis        │
│  ├── Filler Detection    │                  │  ├── Eye Contact        │
│  ├── WPM & Pace          │                  │  │   (MediaPipe Iris)   │
│  ├── Vocabulary (TTR)    │                  │  ├── Gaze Direction     │
│  ├── STAR Structure      │                  │  ├── Blink Rate         │
│  └── BERT Sentiment      │                  │  ├── Head Pose          │
└─────────────────────────┘                  │  └── Facial Emotions    │
        │                                    │      (DeepFace/FER)     │
        │                                    └────────────────────────┘
        └──────────────┬───────────────────────────────────┘
                       ▼
        ┌──────────────────────────┐
        │  NLP Emotion Analysis    │  → BERT text emotions (7 classes)
        └──────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────┐
        │  Claude AI Evaluation    │  → Scored report + hiring decision
        └──────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────┐
        │  Streamlit Dashboard     │  → 7-tab interactive display
        └──────────────────────────┘
```

---

## 👁️ Eye Contact Detection

Uses **MediaPipe FaceMesh** (468 facial landmarks) to analyse gaze frame-by-frame.

| Signal | Method | Output |
|--------|--------|--------|
| Iris position | Centroid of 4 iris landmarks relative to eye bounding box | Gaze direction |
| Head pose | `cv2.solvePnP` with 6-point 3-D face model | Yaw / Pitch / Roll |
| Blink detection | Eye Aspect Ratio (EAR) threshold | Blink count & rate |
| Attention timeline | Per-5-second bucket aggregation | Engagement over time |

**Gaze categories:** Camera · Left · Right · Down · Up · Away

**Engagement score** (0–10) = weighted combination of eye contact %, face detection %, blink normality.

---

## 😮 Emotion Detection — Dual Channel

### Channel 1 — Facial (Computer Vision)
- **DeepFace** (primary) with RetinaFace detection backbone
- **FER** library auto-loaded as fallback
- Detects 7 expressions per video frame: angry · disgust · fear · happy · neutral · sad · surprise
- Tracks positive/neutral/negative ratios and emotion arc (Improving / Declining / Stable / Mixed)

### Channel 2 — Transcript (NLP)
- `j-hartmann/emotion-english-distilroberta-base` (HuggingFace)
- 7-class emotion classification from interview text
- Per-sentence segment analysis with progression tracking

---

## 📈 AI Evaluation Categories

| Category | Weight | What's Measured |
|----------|--------|-----------------|
| Communication Clarity | 25% | Fluency, vocabulary richness, filler rate |
| Confidence | 20% | Language confidence signals, sentiment |
| Technical Depth | 25% | Domain terminology, technical vocabulary |
| Conciseness | 15% | Response length and relevance |
| Professionalism | 15% | Professional tone, absence of negative signals |

**Hiring recommendations:** Strong Hire · Hire · Borderline · No Hire · Strong No Hire

---

## 🧠 Custom Model Trainer

Train your own models on your own data — no cloud service needed.

### Quick Start

```bash
cd custom_model_trainer
pip install -r requirements_train.txt

# Step 1 — Collect data (webcam, press keys to label)
python data/collect_data.py --task emotion --mode webcam

# Step 2 — Split dataset
python -c "
from data.dataset import split_dataset
split_dataset('datasets/raw/emotion', 'datasets/split/emotion', 'emotion')
"

# Step 3 — Train (one command)
python quick_train.py --task emotion --model mobilenet_v2 --epochs 50 --export

# Or launch the full GUI
streamlit run train_app.py
```

### Trainable Tasks

| Task | Classes | Replaces |
|------|---------|---------|
| `emotion` | angry · disgust · fear · happy · neutral · sad · surprise | DeepFace |
| `eye_contact` | eye_contact · no_eye_contact | MediaPipe gaze |
| `blink` | open · closed | EAR-based detection |
| `gaze` | camera · left · right · down · up | Head pose heuristics |

### 8 Model Architectures

| Model | Params | Speed | Best For |
|-------|--------|-------|----------|
| `custom_cnn` | ~3M | ⚡⚡⚡ | Quick experiments, very small datasets |
| `mobilenet_v2` | ~3.4M | ⚡⚡⚡ | **Recommended — best production balance** |
| `resnet18` | ~11M | ⚡⚡ | Standard accuracy |
| `resnet34` | ~21M | ⚡⚡ | Higher accuracy |
| `resnet50` | ~25M | ⚡ | Best accuracy, needs GPU |
| `efficientnet_b0` | ~5.3M | ⚡⚡ | Best accuracy/size ratio |
| `efficientnet_b2` | ~9.1M | ⚡ | Highest accuracy |
| `eye_contact_net` | ~800K | ⚡⚡⚡ | Eye contact binary only |

### Training Features

- ✅ ImageNet pretrained weights (transfer learning)
- ✅ Label smoothing, Focal loss, weighted cross-entropy
- ✅ Mixup augmentation
- ✅ OneCycleLR, CosineAnnealing, WarmupCosine schedulers
- ✅ Early stopping with best-weight restore
- ✅ Mixed precision (FP16) on GPU
- ✅ Balanced batch sampling for imbalanced data
- ✅ Squeeze-and-Excitation attention blocks
- ✅ TensorBoard logging
- ✅ Per-class accuracy + Grad-CAM visualizations
- ✅ Export to TorchScript + ONNX + INT8 quantized

### Training Dashboard (5 tabs)

| Tab | Content |
|-----|---------|
| 📦 Data Collection | Webcam / video / folder import with live preview |
| 🗂️ Dataset Manager | Split, balance, visualize class distribution |
| 🚀 Train Model | Full hyperparameter config + live accuracy curves |
| 📊 Evaluate | Confusion matrix, ROC curves, Grad-CAM, per-class metrics |
| 📤 Export & Deploy | TorchScript / ONNX / INT8 export + benchmark |

---

## 🔧 Configuration Options

| Setting | Options | Default | Description |
|---------|---------|---------|-------------|
| Whisper Model | tiny / base / small / medium | base | Accuracy vs speed tradeoff |
| Sentiment Analysis | On / Off | On | BERT sentiment |
| Eye Contact Detection | On / Off | On | Requires video file |
| Emotion Detection | On / Off | On | Video + transcript |
| AI Evaluation | On / Off | On | Claude API |

---

## 🛠️ CLI Usage

Each module can also be run standalone:

```bash
# Transcription only
python transcribe_audio.py interview.mp4 base

# Eye contact analysis only
python eye_contact_detector.py interview.mp4

# Emotion detection only
python emotion_detector.py interview.mp4

# Train a model (CLI)
cd custom_model_trainer
python quick_train.py --task emotion --model mobilenet_v2 --epochs 50

# Collect training data
python custom_model_trainer/data/collect_data.py --task emotion --mode webcam

# Evaluate trained model
python custom_model_trainer/evaluate/evaluate.py \
  --checkpoint saved_models/emotion/checkpoint_best.pt \
  --test-dir datasets/split/emotion/test \
  --model mobilenet_v2

# Export trained model
python custom_model_trainer/export/export_model.py \
  --checkpoint saved_models/emotion/checkpoint_best.pt \
  --task emotion --model mobilenet_v2
```

---

## 📦 Dependencies

### Runtime (`requirements.txt`)

| Package | Purpose |
|---------|---------|
| `openai-whisper` | Speech-to-text transcription |
| `transformers` | BERT sentiment + emotion NLP |
| `torch` | PyTorch backend |
| `anthropic` | Claude API |
| `mediapipe` | FaceMesh eye contact detection |
| `deepface` | Facial emotion recognition |
| `fer` | Facial emotion fallback |
| `opencv-python` | Video frame processing |
| `librosa` | Audio feature extraction |
| `streamlit` | Web dashboard |

### Training (`custom_model_trainer/requirements_train.txt`)

| Package | Purpose |
|---------|---------|
| `torchvision` | Pretrained model weights |
| `scikit-learn` | Evaluation metrics |
| `onnx` + `onnxruntime` | Model export + benchmark |
| `tensorboard` | Training visualization |
| `albumentations` | Advanced augmentation |

---

## 🎯 Sample Output

```
┌─────────────────────────────────────────────────┐
│         AI INTERVIEW ANALYSIS — Jane Doe         │
├─────────┬─────────┬──────────┬───────────────────┤
│  Score  │   WPM   │ Fillers  │    Eye Contact     │
│  7.8/10 │   142   │  4 (2%)  │   71% — Excellent  │
├─────────┴─────────┴──────────┴───────────────────┤
│ Dominant Emotion: Happy (😊) · Sentiment: Positive│
│ Emotion Arc: Consistently Positive               │
├──────────────────────────────────────────────────┤
│  Communication Clarity   ████████░░  8/10        │
│  Confidence              ███████░░░  7/10        │
│  Technical Depth         ██████░░░░  6/10        │
│  Conciseness             ████████░░  8/10        │
│  Professionalism         ████████░░  8/10        │
├──────────────────────────────────────────────────┤
│  🟩  RECOMMENDATION: HIRE  │  Grade: B           │
└──────────────────────────────────────────────────┘
```

---

## 📝 License

MIT License — free to use, modify, and distribute.
