"""
train_app.py
────────────
Streamlit Training Dashboard for AI Interview Analyzer
Complete GUI to train your own facial analysis models:

  Tab 1 — Data Collection    : Webcam / video / folder import
  Tab 2 — Dataset Manager    : Split, balance, visualize dataset
  Tab 3 — Model Training     : Configure & run training with live curves
  Tab 4 — Evaluation         : Test metrics, confusion matrix, Grad-CAM
  Tab 5 — Export & Deploy    : Export to ONNX / TorchScript / quantized
"""

import os
import sys
import json
import time
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="AI Interview Analyzer — Model Trainer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""<style>
.main{padding-top:.5rem}
.train-card{background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
  border-radius:12px;padding:1.2rem;color:white;margin:.3rem 0;
  box-shadow:0 4px 15px rgba(0,0,0,.3)}
.card-val{font-size:2rem;font-weight:700;line-height:1.1}
.card-lbl{font-size:.78rem;opacity:.8;margin-top:.2rem}
.task-card{background:#f8f9fa;border:2px solid #dee2e6;border-radius:10px;
  padding:1rem;cursor:pointer;text-align:center;transition:all .2s}
.task-card:hover{border-color:#2d6a9f;background:#e8f4fd}
.task-card.active{border-color:#27ae60;background:#eafaf1}
.arch-row{background:#fff;border:1px solid #e0e0e0;border-radius:8px;
  padding:.8rem;margin:.3rem 0}
.g-box{background:#eafaf1;border-left:4px solid #27ae60;padding:9px 14px;border-radius:6px;margin:4px 0}
.w-box{background:#fef9e7;border-left:4px solid #f39c12;padding:9px 14px;border-radius:6px;margin:4px 0}
.i-box{background:#e8f4fd;border-left:4px solid #2980b9;padding:9px 14px;border-radius:6px;margin:4px 0}
.e-box{background:#fdedec;border-left:4px solid #e74c3c;padding:9px 14px;border-radius:6px;margin:4px 0}
.metric-pill{display:inline-block;background:#f0f4ff;border:1px solid #c5d5f0;
  border-radius:20px;padding:4px 13px;font-size:.8rem;color:#2c4a7c;margin:3px;font-weight:500}
</style>""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
BASE_DIR     = Path("custom_model_trainer")
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR   = BASE_DIR / "saved_models"
EXPORTS_DIR  = BASE_DIR / "exported_models"

TASK_INFO = {
    "emotion":     {"icon":"😮", "classes":["angry","disgust","fear","happy","neutral","sad","surprise"], "desc":"Recognize 7 facial expressions", "input":224},
    "eye_contact": {"icon":"👁️", "classes":["eye_contact","no_eye_contact"],                             "desc":"Binary eye contact detection",  "input":112},
    "blink":       {"icon":"👀", "classes":["open","closed"],                                              "desc":"Eye open/closed detection",     "input":64},
    "gaze":        {"icon":"🎯", "classes":["camera","left","right","down","up"],                          "desc":"5-direction gaze estimation",   "input":112},
}

MODEL_INFO = {
    "custom_cnn":      {"speed":"⚡⚡⚡","acc":"★★★☆☆","params":"~3M",   "pretrained":False,"desc":"Scratch CNN — fastest training, limited data friendly"},
    "mobilenet_v2":    {"speed":"⚡⚡⚡","acc":"★★★★☆","params":"~3.4M", "pretrained":True, "desc":"MobileNetV2 — best production choice"},
    "resnet18":        {"speed":"⚡⚡☆", "acc":"★★★★☆","params":"~11M",  "pretrained":True, "desc":"ResNet18 — solid accuracy, widely used"},
    "resnet34":        {"speed":"⚡⚡☆", "acc":"★★★★★","params":"~21M",  "pretrained":True, "desc":"ResNet34 — higher accuracy, slower"},
    "resnet50":        {"speed":"⚡☆☆",  "acc":"★★★★★","params":"~25M",  "pretrained":True, "desc":"ResNet50 — best accuracy, needs GPU"},
    "efficientnet_b0": {"speed":"⚡⚡☆", "acc":"★★★★★","params":"~5.3M", "pretrained":True, "desc":"EfficientNet-B0 — best accuracy/size"},
    "eye_contact_net": {"speed":"⚡⚡⚡","acc":"★★★★☆","params":"~800K", "pretrained":False,"desc":"Specialized eye contact binary net"},
}

# ── Session state ──────────────────────────────────────────────────────────────
for k, v in [("selected_task","emotion"),("training_active",False),
              ("training_history",None),("eval_metrics",None),
              ("dataset_stats",{}),("collection_log",[])]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Helpers ────────────────────────────────────────────────────────────────────
def kpi(col, val, lbl, delta=None, color=None):
    c = color or "#2d6a9f"
    col.markdown(f"""<div class="train-card">
        <div class="card-val">{val}</div>
        <div class="card-lbl">{lbl}</div>
    </div>""", unsafe_allow_html=True)

def get_dataset_stats(task: str) -> Dict:
    task_dir = DATASETS_DIR / "split" / task
    if not task_dir.exists():
        task_dir = DATASETS_DIR / "raw" / task
    stats = {}
    for split in ["train","val","test",""]:
        split_dir = task_dir / split if split else task_dir
        if not split_dir.exists():
            continue
        classes = TASK_INFO[task]["classes"]
        for cls in classes:
            cls_dir = split_dir / cls
            if cls_dir.exists():
                count = len(list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")))
                key = f"{split}/{cls}" if split else cls
                stats[key] = count
    return stats

def get_checkpoint_info(task: str) -> Optional[Dict]:
    ckpt_dir = MODELS_DIR / task
    best = ckpt_dir / "checkpoint_best.pt"
    cfg  = ckpt_dir / "model_config.json"
    if best.exists():
        info = {"path": str(best), "size_mb": best.stat().st_size/1024/1024}
        if cfg.exists():
            with open(cfg) as f:
                info.update(json.load(f))
        return info
    return None


# ── Header ─────────────────────────────────────────────────────────────────────
c1, c2 = st.columns([1, 10])
c1.markdown("# 🧠")
with c2:
    st.title("Custom Model Trainer")
    st.caption("Train your own facial expression, eye contact, and gaze detection models from scratch")
st.markdown("---")

# ── 5 tabs ─────────────────────────────────────────────────────────────────────
t1,t2,t3,t4,t5 = st.tabs([
    "📦 Data Collection",
    "🗂️ Dataset Manager",
    "🚀 Train Model",
    "📊 Evaluate",
    "📤 Export & Deploy",
])

# ══════════════════════════════════════════════════════════════════════
# TAB 1 — DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════
with t1:
    st.markdown("## 📦 Data Collection")
    st.markdown("Collect training data from webcam, video files, or import image folders.")

    # Task selection
    st.subheader("1️⃣ Select Task")
    task_cols = st.columns(4)
    for i, (task_key, tinfo) in enumerate(TASK_INFO.items()):
        with task_cols[i]:
            active = "✅ " if st.session_state.selected_task == task_key else ""
            if st.button(f"{active}{tinfo['icon']} {task_key.replace('_',' ').title()}",
                          use_container_width=True,
                          type="primary" if st.session_state.selected_task == task_key else "secondary"):
                st.session_state.selected_task = task_key
                st.rerun()
            st.caption(tinfo["desc"])
            st.markdown(f"**Classes:** {', '.join(tinfo['classes'])}")

    st.markdown("---")
    task = st.session_state.selected_task
    tinfo = TASK_INFO[task]

    # Collection mode tabs
    cmode1, cmode2, cmode3 = st.tabs(["🎥 Webcam", "📹 From Video", "📁 Import Folder"])

    with cmode1:
        st.subheader("🎥 Live Webcam Collection")
        st.markdown(f'<div class="i-box">Collect labeled face images directly from your webcam.<br>'
                    f'Classes: <strong>{", ".join(tinfo["classes"])}</strong></div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            camera_id    = st.number_input("Camera ID", min_value=0, max_value=5, value=0)
            face_only    = st.checkbox("Crop faces only (recommended)", value=True)
            auto_capture = st.checkbox("Auto-capture mode", value=False)
        with col_b:
            auto_interval = st.slider("Auto-capture interval (s)", 0.2, 3.0, 0.8, 0.1,
                                       disabled=not auto_capture)
            output_dir = st.text_input("Output directory", value=str(DATASETS_DIR / "raw"))

        st.markdown("**Keyboard shortcuts during collection:**")
        shortcuts = {"emotion":     {"a":"angry","d":"disgust","f":"fear","h":"happy","n":"neutral","s":"sad","u":"surprise"},
                     "eye_contact": {"e":"eye_contact","x":"no_eye_contact"},
                     "blink":       {"o":"open","c":"closed"},
                     "gaze":        {"1":"camera","2":"left","3":"right","4":"down","5":"up"}}
        sc = shortcuts.get(task, {})
        pills = " ".join(f'<span class="metric-pill">[{k}] = {v}</span>' for k,v in sc.items())
        st.markdown(pills + ' <span class="metric-pill">[SPACE] = repeat last</span>'
                    + ' <span class="metric-pill">[Q] = quit</span>', unsafe_allow_html=True)

        if st.button("▶️ Start Webcam Collection", type="primary", use_container_width=True):
            st.markdown(f'<div class="w-box">🎥 Run this command in your terminal to start collection:<br>'
                        f'<code>python custom_model_trainer/data/collect_data.py '
                        f'--task {task} --mode webcam --output {output_dir} '
                        f'{"--face-only" if face_only else ""} '
                        f'{"--auto-capture" if auto_capture else ""}</code></div>', unsafe_allow_html=True)

    with cmode2:
        st.subheader("📹 Extract from Video Files")
        st.markdown(f'<div class="i-box">Extract labeled frames from existing video files at a set sampling rate.</div>', unsafe_allow_html=True)

        uploaded_videos = st.file_uploader("Upload video files",
                                            type=["mp4","avi","mkv","mov"],
                                            accept_multiple_files=True)
        v_label   = st.selectbox("Label for all uploaded videos", tinfo["classes"])
        v_skip    = st.slider("Sample every N frames", 1, 30, 8)
        v_out_dir = st.text_input("Output directory", value=str(DATASETS_DIR / "raw"), key="vid_out")

        if uploaded_videos:
            st.success(f"✅ {len(uploaded_videos)} video(s) ready")

        if st.button("📥 Extract Frames", type="primary",
                      disabled=not uploaded_videos, use_container_width=True):
            with st.spinner("Extracting frames..."):
                saved_total = 0
                for vid in uploaded_videos:
                    with tempfile.NamedTemporaryFile(suffix=Path(vid.name).suffix, delete=False) as tmp:
                        tmp.write(vid.read())
                        tmp_path = tmp.name
                    try:
                        sys.path.insert(0, "custom_model_trainer")
                        from data.collect_data import DataCollector
                        collector = DataCollector(v_out_dir, task)
                        collector.collect_from_video(tmp_path, v_label, v_skip, face_only=True)
                        saved_total += sum(collector.stats.values())
                    except Exception as e:
                        st.error(f"❌ {vid.name}: {e}")
                    finally:
                        os.unlink(tmp_path)
                st.success(f"✅ Extracted frames from {len(uploaded_videos)} video(s)")

    with cmode3:
        st.subheader("📁 Import Image Folder")
        st.markdown(f'<div class="i-box">Import images from a folder. '
                    f'Each image will be labeled and processed (face detection + crop).</div>', unsafe_allow_html=True)

        imported_imgs = st.file_uploader("Upload images",
                                          type=["jpg","jpeg","png","bmp"],
                                          accept_multiple_files=True,
                                          key="import_imgs")
        i_label   = st.selectbox("Label", tinfo["classes"], key="import_label")
        i_out_dir = st.text_input("Output directory", value=str(DATASETS_DIR / "raw"), key="img_out")

        if imported_imgs:
            st.success(f"✅ {len(imported_imgs)} images ready")

        if st.button("📥 Import & Label", type="primary",
                      disabled=not imported_imgs, use_container_width=True):
            with st.spinner("Processing images..."):
                import cv2
                out_dir_path = Path(i_out_dir) / task / i_label
                out_dir_path.mkdir(parents=True, exist_ok=True)
                saved = 0
                for img_file in imported_imgs:
                    arr = np.frombuffer(img_file.read(), np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is None: continue
                    ts = int(time.time()*1000) + saved
                    cv2.imwrite(str(out_dir_path / f"import_{ts}.jpg"), frame)
                    saved += 1
                st.success(f"✅ Saved {saved} images as '{i_label}'")

    # Live dataset stats
    st.markdown("---")
    st.subheader("📊 Current Dataset")
    stats = get_dataset_stats(task)
    if stats:
        raw_stats = {k.split("/")[-1]: v for k,v in stats.items() if "/" not in k}
        if raw_stats:
            sdf = pd.DataFrame(list(raw_stats.items()), columns=["Class","Images"])
            total = sdf["Images"].sum()
            st.metric("Total Images", total)
            st.bar_chart(sdf.set_index("Class"), height=220)

            min_cls = sdf.loc[sdf["Images"].idxmin()]
            max_cls = sdf.loc[sdf["Images"].idxmax()]
            imbalance = max_cls["Images"] / max(min_cls["Images"], 1)
            if imbalance > 3:
                st.markdown(f'<div class="w-box">⚠️ Dataset is imbalanced ({imbalance:.1f}×). Consider balancing before training.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="g-box">✅ Dataset is reasonably balanced.</div>', unsafe_allow_html=True)
    else:
        st.info("No data collected yet. Use the tools above to collect training data.")

# ══════════════════════════════════════════════════════════════════════
# TAB 2 — DATASET MANAGER
# ══════════════════════════════════════════════════════════════════════
with t2:
    st.markdown("## 🗂️ Dataset Manager")
    task = st.session_state.selected_task

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("✂️ Split Dataset")
        val_split  = st.slider("Validation split", 0.05, 0.30, 0.15, 0.05)
        test_split = st.slider("Test split",       0.05, 0.25, 0.10, 0.05)
        train_pct  = round(1.0 - val_split - test_split, 2)
        st.markdown(f'<div class="i-box">Train: <strong>{train_pct:.0%}</strong> | Val: <strong>{val_split:.0%}</strong> | Test: <strong>{test_split:.0%}</strong></div>', unsafe_allow_html=True)

        src_dir = st.text_input("Source directory (raw)", value=str(DATASETS_DIR / "raw" / task))
        dst_dir = st.text_input("Output directory", value=str(DATASETS_DIR / "split" / task))

        if st.button("✂️ Split Dataset", use_container_width=True, type="primary"):
            with st.spinner("Splitting..."):
                try:
                    sys.path.insert(0, "custom_model_trainer")
                    from data.dataset import split_dataset
                    counts = split_dataset(src_dir, dst_dir, task, val_split, test_split)
                    st.success("✅ Split complete!")
                    st.json(counts)
                except Exception as e:
                    st.error(f"❌ {e}")

    with col_r:
        st.subheader("⚖️ Balance Dataset")
        balance_strategy = st.radio("Strategy",
                                     ["undersample", "oversample"],
                                     horizontal=True,
                                     help="Undersample: remove majority class extras\nOversample: duplicate minority class images")
        balance_src = st.text_input("Directory to balance", value=str(DATASETS_DIR / "raw" / task), key="bal_src")

        st.markdown(f"""**Undersample**: Removes excess images from majority classes.  
        Fast but loses data.

        **Oversample**: Duplicates minority class images with augmentation.  
        Keeps all data but can cause overfitting.""")

        if st.button("⚖️ Balance Dataset", use_container_width=True):
            with st.spinner("Balancing..."):
                try:
                    from data.collect_data import DataCollector
                    collector = DataCollector(str(DATASETS_DIR / "raw"), task)
                    collector.balance_dataset(balance_strategy)
                    st.success("✅ Balance complete!")
                except Exception as e:
                    st.error(f"❌ {e}")

    st.markdown("---")
    st.subheader("📊 Dataset Split Summary")
    split_dir = Path(DATASETS_DIR / "split" / task)
    if split_dir.exists():
        rows = []
        for split in ["train","val","test"]:
            sd = split_dir / split
            if sd.exists():
                for cls in TASK_INFO[task]["classes"]:
                    cls_dir = sd / cls
                    if cls_dir.exists():
                        count = len(list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")))
                        rows.append({"Split": split.title(), "Class": cls, "Images": count})
        if rows:
            df = pd.DataFrame(rows)
            pivot = df.pivot(index="Class", columns="Split", values="Images").fillna(0)
            st.dataframe(pivot.astype(int), use_container_width=True)

            # Download info
            total = df["Images"].sum()
            st.metric("Total Samples", int(total))
    else:
        st.info("Split the dataset first using the panel above.")

    st.markdown("---")
    st.subheader("📥 Download Public Datasets")
    st.markdown("""
    | Dataset | Task | Images | Download |
    |---------|------|--------|---------|
    | **FER2013** | Emotion (7 classes) | 35,887 | [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) |
    | **RAF-DB** | Emotion (7 classes) | 29,672 | [Site](http://www.whdeng.cn/RAF/model1.html) |
    | **AffectNet** | Emotion (8 classes) | 450K | [Site](http://mohammadmahoor.com/affectnet/) |
    | **CEW Dataset** | Eye Open/Closed | 4,800 | [GitHub](https://github.com/hkzheng/CEW) |
    | **MPIIGaze** | Gaze Estimation | 213K | [Site](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-datasets/mpii-gaze) |

    After downloading, use the **Import Folder** tool in Tab 1 to load the data.
    """)

# ══════════════════════════════════════════════════════════════════════
# TAB 3 — TRAIN MODEL
# ══════════════════════════════════════════════════════════════════════
with t3:
    st.markdown("## 🚀 Train Your Custom Model")
    task  = st.session_state.selected_task
    tinfo = TASK_INFO[task]

    c_arch, c_hyper = st.columns(2)

    # ── Architecture ────────────────────────────────────────────────
    with c_arch:
        st.subheader("🏗️ Architecture")
        model_name = st.selectbox("Model", list(MODEL_INFO.keys()), index=1,
                                   format_func=lambda x: f"{x}  ({MODEL_INFO[x]['speed']} speed | {MODEL_INFO[x]['acc']} acc)")

        minfo = MODEL_INFO[model_name]
        st.markdown(f"""
        <div class="arch-row">
            <strong>{model_name}</strong><br>
            <span class="metric-pill">⚡ {minfo['speed']}</span>
            <span class="metric-pill">★ {minfo['acc']}</span>
            <span class="metric-pill">📦 {minfo['params']}</span>
            <span class="metric-pill">{'🎁 Pretrained' if minfo['pretrained'] else '🔨 Scratch'}</span><br>
            <small>{minfo['desc']}</small>
        </div>""", unsafe_allow_html=True)

        pretrained = st.checkbox("Use pretrained weights (ImageNet)", value=minfo["pretrained"],
                                  disabled=not minfo["pretrained"])
        dropout    = st.slider("Dropout rate", 0.1, 0.7, 0.4, 0.05)

    # ── Hyperparameters ─────────────────────────────────────────────
    with c_hyper:
        st.subheader("⚙️ Hyperparameters")
        num_epochs    = st.slider("Epochs", 5, 200, 50)
        batch_size    = st.select_slider("Batch size", [8, 16, 32, 64, 128], value=32)
        lr            = st.select_slider("Learning rate",
                                          [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                                          value=1e-3,
                                          format_func=lambda x: f"{x:.0e}")
        optimizer     = st.selectbox("Optimizer", ["adamw","adam","sgd","rmsprop"])
        scheduler     = st.selectbox("LR Scheduler", ["onecycle","cosine","warmup_cosine","step","plateau"])
        loss_type     = st.selectbox("Loss Function", ["label_smoothing","cross_entropy","focal"])
        mixup_alpha   = st.slider("Mixup alpha (0=off)", 0.0, 0.5, 0.2, 0.05)

    st.markdown("---")
    c_adv, c_data = st.columns(2)
    with c_adv:
        st.subheader("🔧 Advanced")
        use_class_weights = st.checkbox("Class-weighted loss", value=True)
        aggressive_aug    = st.checkbox("Aggressive augmentation (recommended for <2000 samples)", value=False)
        balanced_sampling = st.checkbox("Balanced batch sampling", value=True)
        early_stopping    = st.slider("Early stopping patience", 3, 30, 12)
        gradient_clip     = st.slider("Gradient clipping", 0.0, 5.0, 1.0, 0.5)
        workers           = st.slider("DataLoader workers", 0, 8, 4)

    with c_data:
        st.subheader("📁 Directories")
        train_dir = st.text_input("Train directory", value=str(DATASETS_DIR / "split" / task / "train"))
        val_dir   = st.text_input("Val directory",   value=str(DATASETS_DIR / "split" / task / "val"))
        output_dir= st.text_input("Save model to",  value=str(MODELS_DIR / task))

    st.markdown("---")

    # ── Train button ────────────────────────────────────────────────
    _, btn_col, _ = st.columns([1,2,1])
    with btn_col:
        if st.button("🚀 Start Training", use_container_width=True, type="primary",
                      disabled=st.session_state.training_active):
            # Validate
            if not Path(train_dir).exists():
                st.error(f"❌ Train directory not found: {train_dir}")
                st.stop()
            if not Path(val_dir).exists():
                st.error(f"❌ Val directory not found: {val_dir}")
                st.stop()

            # Run training
            st.session_state.training_active = True
            progress      = st.progress(0)
            status        = st.empty()
            metrics_chart = st.empty()
            class_chart   = st.empty()
            history       = {"epoch":[], "train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[], "lr":[]}

            def progress_cb(info):
                ep = info["epoch"]; total = info["total_epochs"]
                history["epoch"].append(ep)
                history["train_loss"].append(info["train_loss"])
                history["train_acc"].append(info["train_acc"])
                history["val_loss"].append(info["val_loss"])
                history["val_acc"].append(info["val_acc"])
                history["lr"].append(info["lr"])
                progress.progress(ep / total)
                star = "⭐ " if info["is_best"] else ""
                status.markdown(
                    f"**{star}Epoch {ep}/{total}** | "
                    f"Train: {info['train_acc']:.2%} | "
                    f"Val: **{info['val_acc']:.2%}** | "
                    f"LR: {info['lr']:.2e}"
                )
                if len(history["epoch"]) > 1:
                    df = pd.DataFrame(history).set_index("epoch")
                    metrics_chart.line_chart(df[["train_acc","val_acc"]], height=200)

            try:
                sys.path.insert(0, "custom_model_trainer")
                from models.architectures import build_model
                from data.dataset import create_dataloaders
                from train.trainer import Trainer

                classes = tinfo["classes"]
                train_loader, val_loader, classes = create_dataloaders(
                    train_dir, val_dir, task=task,
                    batch_size=batch_size, num_workers=workers,
                    balanced_sampling=balanced_sampling,
                    aggressive_aug=aggressive_aug
                )

                model = build_model(model_name, len(classes),
                                     pretrained=pretrained, dropout=dropout)

                trainer = Trainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    classes=classes,
                    output_dir=output_dir,
                    optimizer_name=optimizer, lr=lr,
                    scheduler_name=scheduler,
                    loss_type=loss_type,
                    label_smoothing=0.1 if loss_type == "label_smoothing" else 0.0,
                    use_class_weights=use_class_weights,
                    mixup_alpha=mixup_alpha,
                    num_epochs=num_epochs,
                    early_stopping_patience=early_stopping,
                    gradient_clip=gradient_clip,
                    progress_callback=progress_cb,
                )

                results = trainer.train()
                trainer.save_model_config(model_name, task, {"input_size": tinfo["input"]})

                st.session_state.training_history = results["history"]
                st.session_state.training_active  = False

                st.success(f"""
                ✅ Training complete!
                - Best Val Accuracy: **{results['best_val_acc']:.2%}**
                - Best Epoch: **{results['best_epoch']}**
                - Time: **{results['total_time_min']:.1f} min**
                """)

            except Exception as e:
                st.session_state.training_active = False
                st.error(f"❌ Training failed: {e}")
                import traceback
                st.code(traceback.format_exc())

    # Show training history if available
    if st.session_state.training_history:
        h = st.session_state.training_history
        st.markdown("---")
        st.subheader("📈 Training History")
        df = pd.DataFrame(h)
        if "train_acc" in df.columns:
            c1,c2 = st.columns(2)
            c1.line_chart(df[["train_acc","val_acc"]],  height=200)
            c2.line_chart(df[["train_loss","val_loss"]], height=200)

# ══════════════════════════════════════════════════════════════════════
# TAB 4 — EVALUATE
# ══════════════════════════════════════════════════════════════════════
with t4:
    st.markdown("## 📊 Model Evaluation")
    task  = st.session_state.selected_task
    tinfo = TASK_INFO[task]

    ckpt_info = get_checkpoint_info(task)
    if ckpt_info:
        st.markdown(f'<div class="g-box">✅ Found checkpoint: <strong>{ckpt_info["path"]}</strong> '
                    f'({ckpt_info["size_mb"]:.1f} MB) | '
                    f'Best Val Acc: <strong>{ckpt_info.get("best_val_acc", "N/A")}</strong></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="w-box">⚠️ No checkpoint found for task: {task}. Train a model first.</div>',
                    unsafe_allow_html=True)

    e1, e2 = st.columns(2)
    with e1:
        test_dir   = st.text_input("Test directory", value=str(DATASETS_DIR / "split" / task / "test"))
        eval_model_name = st.selectbox("Model architecture", list(MODEL_INFO.keys()), index=1, key="eval_model")
        ckpt_path  = st.text_input("Checkpoint path", value=str(MODELS_DIR / task / "checkpoint_best.pt"))
    with e2:
        use_tta    = st.checkbox("Use Test-Time Augmentation (TTA)", value=False)
        gen_plots  = st.checkbox("Generate visualizations", value=True)
        eval_out   = st.text_input("Output directory", value=str(MODELS_DIR / task / "evaluation"))

    if st.button("▶️ Run Evaluation", type="primary", use_container_width=True,
                  disabled=not Path(ckpt_path).exists()):
        with st.spinner("Evaluating..."):
            try:
                import torch
                sys.path.insert(0, "custom_model_trainer")
                from models.architectures import build_model, load_model
                from data.dataset import TASK_CONFIGS, get_val_transforms, FaceDataset
                from torch.utils.data import DataLoader
                from evaluate.evaluate import evaluate_model

                classes = tinfo["classes"]
                size    = tinfo["input"]

                model, ckpt = load_model(ckpt_path, eval_model_name, len(classes))
                tf = get_val_transforms(size)
                ds = FaceDataset(test_dir, classes, tf)
                dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)

                device = "cuda" if torch.cuda.is_available() else "cpu"
                metrics = evaluate_model(model, dl, classes, eval_out,
                                          device=device, use_tta=use_tta,
                                          generate_plots=gen_plots)

                st.session_state.eval_metrics = metrics

            except Exception as e:
                st.error(f"❌ {e}")
                import traceback
                st.code(traceback.format_exc())

    # Show results
    metrics = st.session_state.eval_metrics
    if metrics:
        st.markdown("---")
        st.subheader("📊 Results")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Overall Accuracy",  f"{metrics.get('accuracy',0):.2%}")
        c2.metric("Macro F1",          f"{metrics.get('macro_f1',0):.4f}")
        c3.metric("Weighted F1",       f"{metrics.get('weighted_f1',0):.4f}")
        aucs = metrics.get("auc_roc",{})
        avg_auc = np.mean(list(aucs.values())) if aucs else 0
        c4.metric("AUC-ROC",           f"{avg_auc:.4f}" if avg_auc else "N/A")

        # Per-class accuracy
        per_class = metrics.get("per_class_accuracy",{})
        if per_class:
            st.subheader("Per-Class Accuracy")
            pca_df = pd.DataFrame(list(per_class.items()), columns=["Class","Accuracy"])
            pca_df["Accuracy %"] = (pca_df["Accuracy"] * 100).round(1)
            st.bar_chart(pca_df.set_index("Class")["Accuracy %"], height=220)

        # Show plots if they exist
        eval_dir = Path(eval_out)
        for plot_name, title in [("confusion_matrix.png","Confusion Matrix"),
                                   ("roc_curves.png","ROC Curves"),
                                   ("training_curves.png","Training Curves")]:
            plot_path = eval_dir / plot_name
            if plot_path.exists():
                with st.expander(f"📊 {title}"):
                    st.image(str(plot_path))

# ══════════════════════════════════════════════════════════════════════
# TAB 5 — EXPORT & DEPLOY
# ══════════════════════════════════════════════════════════════════════
with t5:
    st.markdown("## 📤 Export & Deploy")
    task  = st.session_state.selected_task
    tinfo = TASK_INFO[task]

    ckpt_info = get_checkpoint_info(task)

    ex1, ex2 = st.columns(2)
    with ex1:
        export_model_name_input = st.text_input("Model name", value="my_interview_model")
        ckpt_path_export = st.text_input("Checkpoint", value=str(MODELS_DIR / task / "checkpoint_best.pt"))
        arch_export = st.selectbox("Architecture", list(MODEL_INFO.keys()), index=1, key="arch_export")
        export_out  = st.text_input("Export directory", value=str(EXPORTS_DIR / task))

    with ex2:
        st.subheader("Export Formats")
        do_ts      = st.checkbox("✅ TorchScript (.pt)",      value=True)
        do_onnx    = st.checkbox("✅ ONNX (.onnx)",           value=True)
        do_quant   = st.checkbox("🔢 INT8 Quantized (.pt)",   value=False, help="Requires calibration data")
        do_pred    = st.checkbox("✅ Predictor class (.py)",  value=True)
        do_bench   = st.checkbox("⚡ Run benchmarks",         value=True)

    if st.button("📦 Export Model", type="primary", use_container_width=True,
                  disabled=not Path(ckpt_path_export).exists()):
        with st.spinner("Exporting..."):
            try:
                import torch
                sys.path.insert(0, "custom_model_trainer")
                from models.architectures import load_model
                from data.dataset import TASK_CONFIGS
                from export.export_model import (
                    export_torchscript, export_onnx, create_predictor_class, benchmark_model
                )

                classes    = tinfo["classes"]
                input_size = tinfo["input"]
                out_dir    = Path(export_out)
                out_dir.mkdir(parents=True, exist_ok=True)

                model, _ = load_model(ckpt_path_export, arch_export, len(classes))
                model.eval(); model.cpu()

                export_results = {}

                if do_ts:
                    ts_path = str(out_dir / f"{export_model_name_input}_{task}.pt")
                    export_torchscript(model, input_size, ts_path)
                    export_results["TorchScript"] = ts_path

                if do_onnx:
                    onnx_path = str(out_dir / f"{export_model_name_input}_{task}.onnx")
                    export_onnx(model, input_size, onnx_path)
                    export_results["ONNX"] = onnx_path

                if do_pred:
                    pred_path = str(out_dir / f"{export_model_name_input}_{task}_predictor.py")
                    create_predictor_class(classes, task, input_size, pred_path, export_model_name_input)
                    export_results["Predictor"] = pred_path

                st.success("✅ Export complete!")

                if do_bench and "TorchScript" in export_results:
                    bm = benchmark_model(export_results["TorchScript"], input_size, n_runs=50)
                    st.markdown(f'<div class="g-box">⚡ Benchmark: <strong>{bm.get("mean_ms",0):.2f}ms</strong> latency | '
                                f'<strong>{bm.get("fps",0):.0f} FPS</strong></div>', unsafe_allow_html=True)

                for fmt, path in export_results.items():
                    fpath = Path(path)
                    if fpath.exists():
                        size_mb = fpath.stat().st_size / 1024 / 1024
                        with open(path, "rb") as f:
                            st.download_button(f"📥 Download {fmt} ({size_mb:.1f} MB)",
                                                data=f.read(),
                                                file_name=fpath.name,
                                                use_container_width=True)

            except Exception as e:
                st.error(f"❌ {e}")
                import traceback
                st.code(traceback.format_exc())

    st.markdown("---")
    st.subheader("🔌 Use Your Trained Model in the Interview Analyzer")
    st.markdown(f'<div class="i-box">After exporting, copy the <code>_predictor.py</code> file into your project '
                f'and use it to replace DeepFace/MediaPipe with your custom model:</div>', unsafe_allow_html=True)

    st.code(f"""
# In emotion_detector.py or eye_contact_detector.py:
from {export_model_name_input if 'export_model_name_input' in dir() else 'my_model'}_{task}_predictor import {task.title().replace('_','')}Predictor

predictor = {task.title().replace('_','')}Predictor(
    model_path="exported_models/{task}/{export_model_name_input if 'export_model_name_input' in dir() else 'my_model'}_{task}.pt"
)

# In your video processing loop:
result = predictor.predict_video_frame(frame, face_box=(x, y, w, h))
print(result["class"], result["confidence"])
    """, language="python")

    st.markdown("---")
    st.subheader("📖 Training Tips")
    st.markdown("""
    | Situation | Recommendation |
    |-----------|---------------|
    | < 500 samples/class | Use `custom_cnn` + aggressive augmentation + oversample |
    | 500–2000 samples/class | Use `mobilenet_v2` pretrained + mixup + label smoothing |
    | > 2000 samples/class | Use `resnet34` or `efficientnet_b0` pretrained |
    | Very imbalanced data | Enable class-weighted loss + balanced sampling |
    | Overfitting | Increase dropout, reduce LR, add more augmentation |
    | Underfitting | Larger model, more epochs, lower regularization |
    | Training too slow | Use GPU, increase batch size, use `mobilenet_v2` |
    | Best accuracy | Ensemble 3+ models with TTA at inference |
    """)
