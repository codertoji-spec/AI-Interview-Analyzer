"""
quick_train.py
──────────────
One-command training script — no UI needed.
Trains any model on any task from the command line.

Usage examples:

  # Train emotion model with MobileNetV2 (recommended)
  python quick_train.py --task emotion --model mobilenet_v2 --epochs 50

  # Train eye contact detector from scratch
  python quick_train.py --task eye_contact --model eye_contact_net --epochs 30

  # Train with custom dataset paths
  python quick_train.py --task emotion --model resnet34 --train-dir /data/train --val-dir /data/val

  # Full options
  python quick_train.py \\
    --task emotion \\
    --model efficientnet_b0 \\
    --epochs 80 \\
    --batch-size 32 \\
    --lr 1e-3 \\
    --optimizer adamw \\
    --scheduler onecycle \\
    --loss label_smoothing \\
    --mixup 0.2 \\
    --dropout 0.4 \\
    --patience 15 \\
    --train-dir datasets/split/emotion/train \\
    --val-dir datasets/split/emotion/val \\
    --output-dir saved_models/emotion \\
    --export
"""

import os
import sys
import argparse
from pathlib import Path

# Add trainer to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        description="Train custom facial analysis model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Task
    parser.add_argument("--task", default="emotion",
                        choices=["emotion","eye_contact","blink","gaze"],
                        help="What to train the model to detect")

    # Model
    parser.add_argument("--model", default="mobilenet_v2",
                        choices=["custom_cnn","mobilenet_v2","resnet18","resnet34",
                                 "resnet50","efficientnet_b0","efficientnet_b2","eye_contact_net"],
                        help="Model architecture")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Train from scratch (no ImageNet weights)")
    parser.add_argument("--dropout", type=float, default=0.4)

    # Training
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch-size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--optimizer",  default="adamw",
                        choices=["adamw","adam","sgd","rmsprop"])
    parser.add_argument("--scheduler",  default="onecycle",
                        choices=["onecycle","cosine","warmup_cosine","step","plateau"])
    parser.add_argument("--loss",       default="label_smoothing",
                        choices=["cross_entropy","label_smoothing","focal"])
    parser.add_argument("--mixup",      type=float, default=0.2,
                        help="Mixup alpha (0=disabled)")
    parser.add_argument("--patience",   type=int,   default=12,
                        help="Early stopping patience (epochs)")
    parser.add_argument("--grad-clip",  type=float, default=1.0)
    parser.add_argument("--workers",    type=int,   default=4)

    # Data
    parser.add_argument("--train-dir",  default=None)
    parser.add_argument("--val-dir",    default=None)
    parser.add_argument("--aggressive-aug", action="store_true",
                        help="Use heavier augmentation (good for small datasets)")
    parser.add_argument("--no-balance", action="store_true",
                        help="Disable balanced batch sampling")

    # Output
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--export",     action="store_true",
                        help="Export model after training (TorchScript + ONNX)")

    args = parser.parse_args()

    # ── Default paths ──────────────────────────────────────────────────────
    task = args.task
    base = Path(__file__).parent

    train_dir = args.train_dir or str(base / "datasets" / "split" / task / "train")
    val_dir   = args.val_dir   or str(base / "datasets" / "split" / task / "val")
    output_dir= args.output_dir or str(base / "saved_models" / task)

    # ── Task config ────────────────────────────────────────────────────────
    from data.dataset import TASK_CONFIGS
    cfg = TASK_CONFIGS[task]
    classes    = cfg["classes"]
    input_size = cfg["input_size"]

    print(f"""
╔══════════════════════════════════════════════════╗
║   AI Interview Analyzer — Custom Model Trainer   ║
╚══════════════════════════════════════════════════╝

Task       : {task}  ({len(classes)} classes: {classes})
Model      : {args.model}
Pretrained : {not args.no_pretrained}
Epochs     : {args.epochs}
Batch size : {args.batch_size}
LR         : {args.lr}
Optimizer  : {args.optimizer}
Scheduler  : {args.scheduler}
Loss       : {args.loss}
Mixup α    : {args.mixup}
Early stop : patience={args.patience}
Train dir  : {train_dir}
Val dir    : {val_dir}
Output     : {output_dir}
""")

    # ── Validate directories ───────────────────────────────────────────────
    if not Path(train_dir).exists():
        print(f"❌ Train directory not found: {train_dir}")
        print("   Run data collection first:")
        print(f"   python data/collect_data.py --task {task} --mode webcam")
        print(f"   python data/dataset.py split --source datasets/raw/{task} --output datasets/split/{task}")
        sys.exit(1)
    if not Path(val_dir).exists():
        print(f"❌ Val directory not found: {val_dir}")
        sys.exit(1)

    # ── Build components ───────────────────────────────────────────────────
    from data.dataset import create_dataloaders
    from models.architectures import build_model
    from train.trainer import Trainer

    train_loader, val_loader, classes = create_dataloaders(
        train_dir, val_dir, task=task,
        batch_size=args.batch_size,
        num_workers=args.workers,
        balanced_sampling=not args.no_balance,
        aggressive_aug=args.aggressive_aug,
    )

    model = build_model(
        args.model, len(classes),
        pretrained=not args.no_pretrained,
        dropout=args.dropout
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        classes=classes,
        output_dir=output_dir,
        optimizer_name=args.optimizer,
        lr=args.lr,
        scheduler_name=args.scheduler,
        loss_type=args.loss,
        label_smoothing=0.1 if args.loss == "label_smoothing" else 0.0,
        mixup_alpha=args.mixup,
        num_epochs=args.epochs,
        early_stopping_patience=args.patience,
        gradient_clip=args.grad_clip,
    )

    results = trainer.train()
    trainer.save_model_config(args.model, task, {"input_size": input_size})

    print(f"\n🏆 Best validation accuracy: {results['best_val_acc']:.2%} at epoch {results['best_epoch']}")

    # ── Export ─────────────────────────────────────────────────────────────
    if args.export:
        print("\n📦 Exporting model...")
        from export.export_model import export_all
        import torch
        ckpt = torch.load(Path(output_dir) / "checkpoint_best.pt", map_location="cpu")
        best_model = build_model(args.model, len(classes), pretrained=False, dropout=args.dropout)
        best_model.load_state_dict(ckpt["model_state_dict"])

        export_dir = str(Path(__file__).parent / "exported_models" / task)
        export_all(best_model, classes, task, input_size, export_dir,
                   model_name=args.model, benchmark=True)

    print("\n✅ Done! Results saved to:", output_dir)


if __name__ == "__main__":
    main()
