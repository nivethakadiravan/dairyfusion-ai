"""Train YOLOv11 on the preprocessed dataset (transfer learning).

    python -m src.train                       # defaults: yolo11n, 100 epochs
    python -m src.train --model yolo11s.pt --epochs 150

Transfer learning: training starts from COCO-pretrained YOLOv11 weights,
so the backbone already knows edges, textures and shapes. Only fine-tuning
on the 393 yoghurt-cup images is needed.

Preprocessing applied by Ultralytics on the fly:
  * resize / letterbox to 640x640, pixel values normalised to 0-1
Augmentation (train only):
  * horizontal + vertical flips, rotation (+-10 deg), scaling (+-50%),
    translation (+-10%), HSV colour jitter, mosaic (off for last 10 epochs)

Device is picked automatically: CUDA GPU (Colab) > Apple MPS (Mac) > CPU.
The best checkpoint is copied to models/best.pt.
"""

from __future__ import annotations

import argparse
import shutil

from src import config
from src.preprocess import dataset_yaml_abs, preprocess


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights: yolo11n/s/m.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=30, help="early stopping patience")
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="dairyfusion")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    from ultralytics import YOLO

    if not config.DATA_YAML.exists():
        preprocess()
    data = dataset_yaml_abs()
    device = args.device or pick_device()
    print(f"Training {args.model} for up to {args.epochs} epochs on device={device}")

    model = YOLO(args.model)  # COCO-pretrained -> transfer learning
    model.train(
        data=data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=args.patience,
        project=str(config.RUNS_DIR),
        name=args.name,
        exist_ok=True,
        seed=42,
        deterministic=False,  # True forces single-threaded CPU ops
        plots=True,
        # augmentation
        fliplr=0.5,
        flipud=0.5,
        degrees=10.0,
        scale=0.5,
        translate=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        mosaic=1.0,
        close_mosaic=10,
        workers=args.workers,
    )

    best = config.RUNS_DIR / args.name / "weights" / "best.pt"
    config.MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy2(best, config.BEST_WEIGHTS)
    print(f"Best weights copied to {config.BEST_WEIGHTS}")
    print("Next: python -m src.evaluate")


if __name__ == "__main__":
    main()
