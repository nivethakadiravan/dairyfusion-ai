"""Evaluate the trained model: Precision, Recall, F1, mAP + accuracy views.

    python -m src.evaluate

Outputs
-------
reports/metrics.json                       all numbers below
reports/figures/confusion_matrix*.png      from Ultralytics validation
reports/figures/training_curves.png        loss / mAP per epoch
reports/figures/pred_vs_gt_test.png        predictions next to ground truth
reports/figures/per_class_metrics.png

Accuracy definitions (the brief asks for >= 75% "accuracy")
-----------------------------------------------------------
* mAP@0.5            standard object-detection accuracy (primary metric)
* detection accuracy matched ground-truth boxes (same class, IoU >= 0.5) /
                     all ground-truth boxes, at conf 0.25
* image accuracy     images whose set of predicted defect classes exactly
                     equals the ground-truth set
"""

from __future__ import annotations

import json
import shutil

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.detect import annotate, detect, load_model
from src.eda import draw_boxes
from src.preprocess import dataset_yaml_abs


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def gt_boxes(split: str, stem: str, w: int, h: int) -> list[tuple[str, list[float]]]:
    out = []
    for ln in (config.PROCESSED_DIR / split / "labels" / f"{stem}.txt").read_text().split("\n"):
        if ln.strip():
            c, xc, yc, bw, bh = map(float, ln.split())
            out.append((config.CLASS_NAMES[int(c)],
                        [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
    return out


def ultralytics_metrics(split: str) -> dict:
    model = load_model()
    m = model.val(data=dataset_yaml_abs(), split=split, imgsz=config.IMG_SIZE, conf=0.001, iou=0.6,
                  plots=True, project=str(config.RUNS_DIR), name=f"eval_{split}", exist_ok=True, verbose=False)
    p, r = float(m.box.mp), float(m.box.mr)
    per = []
    for i, c in enumerate(m.box.ap_class_index):
        pc, rc = float(m.box.p[i]), float(m.box.r[i])
        per.append({"class": model.names[int(c)], "precision": round(pc, 3), "recall": round(rc, 3),
                    "f1": round(2 * pc * rc / (pc + rc + 1e-9), 3),
                    "mAP50": round(float(m.box.ap50[i]), 3), "mAP50_95": round(float(m.box.ap[i]), 3)})
    fig_confusion(m.confusion_matrix.matrix, split)
    run = config.RUNS_DIR / f"eval_{split}"
    for stem in ("BoxPR_curve", "BoxF1_curve"):
        if (run / f"{stem}.png").exists():
            shutil.copy2(run / f"{stem}.png", config.FIGURES_DIR / f"{split}_{stem}.png")
        elif (run / f"{stem}.svg").exists():  # newer Ultralytics saves SVG
            try:
                import cairosvg

                cairosvg.svg2png(url=str(run / f"{stem}.svg"), write_to=str(config.FIGURES_DIR / f"{split}_{stem}.png"),
                                 output_width=1400)
            except Exception:
                shutil.copy2(run / f"{stem}.svg", config.FIGURES_DIR / f"{split}_{stem}.svg")
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r + 1e-9), 3),
            "mAP50": round(float(m.box.map50), 3), "mAP50_95": round(float(m.box.map), 3), "per_class": per}


def fig_confusion(matrix, split: str):
    """Row = predicted, column = true (Ultralytics layout); normalise per true class."""
    import seaborn as sns

    names = config.CLASS_NAMES + ["background"]
    cm = np.asarray(matrix, dtype=float)
    norm = cm / np.clip(cm.sum(axis=0, keepdims=True), 1e-9, None)
    fig, ax = plt.subplots(figsize=(11, 9))
    labels = np.where(norm > 0.005, np.char.mod("%.2f", norm), "")
    sns.heatmap(norm, annot=labels, fmt="", cmap="Blues",
                xticklabels=names, yticklabels=names, vmin=0, vmax=1, ax=ax, cbar_kws={"shrink": .7},
                annot_kws={"size": 8})
    ax.set_xlabel("True class"); ax.set_ylabel("Predicted class")
    ax.set_title(f"Confusion matrix, normalised per true class ({split})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{split}_confusion_matrix_normalized.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def accuracy_views(split: str, conf: float = 0.25) -> dict:
    imgs = sorted((config.PROCESSED_DIR / split / "images").glob("*.jpg"))
    matched = total = img_ok = 0
    per_cls = {}
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gts = gt_boxes(split, p.stem, w, h)
        preds = detect(im, conf=conf)
        used = set()
        for cls, g in gts:
            best, bj = 0, None
            for j, d in enumerate(preds):
                if j in used or d["class"] != cls:
                    continue
                v = iou(g, d["box"])
                if v > best:
                    best, bj = v, j
            hit = best >= 0.5
            if hit:
                used.add(bj)
            matched += hit
            total += 1
            per_cls.setdefault(cls, [0, 0])
            per_cls[cls][0] += hit
            per_cls[cls][1] += 1
        gset = {c for c, _ in gts if c != "cup"}
        pset = {d["class"] for d in preds if d["class"] != "cup"}
        img_ok += gset == pset
    return {"conf_threshold": conf, "detection_accuracy": round(matched / total, 3),
            "image_accuracy": round(img_ok / len(imgs), 3), "images": len(imgs), "gt_boxes": total,
            "per_class_detection_accuracy": {c: round(a / b, 3) for c, (a, b) in sorted(per_cls.items())}}


def fig_training_curves():
    csv = config.RUNS_DIR / "dairyfusion" / "results.csv"
    if not csv.exists():
        return
    r = pd.read_csv(csv)
    r.columns = [c.strip() for c in r.columns]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for col, lab in (("train/box_loss", "train box"), ("val/box_loss", "val box"),
                     ("train/cls_loss", "train cls"), ("val/cls_loss", "val cls")):
        ax[0].plot(r.epoch, r[col], label=lab)
    ax[0].set_title("Loss", fontweight="bold"); ax[0].legend()
    ax[1].plot(r.epoch, r["metrics/precision(B)"], label="precision")
    ax[1].plot(r.epoch, r["metrics/recall(B)"], label="recall")
    ax[1].set_title("Precision / recall (val)", fontweight="bold"); ax[1].legend()
    ax[2].plot(r.epoch, r["metrics/mAP50(B)"], label="mAP@0.5")
    ax[2].plot(r.epoch, r["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    ax[2].axhline(0.75, ls="--", c="grey", lw=1, label="75% target")
    ax[2].set_title("mAP (val)", fontweight="bold"); ax[2].legend()
    for a in ax:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "training_curves.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_per_class(metrics: dict, split: str):
    df = pd.DataFrame(metrics["per_class"]).set_index("class")[["precision", "recall", "f1", "mAP50"]]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    df.plot.bar(ax=ax, width=.8, color=["#264653", "#2a9d8f", "#e9c46a", "#e76f51"])
    ax.axhline(0.75, ls="--", c="grey", lw=1)
    ax.set_ylim(0, 1.05); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=35)
    ax.set_title(f"Per-class metrics ({split} set)", fontweight="bold"); ax.legend(ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"per_class_metrics_{split}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_pred_vs_gt(split: str = "test", n: int = 6):
    imgs = sorted((config.PROCESSED_DIR / split / "images").glob("*.jpg"))
    step = max(1, len(imgs) // n)
    picks = imgs[::step][:n]
    fig, axes = plt.subplots(n, 2, figsize=(10, 4.6 * n))
    for row, p in zip(axes, picks):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        labels = [list(map(float, ln.split())) for ln in
                  (config.PROCESSED_DIR / split / "labels" / f"{p.stem}.txt").read_text().split("\n") if ln.strip()]
        row[0].imshow(cv2.cvtColor(draw_boxes(im.copy(), labels), cv2.COLOR_BGR2RGB))
        row[0].set_title("Ground truth: " + ", ".join(sorted({config.CLASS_NAMES[int(l[0])] for l in labels} - {"cup"})), fontsize=10)
        dets = detect(im)
        row[1].imshow(cv2.cvtColor(annotate(im, dets), cv2.COLOR_BGR2RGB))
        row[1].set_title("Predicted: " + (", ".join(f"{d['class']} {d['confidence']:.2f}" for d in dets if d["class"] != "cup") or "no defects"), fontsize=10)
        for a in row:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"pred_vs_gt_{split}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in ("val", "test"):
        print(f"Evaluating on {split} ...")
        out[split] = ultralytics_metrics(split)
        out[split]["accuracy"] = accuracy_views(split)
        fig_per_class(out[split], split)
    fig_training_curves()
    fig_pred_vs_gt("test")
    config.METRICS_JSON.write_text(json.dumps(out, indent=2))
    for split in ("val", "test"):
        m = out[split]
        print(f"{split:<4} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"mAP50={m['mAP50']:.3f} mAP50-95={m['mAP50_95']:.3f} | "
              f"detection acc={m['accuracy']['detection_accuracy']:.3f} image acc={m['accuracy']['image_accuracy']:.3f}")
    print(pd.DataFrame(out["test"]["per_class"]).to_string(index=False))


if __name__ == "__main__":
    main()
