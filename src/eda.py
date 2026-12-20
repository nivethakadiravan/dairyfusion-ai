"""Exploratory data analysis of the preprocessed dataset.

    python -m src.eda          # writes charts to reports/figures + eda_summary.json

Every function returns a matplotlib Figure so the notebook can display it too.
"""

from __future__ import annotations

import json
import random
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

sns.set_theme(style="whitegrid")
PALETTE = dict(zip(config.CLASS_NAMES, sns.color_palette("tab20", len(config.CLASS_NAMES))))
CATEGORY = {
    "cup": "Object", "overfill": "Fill level", "underfill": "Fill level",
    "dustparticle": "Physical contaminant", "eyelash": "Physical contaminant", "hair": "Physical contaminant",
    "insect": "Physical contaminant", "plasticparticle": "Physical contaminant",
    "foam": "Liquid condition", "residue": "Liquid condition", "waterbubble": "Liquid condition",
    "waterlayer": "Liquid condition",
}


def load_boxes() -> pd.DataFrame:
    """One row per bounding box across all splits (normalised + pixel units)."""
    rows = []
    for split in ("train", "val", "test"):
        for lbl in sorted((config.PROCESSED_DIR / split / "labels").glob("*.txt")):
            lines = lbl.read_text().split("\n")
            n = sum(1 for ln in lines if ln.strip())
            for ln in lines:
                if not ln.strip():
                    continue
                c, xc, yc, w, h = ln.split()
                rows.append({"split": split, "image": lbl.stem, "class_id": int(c),
                             "class": config.CLASS_NAMES[int(c)], "xc": float(xc), "yc": float(yc),
                             "w": float(w), "h": float(h), "boxes_in_image": n})
    df = pd.DataFrame(rows)
    df["category"] = df["class"].map(CATEGORY)
    df["w_px"] = df.w * config.IMG_SIZE
    df["h_px"] = df.h * config.IMG_SIZE
    df["area_pct"] = df.w * df.h * 100
    df["aspect"] = df.w_px / df.h_px
    return df


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    return fig


def fig_class_distribution(df):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
    order = df["class"].value_counts().index
    piv = df.pivot_table(index="class", columns="split", values="xc", aggfunc="count").reindex(order).fillna(0)
    piv[["train", "val", "test"]].plot.bar(stacked=True, ax=ax[0], color=["#264653", "#2a9d8f", "#e9c46a"])
    ax[0].set_title("Instances per class (stacked by split)", fontweight="bold")
    ax[0].set_xlabel(""); ax[0].tick_params(axis="x", rotation=40)
    cat = df[df["class"] != "cup"]["category"].value_counts()
    ax[1].pie(cat, labels=cat.index, autopct="%1.0f%%", colors=["#e76f51", "#2a9d8f", "#e9c46a"],
              wedgeprops={"width": .5}, startangle=90)
    ax[1].set_title("Defect instances by category", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "01_class_distribution")


def fig_images_per_class(df):
    img = df.groupby("class")["image"].nunique().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(img.index, img.values, color=[PALETTE[c] for c in img.index])
    for i, v in enumerate(img.values):
        ax.text(v + 3, i, str(v), va="center", fontsize=9)
    ax.set_title("Number of images containing each class", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "02_images_per_class")


def fig_boxes_per_image(df):
    per = df.drop_duplicates(["split", "image"])["boxes_in_image"]
    defects = df[df["class"] != "cup"].groupby(["split", "image"]).size()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    per.value_counts().sort_index().plot.bar(ax=ax[0], color="#264653")
    ax[0].set_title("Boxes per image (incl. cup)", fontweight="bold"); ax[0].tick_params(axis="x", rotation=0)
    defects.value_counts().sort_index().plot.bar(ax=ax[1], color="#e76f51")
    ax[1].set_title("Defects per image", fontweight="bold"); ax[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    return _save(fig, "03_boxes_per_image")


def fig_box_sizes(df):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    order = df.groupby("class")["area_pct"].median().sort_values().index
    sns.boxplot(data=df, y="class", x="area_pct", order=order, ax=ax[0], hue="class",
                palette=PALETTE, legend=False, log_scale=True)
    ax[0].set_title("Box area as % of the image (log scale)", fontweight="bold"); ax[0].set_ylabel("")
    d = df[df["class"] != "cup"]
    sns.scatterplot(data=d, x="w_px", y="h_px", hue="class", palette=PALETTE, s=22, ax=ax[1], alpha=.75)
    ax[1].set_title("Defect box width vs height (pixels)", fontweight="bold")
    ax[1].legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    return _save(fig, "04_box_sizes")


def fig_locations(df):
    d = df[df["class"] != "cup"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    h = ax[0].hist2d(d.xc, d.yc, bins=20, range=[[0, 1], [0, 1]], cmap="magma")
    ax[0].invert_yaxis(); ax[0].set_aspect("equal")
    ax[0].set_title("Where defects appear (box centres)", fontweight="bold")
    fig.colorbar(h[3], ax=ax[0], shrink=.8)
    cup = df[df["class"] == "cup"]
    ax[1].scatter(cup.xc, cup.yc, s=cup.w * cup.h * 300, alpha=.25, color="#2a9d8f")
    ax[1].set_xlim(0, 1); ax[1].set_ylim(1, 0); ax[1].set_aspect("equal")
    ax[1].set_title("Cup centres (marker size = box area)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "05_defect_locations")


def draw_boxes(img, labels, names=config.CLASS_NAMES, thickness=2):
    """Draw YOLO-format ground-truth boxes on a BGR image."""
    h, w = img.shape[:2]
    for c, xc, yc, bw, bh in labels:
        x0, y0 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x1, y1 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        col = tuple(int(v * 255) for v in PALETTE[names[int(c)]][::-1])
        cv2.rectangle(img, (x0, y0), (x1, y1), col, thickness)
        cv2.putText(img, names[int(c)], (x0 + 2, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 2)
    return img


def fig_samples(df, n=12, seed=7):
    """One example image per class with its ground-truth boxes."""
    random.seed(seed)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12.5))
    for ax, cls in zip(axes.flat, config.CLASS_NAMES[:n]):
        cand = df[(df["class"] == cls) & (df.split == "train")].image.unique().tolist()
        stem = random.choice(cand)
        img = cv2.imread(str(config.PROCESSED_DIR / "train" / "images" / f"{stem}.jpg"))
        labels = [list(map(float, ln.split())) for ln in
                  (config.PROCESSED_DIR / "train" / "labels" / f"{stem}.txt").read_text().split("\n") if ln.strip()]
        ax.imshow(cv2.cvtColor(draw_boxes(img, labels), cv2.COLOR_BGR2RGB))
        ax.set_title(cls, fontweight="bold"); ax.axis("off")
    fig.suptitle("Sample training images with annotations (one per class)", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "06_sample_annotations")


def fig_image_stats():
    """Brightness / contrast of the training images."""
    stats = []
    for p in sorted((config.PROCESSED_DIR / "train" / "images").glob("*.jpg")):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        stats.append((g.mean(), g.std()))
    s = np.array(stats)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(s[:, 0], bins=30, color="#264653"); ax[0].set_title("Mean brightness per image", fontweight="bold")
    ax[1].hist(s[:, 1], bins=30, color="#2a9d8f"); ax[1].set_title("Contrast (std of pixels)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "07_image_brightness")
    return fig, s


def summary(df) -> dict:
    counts = df["class"].value_counts()
    defects = counts.drop("cup")
    per_img = df.drop_duplicates(["split", "image"])
    return {
        "images": {s: int(per_img[per_img.split == s].shape[0]) for s in ("train", "val", "test")},
        "boxes": int(len(df)),
        "class_counts": counts.to_dict(),
        "most_common_defect": defects.idxmax(),
        "least_common_defect": defects.idxmin(),
        "imbalance_ratio_defects": round(defects.max() / defects.min(), 2),
        "category_counts": df[df["class"] != "cup"]["category"].value_counts().to_dict(),
        "median_area_pct": df.groupby("class")["area_pct"].median().round(3).to_dict(),
        "median_defect_size_px": {c: [round(v.w_px.median(), 1), round(v.h_px.median(), 1)]
                                  for c, v in df[df["class"] != "cup"].groupby("class")},
        "images_with_multiple_defects": int((df[df["class"] != "cup"].groupby(["split", "image"]).size() > 1).sum()),
        "val_instances": df[df.split == "val"]["class"].value_counts().to_dict(),
    }


def main():
    df = load_boxes()
    for f in (fig_class_distribution, fig_images_per_class, fig_boxes_per_image,
              fig_box_sizes, fig_locations, fig_samples):
        plt.close(f(df))
    fig, _ = fig_image_stats(); plt.close(fig)
    s = summary(df)
    (config.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
