"""Dataset validation + preprocessing.

    python -m src.preprocess

Raw data: data/raw/archive.zip (DairyFusion AI dataset, YOLO format).

What this does
--------------
1. Extract the zip (train_balanced / val_balanced / test).
2. Validate every image (readable by OpenCV, 3-channel, size) and every label:
   - image <-> label file pairing
   - class id in 0..11
   - coordinates inside [0, 1]
3. Convert POLYGON rows to bounding boxes. The cup, waterlayer, underfill and
   overfill classes were annotated as segmentation polygons
   ("cls x1 y1 x2 y2 ..."), the other 8 defects as boxes ("cls xc yc w h").
   Ultralytics' detector mis-parses files that mix both, so every polygon is
   converted to its enclosing box (min/max of its points, clipped to [0, 1]).
4. Drop degenerate boxes (width or height < 1 px) and exact duplicate rows.
5. Write a clean dataset to data/processed/{train,val,test}/{images,labels}
   plus a portable data.yaml (relative paths, no Windows path).

Resizing / normalisation / augmentation are applied on the fly by YOLO during
training (letterbox to 640, pixel / 255, flips, HSV, scale, translate,
rotation, mosaic) - see src/train.py.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from collections import Counter

import cv2
import numpy as np
import yaml

from src import config


def extract() -> None:
    if config.RAW_DIR.exists():
        return
    with zipfile.ZipFile(config.RAW_ZIP) as z:
        z.extractall(config.RAW_DIR)


def _split_dir(raw_split: str):
    """The zip nests each split twice: test/test/images."""
    base = config.RAW_DIR / raw_split
    nested = base / raw_split
    return nested if nested.exists() else base


def parse_label_line(parts: list[str]) -> tuple[int, np.ndarray, str]:
    """Return (class_id, [xc, yc, w, h], kind) for a box or polygon row."""
    cls = int(float(parts[0]))
    vals = np.array(parts[1:], dtype=float)
    if len(vals) == 4:
        return cls, vals, "box"
    if len(vals) >= 6 and len(vals) % 2 == 0:
        pts = np.clip(vals.reshape(-1, 2), 0, 1)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return cls, np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]), "polygon"
    raise ValueError(f"unexpected label row with {len(vals)} values")


def preprocess() -> dict:
    extract()
    if config.PROCESSED_DIR.exists():
        shutil.rmtree(config.PROCESSED_DIR)

    report: dict = {"splits": {}, "issues": Counter()}
    min_wh = 1 / config.IMG_SIZE  # one pixel

    for raw_split, split in config.SPLITS.items():
        src = _split_dir(raw_split)
        out_img = config.PROCESSED_DIR / split / "images"
        out_lbl = config.PROCESSED_DIR / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        images = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        s = {"images_in": len(images), "images_out": 0, "boxes": 0, "polygons_converted": 0,
             "class_counts": Counter(), "image_sizes": Counter()}

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None or img.ndim != 3:
                report["issues"]["unreadable_image"] += 1
                continue
            s["image_sizes"][f"{img.shape[1]}x{img.shape[0]}"] += 1

            lbl_path = src / "labels" / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                report["issues"]["missing_label_file"] += 1
                continue

            rows, seen = [], set()
            for line in lbl_path.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                try:
                    cls, box, kind = parse_label_line(parts)
                except ValueError:
                    report["issues"]["malformed_row"] += 1
                    continue
                if not 0 <= cls < len(config.CLASS_NAMES):
                    report["issues"]["invalid_class_id"] += 1
                    continue
                xc, yc, w, h = box
                if w < min_wh or h < min_wh:
                    report["issues"]["degenerate_box"] += 1
                    continue
                if not (0 <= xc <= 1 and 0 <= yc <= 1):
                    report["issues"]["out_of_bounds"] += 1
                    continue
                key = (cls, *np.round(box, 6))
                if key in seen:
                    report["issues"]["duplicate_row"] += 1
                    continue
                seen.add(key)
                if kind == "polygon":
                    s["polygons_converted"] += 1
                rows.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                s["class_counts"][config.CLASS_NAMES[cls]] += 1

            if not rows:
                report["issues"]["image_without_valid_boxes"] += 1
                continue
            shutil.copy2(img_path, out_img / img_path.name)
            (out_lbl / f"{img_path.stem}.txt").write_text("\n".join(rows) + "\n")
            s["images_out"] += 1
            s["boxes"] += len(rows)

        s["class_counts"] = {c: s["class_counts"].get(c, 0) for c in config.CLASS_NAMES}
        s["image_sizes"] = dict(s["image_sizes"])
        report["splits"][split] = s

    report["issues"] = dict(report["issues"])
    data_yaml = {
        "path": ".",  # resolved relative to this yaml by src/train.py
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(config.CLASS_NAMES),
        "names": config.CLASS_NAMES,
    }
    config.DATA_YAML.write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    config.PREPROCESS_REPORT.write_text(json.dumps(report, indent=2))
    return report


def dataset_yaml_abs() -> str:
    """Write a copy of data.yaml with an absolute path (what Ultralytics needs)."""
    d = yaml.safe_load(config.DATA_YAML.read_text())
    d["path"] = str(config.PROCESSED_DIR.resolve())
    p = config.PROCESSED_DIR / "data_abs.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return str(p)


if __name__ == "__main__":
    r = preprocess()
    for split, s in r["splits"].items():
        print(f"{split:<5} images {s['images_in']:>4} -> {s['images_out']:>4} | boxes {s['boxes']:>4} "
              f"| polygons converted {s['polygons_converted']:>4} | sizes {s['image_sizes']}")
    print("issues:", r["issues"] or "none")
    total = Counter()
    for s in r["splits"].values():
        total.update(s["class_counts"])
    print("class counts (all splits):", dict(total))
