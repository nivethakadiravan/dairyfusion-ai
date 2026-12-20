"""YOLOv11 inference: detections, defect locations, annotated image, verdict.

    python -m src.detect path/to/image.jpg      # prints detections, saves annotated image
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.rag import kb_by_class

SEVERITY_RANK = {"critical": 3, "major": 2, "minor": 1, "none": 0}
SEVERITY_COLOR = {"critical": (40, 40, 220), "major": (0, 140, 255), "minor": (0, 200, 230), "none": (160, 160, 160)}


@lru_cache(maxsize=2)
def load_model(weights: str | None = None):
    from ultralytics import YOLO

    path = Path(weights) if weights else config.BEST_WEIGHTS
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found at {path}. Train with `python -m src.train` "
                                "or copy best.pt from Colab into models/.")
    return YOLO(str(path))


def _location(box, cup) -> str:
    """Describe where a defect sits relative to the detected cup."""
    if cup is None:
        return "position unknown (no cup detected)"
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ux, uy = (cup[0] + cup[2]) / 2, (cup[1] + cup[3]) / 2
    rx, ry = (cup[2] - cup[0]) / 2, (cup[3] - cup[1]) / 2
    r = np.hypot((cx - ux) / max(rx, 1), (cy - uy) / max(ry, 1))  # 0 = centre, 1 = cup edge
    if r > 1.0:
        return "outside the cup"
    if r > 0.75:
        zone = "near the rim"
    elif r > 0.35:
        zone = "mid-surface"
    else:
        return "centre of the cup"
    ang = np.degrees(np.arctan2(-(cy - uy), cx - ux)) % 360
    side = ["right", "upper-right", "top", "upper-left", "left", "lower-left", "bottom", "lower-right"][int(((ang + 22.5) % 360) // 45)]
    return f"{zone}, {side}"


def detect(image_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.5, weights: str | None = None) -> list[dict]:
    """Run YOLO and return a list of detection dicts sorted by severity, then confidence."""
    model = load_model(weights)
    res = model.predict(image_bgr, conf=conf, iou=iou, imgsz=config.IMG_SIZE, verbose=False)[0]
    h, w = image_bgr.shape[:2]
    kb = kb_by_class()
    raw = []
    for b in res.boxes:
        cls = model.names[int(b.cls)]
        x0, y0, x1, y1 = [float(v) for v in b.xyxy[0]]
        raw.append({"class": cls, "confidence": round(float(b.conf), 3),
                    "box": [round(x0), round(y0), round(x1), round(y1)],
                    "area_pct": round((x1 - x0) * (y1 - y0) / (w * h) * 100, 2)})
    cups = [d for d in raw if d["class"] == "cup"]
    cup_box = max(cups, key=lambda d: d["confidence"])["box"] if cups else None
    for d in raw:
        k = kb.get(d["class"], {})
        d["display_name"] = k.get("display_name", d["class"])
        d["category"] = k.get("category", "Unknown")
        d["severity"] = k.get("severity", "minor")
        d["location"] = "whole image" if d["class"] == "cup" else _location(d["box"], cup_box)
    raw.sort(key=lambda d: (-SEVERITY_RANK[d["severity"]], -d["confidence"]))
    return raw


def verdict(detections: list[dict]) -> dict:
    """Rule-based inspection decision (deterministic, so the LLM can't change it)."""
    defects = [d for d in detections if d["class"] != "cup"]
    cup_found = any(d["class"] == "cup" for d in detections)
    if not defects:
        status = "PASS" if cup_found else "CHECK"
        reason = ("No defects detected." if cup_found
                  else "No cup detected - check image/camera alignment before trusting the result.")
        return {"status": status, "worst_severity": "none", "reason": reason}
    worst = max(defects, key=lambda d: SEVERITY_RANK[d["severity"]])["severity"]
    if worst == "critical":
        return {"status": "REJECT", "worst_severity": worst,
                "reason": "Critical foreign body detected - reject, quarantine batch segment, escalate to QA."}
    if worst == "major":
        return {"status": "REJECT", "worst_severity": worst,
                "reason": "Major defect detected - reject cup and correct the process."}
    return {"status": "REVIEW", "worst_severity": worst,
            "reason": "Only minor (appearance) defects - send for operator review."}


def annotate(image_bgr: np.ndarray, detections: list[dict], show_cup: bool = True) -> np.ndarray:
    """Draw boxes coloured by severity, with class name + confidence."""
    img = image_bgr.copy()
    scale = max(img.shape[:2]) / 640
    th = max(2, int(2 * scale))
    for d in sorted(detections, key=lambda d: d["class"] != "cup"):  # cup first, defects on top
        if d["class"] == "cup" and not show_cup:
            continue
        x0, y0, x1, y1 = d["box"]
        col = SEVERITY_COLOR[d["severity"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, th, cv2.LINE_AA)
        label = f"{d['class']} {d['confidence']:.2f}"
        fs = 0.5 * scale
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        ty = y0 - 4 if y0 - tht - 8 > 0 else y0 + tht + 6
        cv2.rectangle(img, (x0, ty - tht - 4), (x0 + tw + 6, ty + 4), col, -1)
        cv2.putText(img, label, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, th // 2), cv2.LINE_AA)
    return img


if __name__ == "__main__":
    p = sys.argv[1]
    img = cv2.imread(p)
    dets = detect(img)
    for d in dets:
        print(f"{d['class']:<16} {d['confidence']:.2f}  {d['severity']:<8} {d['location']}")
    print(verdict(dets))
    out = Path(p).with_name(Path(p).stem + "_pred.jpg")
    cv2.imwrite(str(out), annotate(img, dets))
    print("saved", out)
