"""Measure both KITTI detectors on the same holdout and decoded RGB frames."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import PIL
import torch
import torchvision
import ultralytics
from PIL import Image, ImageDraw
from ultralytics import YOLO

from .kitti import CLASSES, ROOT, annotations, image_path
from .kitti_cnn import SIZE, Scenes, evaluate_predictions, image_tensor, load_detector, read_splits

MODELS = ROOT / "models"
COLORS = ("#3ce7ff", "#ffae32", "#ee8cff", "#aaff4e")
AP_SCORE = 0.001
DISPLAY_SCORE = 0.25
TIMED_IMAGES = 64
REPEATS = 4


def predictors(checkpoints, score):
    ssd = load_detector(checkpoints["SSD"])
    ssd.score_thresh = ssd.display_threshold if score is None else score
    yolo_threshold = DISPLAY_SCORE if score is None else score
    yolo = YOLO(checkpoints["YOLOv8n"])
    if tuple(yolo.names[i] for i in range(len(yolo.names))) != CLASSES:
        raise ValueError("YOLO checkpoint uses different KITTI classes")
    params = {name: sum(p.numel() for p in model.parameters())
              for name, model in (("SSD", ssd), ("YOLOv8n", yolo.model))}

    def predict_yolo(images):
        results = yolo.predict(torch.stack(images), imgsz=SIZE[::-1], device="cpu", quantize=None,
                               conf=yolo_threshold, iou=ssd.nms_thresh, max_det=ssd.detections_per_img,
                               verbose=False)
        return [{"boxes": r.boxes.xyxy, "scores": r.boxes.conf, "labels": r.boxes.cls.long() + 1}
                for r in results]

    # Ultralytics changes the process-wide thread count on first use.
    threads = torch.get_num_threads()
    predict_yolo([torch.zeros(3, SIZE[1], SIZE[0])])
    torch.set_num_threads(threads)
    return {"SSD": ssd, "YOLOv8n": predict_yolo}, params


def load_rgb(key):
    with Image.open(image_path(key)) as source:
        return source.convert("RGB")


def benchmark(predict, ids, input_sizes=None):
    if input_sizes is None:
        input_sizes = dict.fromkeys(predict, SIZE)
    frames = [load_rgb(key) for key in ids]
    runs = []
    order = [(name, size) for name in predict for size in (1, 8)]
    for name, size in order:
        for _ in range(3):
            predict[name]([image_tensor(im, input_sizes[name]) for im in frames[:size]])
    for repeat in range(REPEATS):
        for name, size in order[repeat:] + order[:repeat]:
            for start in range(0, len(frames), size):
                batch = frames[start:start + size]
                begin = perf_counter_ns()
                predict[name]([image_tensor(im, input_sizes[name]) for im in batch])
                ms = (perf_counter_ns() - begin) / 1e6
                runs.append((name, size, repeat, start, ms))
    return pd.DataFrame(runs, columns=["model", "batch", "repeat", "frame_offset", "ms"])


def examples(predict, ids, output, input_sizes=None):
    if input_sizes is None:
        input_sizes = dict.fromkeys(predict, SIZE)
    # Choose the first holdout scene containing each class before inspecting predictions.
    selected = {}
    for key in ids:
        photo = load_rgb(key)
        for label, _ in annotations(key, *photo.size):
            selected.setdefault(label, key)
        if len(selected) == len(CLASSES):
            break
    rows = list(dict.fromkeys(selected[c] for c in CLASSES))
    width, height = SIZE
    strip = 24
    canvas = Image.new("RGB", (3 * width, len(rows) * (height + strip)), "#20252a")
    draw = ImageDraw.Draw(canvas)
    records = {}
    for row, key in enumerate(rows):
        frame = load_rgb(key)
        scale = np.array([width / frame.width, height / frame.height] * 2)
        ground = [{"class": label, "box": (scale * box).tolist()}
                  for label, box in annotations(key, *frame.size)]
        records[key] = {"KITTI": ground}
        for name, detect in predict.items():
            size = input_sizes[name]
            result = detect([image_tensor(frame, size)])[0]
            box_scale = torch.tensor([width / size[0], height / size[1]] * 2)
            boxes = result["boxes"] * box_scale
            records[key][name] = [{"class": CLASSES[c - 1], "box": b, "score": s}
                                  for c, b, s in zip(result["labels"].tolist(), boxes.tolist(),
                                                     result["scores"].tolist())]
        for col, (name, boxes) in enumerate(records[key].items()):
            x, y = col * width, row * (height + strip)
            draw.text((x + 5, y + 4), f"{key}  |  {name}  |  {len(boxes)} boxes", fill="white")
            tile = frame.resize(SIZE, Image.Resampling.BILINEAR)
            pen = ImageDraw.Draw(tile)
            for box in boxes:
                color = COLORS[CLASSES.index(box["class"])]
                pen.rectangle(box["box"], outline=color, width=2)
            canvas.paste(tile, (x, y + strip))
    canvas.save(output / "examples.jpg", quality=90)
    (output / "examples.json").write_text(json.dumps(records, indent=2) + "\n")


@torch.inference_mode()
def compare(output, checkpoints):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(5)
    base, extra = read_splits()
    ids = base["holdout"] + extra["holdout"]
    predict, params = predictors(checkpoints, AP_SCORE)
    input_sizes = {"SSD": predict["SSD"].transform.fixed_size, "YOLOv8n": SIZE}
    report = {"holdout_images": len(ids), "holdout_ids_sha256": hashlib.sha256(
        "\n".join(ids).encode()).hexdigest(), "input_wh_by_model": input_sizes, "timed_images": TIMED_IMAGES,
        "timed_repeats": REPEATS, "display_scores": {"SSD": predict["SSD"].display_threshold, "YOLOv8n": DISPLAY_SCORE}, "ap_score_floor": AP_SCORE,
        "nms_iou": predict["SSD"].nms_thresh, "max_detections": predict["SSD"].detections_per_img, "device": "cpu", "threads": torch.get_num_threads(),
        "platform": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
        "pillow": PIL.__version__, "models": {}}
    if all(size == SIZE for size in input_sizes.values()):
        report["input_wh"] = SIZE
    if predict["SSD"].display_threshold == DISPLAY_SCORE:
        report["display_score"] = DISPLAY_SCORE
    for name, detect in predict.items():
        scores, support = evaluate_predictions(detect, Scenes(ids, size=input_sizes[name]))
        checkpoint = checkpoints[name]
        report["models"][name] = {"scores": scores, "parameters": params[name],
                                  "checkpoint_bytes": checkpoint.stat().st_size,
                                  "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        report["reference_boxes"] = dict(zip(CLASSES, support))
        print(f"{name} holdout mAP: {scores['mAP']:.4f}", flush=True)
    del predict
    predict, _ = predictors(checkpoints, None)
    times = benchmark(predict, ids[:TIMED_IMAGES], input_sizes)
    times.to_csv(output / "timings.csv", index=False)
    for (name, size), rows in times.groupby(["model", "batch"]):
        report["models"][name].setdefault("timing", {})[str(size)] = {
            "p50_ms": rows.ms.median(), "p95_ms": rows.ms.quantile(0.95),
            "images_per_second": 1000 * size * len(rows) / rows.ms.sum()}
    examples(predict, ids, output, input_sizes)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/kitti/final-comparison")
    parser.add_argument("--ssd", type=Path, default=MODELS / "kitti-ssd-resolution.pt")
    parser.add_argument("--yolo", type=Path, default=MODELS / "kitti-yolov8n-full.pt")
    args = parser.parse_args()
    compare(args.output, {"SSD": args.ssd, "YOLOv8n": args.yolo})
