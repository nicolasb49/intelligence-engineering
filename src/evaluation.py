"""Shared KITTI metrics, CPU timing and annotated comparison images."""
import json
from collections import Counter
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou

from .kitti import CLASSES, SIZE, annotations, batches, image_path, image_tensor

COLORS = ("#3ce7ff", "#ffae32", "#ee8cff", "#aaff4e")
DISPLAY_SCORE = 0.25
REPEATS = 4


@torch.inference_mode()
def evaluate(model, scenes):
    return evaluate_predictions(model.eval(), scenes)


@torch.inference_mode()
def evaluate_predictions(predict, scenes, observe=None):
    """Score 1-based class IDs and resized KITTI boxes identically for both detectors."""
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(class_metrics=True)
    support = torch.zeros(len(CLASSES) + 1, dtype=torch.long)
    # Score all resolutions in the original experiment's 640 x 192 reference grid.
    size = getattr(scenes, "size", SIZE)
    scale = torch.tensor([SIZE[0] / size[0], SIZE[1] / size[1]] * 2)
    for batch in batches(scenes):
        images, targets = zip(*batch)
        predictions = predict(list(images))
        if size != SIZE:
            targets = [{**t, "boxes": t["boxes"] * scale} for t in targets]
            predictions = [{**p, "boxes": p["boxes"] * scale} for p in predictions]
        metric.update(predictions, list(targets))
        if observe is not None:
            observe(predictions, targets)
        for target in targets:
            labels = target["labels"][~target["iscrowd"]]
            support += labels.bincount(minlength=len(support))
    scores = metric.compute()
    if not support[1:].all():
        raise ValueError("Evaluation split has no reference box for at least one class")
    per_class = {CLASSES[i - 1]: value for i, value in
                 zip(scores["classes"].tolist(), scores["map_per_class"].tolist())}
    return {"mAP": scores["map"].item(), "AP50": scores["map_50"].item(),
            "AP75": scores["map_75"].item(), **per_class}, support[1:].tolist()


class WidthRecall:
    """One-to-one, class-correct matches at IoU 0.5 and the display threshold."""

    def __init__(self, threshold=DISPLAY_SCORE, collect_false_scores=False):
        self.threshold = threshold
        self.false_scores = [] if collect_false_scores else None
        self.reference = Counter()
        self.matched = Counter()
        self.false_positives = 0

    def update(self, predictions, targets):
        for pred, target in zip(predictions, targets):
            valid = ~target["iscrowd"]
            boxes, labels = target["boxes"][valid], target["labels"][valid]
            buckets = [(CLASSES[label - 1], "under_16" if width < 16 else "at_least_16")
                       for label, width in zip(labels.tolist(), (boxes[:, 2] - boxes[:, 0]).tolist())]
            self.reference.update(buckets)
            keep = pred["scores"] >= self.threshold
            ious = box_iou(pred["boxes"][keep], boxes)
            ious[pred["labels"][keep, None] != labels] = -1
            remaining = torch.ones(int(keep.sum()), dtype=torch.bool)
            if buckets:
                for index in pred["scores"][keep].argsort(descending=True):
                    value, match = ious[index].max(0)
                    if value >= 0.5:
                        self.matched[buckets[match.item()]] += 1
                        remaining[index] = False
                        ious[:, match] = -1

            # COCO crowd matching ignores unmatched detections sufficiently inside DontCare.
            candidates = pred["boxes"][keep][remaining]
            crowd = target["boxes"][~valid]
            corner1 = torch.maximum(candidates[:, None, :2], crowd[:, :2])
            corner2 = torch.minimum(candidates[:, None, 2:], crowd[:, 2:])
            intersection = (corner2 - corner1).clamp(min=0).prod(-1)
            area = (candidates[:, 2:] - candidates[:, :2]).prod(-1).clamp_min(1e-8)
            same_class = pred["labels"][keep][remaining, None] == target["labels"][~valid]
            ignored = ((intersection / area[:, None] >= 0.5) & same_class).any(1)
            self.false_positives += (~ignored).sum().item()
            if self.false_scores is not None:
                self.false_scores.extend(pred["scores"][keep][remaining][~ignored].tolist())

    def rows(self):
        return [{"class": c, "width_px": width, "matched": self.matched[c, width],
                 "reference": count} for (c, width), count in sorted(self.reference.items())]


def load_rgb(key):
    with Image.open(image_path(key)) as source:
        return source.convert("RGB")


@torch.inference_mode()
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


@torch.inference_mode()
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
