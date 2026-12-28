"""Score a checkpoint on the val or test split of a config's dataset.

All models are scored by the same code: predictions down to score 0.001 for AP, class-aware
matching as in Ultralytics, and precision/recall at the application's confidence threshold.
Intervals come from resampling whole image groups of the split file, because neighbouring frames
are not independent observations.

    python -m src.detector.evaluate --run runs/detector/<name>          # its config and best.pt
    python -m src.detector.evaluate --config configs/detector/<name>.yaml --weights other.pt

The test split is for the finally selected model only. It needs --final. A run that was trained on
images of the split is refused.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from fnmatch import fnmatch
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from . import config as cfg
from .data import assign, clip, read_manifest
from .infer import default_device, md5

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
SIZE_LIMITS = (("small", 16), ("medium", 48), ("large", float("inf")))  # sqrt(box area) in image pixels
AP_CONFIDENCE = 0.001
MAX_DETECTIONS = 300


def match(pred_boxes, pred_cls, true_boxes, true_cls, thresholds):
    """Match predictions (sorted by score) to references. Returns the reference index or -1,
    one column per IoU threshold: best remaining reference of the same class first."""
    result = np.full((len(pred_boxes), len(thresholds)), -1)
    if not len(pred_boxes) or not len(true_boxes):
        return result
    ious = box_iou(torch.as_tensor(pred_boxes), torch.as_tensor(true_boxes)).numpy()
    ious[np.asarray(pred_cls)[:, None] != np.asarray(true_cls)[None]] = 0
    for column, threshold in enumerate(thresholds):
        free = np.ones(len(true_boxes), dtype=bool)
        for i in range(len(pred_boxes)):
            candidates = np.where(free, ious[i], 0)
            j = int(candidates.argmax())
            if candidates[j] >= threshold:
                result[i, column], free[j] = j, False
    return result


def size_of(box):
    side = ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5
    return next(name for name, limit in SIZE_LIMITS if side < limit)


def class_index(names, classes, class_map):
    """Model class id -> project class index; model classes without a project class are left out."""
    return {i: classes.index(class_map.get(name, name)) for i, name in names.items()
            if class_map.get(name, name) in classes}


def predict(model, items, classes, *, imgsz, device, nms_iou, class_map):
    """Run the model image by image and match against the reference labels."""
    to_index = class_index(model.names, classes, class_map)
    if not to_index:
        raise ValueError(f"No model class matches {classes}: {model.names}")
    options = dict(imgsz=imgsz, conf=AP_CONFIDENCE, iou=nms_iou, max_det=MAX_DETECTIONS, device=device, verbose=False)
    images = [np.asarray(Image.open(item.path).convert("RGB"))[..., ::-1].copy() for item in items]
    for image in images[:5]:
        model.predict(image, **options)
    records = []
    for item, image in zip(items, images):
        height, width = image.shape[:2]
        start = perf_counter()
        boxes = model.predict(image, **options)[0].boxes.cpu()
        elapsed = (perf_counter() - start) * 1000
        found = [(to_index[int(c)], float(s), b) for c, s, b in zip(boxes.cls, boxes.conf, boxes.xyxy.numpy())
                 if int(c) in to_index]
        found.sort(key=lambda f: -f[1])
        truth = [clip(b) for b in item.boxes]
        truth = [(classes.index(b[0]), (b[1] * width, b[2] * height, b[3] * width, b[4] * height))
                 for b in truth if b]
        record = {
            "key": item.key, "path": item.path, "ms": elapsed,
            "pred_cls": np.array([f[0] for f in found], dtype=int),
            "conf": np.array([f[1] for f in found], dtype=np.float32),
            "pred_boxes": np.array([f[2] for f in found], dtype=np.float32).reshape(-1, 4),
            "true_cls": np.array([t[0] for t in truth], dtype=int),
            "true_boxes": np.array([t[1] for t in truth], dtype=np.float32).reshape(-1, 4),
        }
        record["tp"] = match(record["pred_boxes"], record["pred_cls"], record["true_boxes"],
                             record["true_cls"], IOU_THRESHOLDS) >= 0
        records.append(record)
    return records


def average_precision(records, classes, core):
    """mAP over the classes that occur in the references, over the core classes, and per class."""
    tp, conf, pred_cls, true_cls = (np.concatenate([r[k] for r in records])
                                    for k in ("tp", "conf", "pred_cls", "true_cls"))
    if not len(true_cls):
        return None
    _, _, p, r, f1, ap, present, *_ = ap_per_class(tp, conf, pred_cls, true_cls)
    metrics = {"mAP50": ap[:, 0].mean(), "mAP50-95": ap.mean(), "precision": p.mean(), "recall": r.mean(),
               "F1": f1.mean()}
    chosen = [i for i, c in enumerate(present) if classes[int(c)] in core]
    if chosen:
        metrics.update({"mAP50_core": ap[chosen, 0].mean(), "mAP50-95_core": ap[chosen].mean()})
    for i, c in enumerate(present):
        metrics[f"mAP50_{classes[int(c)]}"] = ap[i, 0]
        metrics[f"mAP50-95_{classes[int(c)]}"] = ap[i].mean()
    return {k: float(v) for k, v in metrics.items()}


def operating_point(records, classes, conf):
    """Counts at the confidence threshold the application uses, IoU 0.5."""
    total, by_class, by_size, errors = Counter(), defaultdict(Counter), defaultdict(Counter), []
    for record in records:
        keep = record["conf"] > conf  # like Ultralytics in the application
        boxes, labels = record["pred_boxes"][keep], record["pred_cls"][keep]
        matched = match(boxes, labels, record["true_boxes"], record["true_cls"], [0.5])[:, 0]
        found = set(matched[matched >= 0].tolist())
        for i, j in enumerate(matched):
            kind = "tp" if j >= 0 else "fp"
            total[kind] += 1
            by_class[classes[labels[i]]][kind] += 1
        for j, (label, box) in enumerate(zip(record["true_cls"], record["true_boxes"])):
            kind = "found" if j in found else "missed"
            by_size[size_of(box)][kind] += 1
            if j not in found:
                total["fn"] += 1
                by_class[classes[label]]["fn"] += 1
        errors.append({"record": record, "boxes": boxes, "labels": labels, "scores": record["conf"][keep],
                       "false_positives": np.flatnonzero(matched < 0).tolist(),
                       "missed": [j for j in range(len(record["true_cls"])) if j not in found]})
    tp, fp, fn = total["tp"], total["fp"], total["fn"]
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    summary = {"conf": conf, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
               "F1": 2 * precision * recall / max(precision + recall, 1e-9),
               "by_class": {c: {k: by_class[c][k] for k in ("tp", "fp", "fn")} for c in classes},
               "recall_by_size": {name: {"found": by_size[name]["found"],
                                         "total": sum(by_size[name].values())} for name, _ in SIZE_LIMITS}}
    return summary, errors


def intervals(records, groups, classes, core, samples=1000, seed=0):
    """95 % percentile intervals of the core-class mAP from resampling image groups.

    Only the core classes: buses or motorcycles sit in a single group, so many samples would lack
    them and average over other classes. Samples without one of the core classes are skipped.
    With so few groups the interval is a rough guide, not an exact one.
    """
    by_group = defaultdict(list)
    for record in records:
        by_group[groups[record["key"]]].append(record)
    needed = {classes.index(c) for c in core} & {int(c) for r in records for c in r["true_cls"]}
    if not needed:
        return {"groups": len(by_group), "samples": 0}
    names, rng, values = sorted(by_group), np.random.default_rng(seed), defaultdict(list)
    for _ in range(samples):
        drawn = [r for g in rng.choice(names, len(names)) for r in by_group[g]]
        if needed <= {int(c) for r in drawn for c in r["true_cls"]}:
            scores = average_precision(drawn, classes, core)
            for key in ("mAP50_core", "mAP50-95_core"):
                values[key].append(scores[key])
    return {"groups": len(names), "samples": len(values["mAP50_core"]),
            **{k: [float(v) for v in np.percentile(x, [2.5, 97.5])] for k, x in values.items()}}


def draw_errors(errors, classes, path, limit=12, columns=4, tile=360):
    """Images with the most errors: references green, hits blue, false alarms red, misses orange."""
    ranked = sorted(errors, key=lambda e: -(len(e["false_positives"]) + len(e["missed"])))
    ranked = [e for e in ranked if e["false_positives"] or e["missed"]][:limit]
    if not ranked:
        return False
    rows = -(-len(ranked) // columns)
    sheet = Image.new("RGB", (columns * tile, rows * tile), "#20252a")
    for n, error in enumerate(ranked):
        image = Image.open(error["record"]["path"]).convert("RGB")
        scale = min(tile / image.width, tile / image.height)
        image = image.resize((int(image.width * scale), int(image.height * scale)))
        pen = ImageDraw.Draw(image)

        def box(coordinates, color, text):
            x1, y1, x2, y2 = (float(v) * scale for v in coordinates)
            pen.rectangle((x1, y1, x2, y2), outline=color, width=2)
            pen.text((x1 + 3, max(y1 - 11, 0)), text, fill=color)

        for j, (label, b) in enumerate(zip(error["record"]["true_cls"], error["record"]["true_boxes"])):
            missed = j in error["missed"]
            box(b, "#ffae32" if missed else "#5fd35f", f"missed {classes[label]}" if missed else "")
        for i, (label, score, b) in enumerate(zip(error["labels"], error["scores"], error["boxes"])):
            false = i in error["false_positives"]
            box(b, "#ff5050" if false else "#4aa8ff", f"{classes[label]} {score:.2f}")
        sheet.paste(image, ((n % columns) * tile, (n // columns) * tile))
    sheet.save(path, quality=90)
    return True


def subset_scores(records, patterns, classes, settings):
    """The same scores for parts of the split, chosen by file name (evaluate.subsets: {name: pattern})."""
    result = {}
    for name, pattern in patterns.items():
        part = [r for r in records if fnmatch(r["path"].name, pattern)]
        if part:
            point, _ = operating_point(part, classes, settings["conf"])
            result[name] = {"images": len(part), "objects": dict(Counter(classes[c] for r in part for c in r["true_cls"])),
                            "metrics": average_precision(part, classes, settings["core_classes"]),
                            "operating_point": {k: point[k] for k in ("tp", "fp", "fn", "precision", "recall")}}
    return result


def refuse_seen_images(weights, items, split):
    """Stop if the run these weights come from was trained on images of the split."""
    saved = Path(weights).parent.parent / "config.yaml"
    if saved.exists():
        seen = {i.key for i in assign(cfg.load(saved)["data"])["train"]} & {i.key for i in items}
        if seen:
            raise ValueError(f"{cfg.relative(weights)} was trained on {len(seen)} images of the {split} split")


def evaluate(config, weights, split="val", device=None, output=None, imgsz=None):
    """Score one checkpoint. Returns a JSON-serialisable report; writes errors.jpg into output."""
    data, settings = config["data"], config["evaluate"]
    classes = list(data["classes"])
    items = assign(data)[split]
    if not items:
        raise ValueError(f"The split {split!r} is empty")
    refuse_seen_images(weights, items, split)
    groups = {key: row["group"] for key, row in read_manifest(data["split"]).items()}
    device = device or default_device()
    imgsz = imgsz or config["train"]["imgsz"]
    model, class_map = YOLO(str(weights)), settings.get("class_map", {})
    records = predict(model, items, classes, imgsz=imgsz, device=device, nms_iou=settings["iou"], class_map=class_map)
    known = set(class_index(model.names, classes, class_map).values())
    point, errors = operating_point(records, classes, settings["conf"])
    report = {
        "weights": cfg.relative(weights), "weights_md5": md5(weights), "config": config["name"],
        "split": split, "split_file": data["split"], "split_md5": md5(cfg.resolve(data["split"])),
        "images": len(items), "imgsz": imgsz, "nms_iou": settings["iou"],
        "classes": classes, "classes_missing_in_model": [c for i, c in enumerate(classes) if i not in known],
        "objects": dict(Counter(classes[c] for r in records for c in r["true_cls"])),
        "metrics": average_precision(records, classes, settings["core_classes"]),
        "interval_95": intervals(records, groups, classes, settings["core_classes"], settings["bootstrap"]),
        "operating_point": point,
        "subsets": subset_scores(records, settings.get("subsets") or {}, classes, settings),
        "latency_ms": {"device": str(device), "median": statistics.median(r["ms"] for r in records),
                       "p95": float(np.percentile([r["ms"] for r in records], 95))},
    }
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / f"evaluation_{split}.json").write_text(json.dumps(report, indent=2) + "\n")
        draw_errors(errors, classes, output / f"errors_{split}.jpg")
    return report


def flat_metrics(report):
    """The report as MLflow metrics, prefixed with the split like the other experiments."""
    split, point = report["split"], report["operating_point"]
    metrics = {f"{split}/{k}": v for k, v in (report["metrics"] or {}).items()}
    for key in ("mAP50_core", "mAP50-95_core"):
        if key in report["interval_95"]:
            metrics[f"{split}/{key}_low"], metrics[f"{split}/{key}_high"] = report["interval_95"][key]
    metrics.update({f"{split}/op_{k}": point[k] for k in ("precision", "recall", "F1", "tp", "fp", "fn")})
    for name, counts in point["recall_by_size"].items():
        if counts["total"]:
            metrics[f"{split}/op_recall_{name}"] = counts["found"] / counts["total"]
    metrics[f"{split}/latency_ms"] = report["latency_ms"]["median"]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", help="run folder of src.detector.train; replaces --config, --weights and --output")
    parser.add_argument("--config")
    parser.add_argument("--weights")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final", action="store_true", help="confirm that model selection is finished")
    parser.add_argument("--device")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--output", help="folder for evaluation_<split>.json and errors_<split>.jpg")
    parser.add_argument("--run-id", help="log the metrics and files to this MLflow run")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split is reserved for the selected model: add --final")
    if bool(args.run) == bool(args.config and args.weights) or args.run and (args.config or args.weights):
        parser.error("give either --run or both --config and --weights")
    folder = cfg.resolve(args.run) if args.run else None
    config = cfg.load(folder / "config.yaml" if folder else args.config, args.set)
    weights = folder / "weights/best.pt" if folder else cfg.resolve(args.weights)
    output = (cfg.resolve(args.output) if args.output else folder / "evaluation" if folder
              else cfg.ROOT / f"runs/detector/evaluation/{weights.parent.parent.name}-{weights.stem}")
    report = evaluate(config, weights, args.split, args.device, output, args.imgsz)
    print(json.dumps(report, indent=2))
    if args.run_id:
        import mlflow

        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        with mlflow.start_run(run_id=args.run_id):
            mlflow.log_metrics(flat_metrics(report))
            mlflow.log_artifacts(str(output), "evaluation")


if __name__ == "__main__":
    main()
