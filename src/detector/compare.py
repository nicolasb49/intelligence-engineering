"""Compare trained candidates on the validation split, seeds averaged.

    python -m src.detector.compare runs/detector/<name> [runs/detector/<name>-s43 ...]

Runs whose names differ only in the suffix -s<seed> are averaged. Next to the full validation
split, the table shows the score on its "dissimilar" images: those without a nearly identical
training image in any compared run (similarity <= 0.95, see audit.py). Many validation images show
the same scene as training images, so the full score mostly says how well a model knows the test
track. The filter only removes the closest pairs; the rest is not guaranteed to be a new scene.
"""
import argparse
import json
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from ultralytics import YOLO

from . import config as cfg
from .audit import SIMILAR, inspect
from .data import assign, sources
from .evaluate import average_precision, operating_point, predict
from .infer import default_device


thumbnail = lru_cache(maxsize=None)(lambda path: inspect(path)[2])


def dissimilar(data, parts):
    """Validation images without a nearly identical training image (public train_only data left out)."""
    skipped = {spec["name"] for spec in sources(data) if spec.get("train_only")}
    train = np.stack([thumbnail(path) for path in {i.path for i in parts["train"] if i.source not in skipped}])
    return {i.key for i in parts["val"] if (train @ thumbnail(i.path)).max() <= SIMILAR}


def score(folder, config, items, subset, device):
    classes, settings = config["data"]["classes"], config["evaluate"]
    records = predict(YOLO(str(folder / "weights/best.pt")), items, classes, imgsz=config["train"]["imgsz"],
                      device=device, nms_iou=settings["iou"], class_map=settings.get("class_map", {}))
    row = {}
    for label, part in (("all", records), ("dissimilar", [r for r in records if r["key"] in subset])):
        if not part:
            raise SystemExit(f"No {label} validation images left to score")
        metrics = average_precision(part, classes, settings["core_classes"])
        point, _ = operating_point(part, classes, settings["conf"])
        row.update({f"{label} {k}": metrics[k] for k in ("mAP50", "mAP50-95", "mAP50-95_core")})
        row.update({f"{label} {k}": point[k] for k in ("precision", "recall")})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--json", help="also write the values of every run to this file")
    args = parser.parse_args()
    folders = [cfg.resolve(r) for r in args.runs]
    configs = [cfg.load(folder / "config.yaml") for folder in folders]
    items, subset = None, None
    for folder, config in zip(folders, configs):
        parts = assign(config["data"])
        found = {(i.key, i.boxes) for i in parts["val"]}
        if items is None:
            items, expected, subset = parts["val"], found, {i.key for i in parts["val"]}
        if found != expected:
            raise SystemExit(f"{folder.name} was validated on other images or labels")
        subset &= dissimilar(config["data"], parts)
    groups, values = defaultdict(list), {}
    for folder, config in zip(folders, configs):
        values[folder.name] = score(folder, config, items, subset, args.device)
        groups[re.sub(r"-s\d+$", "", folder.name)].append(values[folder.name])
    columns = list(next(iter(values.values())))
    print(f"Validation: {len(items)} images, {len(subset)} of them dissimilar to training\n")
    print("| Candidate | Seeds | " + " | ".join(columns) + " |")
    print("| --- | ---: |" + " ---: |" * len(columns))
    for name, rows in groups.items():
        cells = []
        for column in columns:
            numbers = [r[column] for r in rows]
            spread = f" ± {np.std(numbers, ddof=1):.3f}" if len(numbers) > 1 else ""
            cells.append(f"{np.mean(numbers):.3f}{spread}")
        print(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
    if args.json:
        cfg.resolve(args.json).write_text(json.dumps({"dissimilar_images": sorted(subset), "runs": values}, indent=2) + "\n")


if __name__ == "__main__":
    main()
