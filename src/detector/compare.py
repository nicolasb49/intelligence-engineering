"""Compare trained candidates on the validation split, seeds averaged.

    python -m src.detector.compare runs/detector/<name> [runs/detector/<name>-s43 ...]

Runs whose names differ only in the suffix -s<seed> are averaged. Next to the full validation
split, the table shows the score on "new" images: those without a nearly identical training image
(similarity <= 0.95, see audit.py). Many validation images show the same scene as training images,
so the full score mostly says how well a model knows the test track.
"""
import argparse
import json
import re
from collections import defaultdict

import numpy as np
from ultralytics import YOLO

from . import config as cfg
from .audit import SIMILAR, inspect
from .data import assign
from .evaluate import average_precision, default_device, operating_point, predict


def new_images(data):
    """Validation images without a nearly identical training image from the same domain."""
    parts = assign(data)
    train = {i.key: i for i in parts["train"] if i.source.startswith("daimler")}
    thumbnails = np.stack([inspect(i.path)[2] for i in train.values()])
    return parts["val"], {i.key for i in parts["val"] if (thumbnails @ inspect(i.path)[2]).max() <= SIMILAR}


def score(folder, items, new, device):
    config = cfg.load(folder / "config.yaml")
    classes, settings = config["data"]["classes"], config["evaluate"]
    records = predict(YOLO(str(folder / "weights/best.pt")), items, classes, imgsz=config["train"]["imgsz"],
                      device=device, nms_iou=settings["iou"])
    row = {}
    for label, part in (("all", records), ("new", [r for r in records if r["key"] in new])):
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
    items, new = new_images(cfg.load(folders[0] / "config.yaml")["data"])
    expected = {(i.key, i.boxes) for i in items}
    groups, values = defaultdict(list), {}
    for folder in folders:
        if {(i.key, i.boxes) for i in assign(cfg.load(folder / "config.yaml")["data"])["val"]} != expected:
            raise SystemExit(f"{folder.name} was validated on other images or labels")
        values[folder.name] = score(folder, items, new, args.device)
        groups[re.sub(r"-s\d+$", "", folder.name)].append(values[folder.name])
    columns = list(next(iter(values.values())))
    print(f"Validation: {len(items)} images, {len(new)} of them new\n")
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
        cfg.resolve(args.json).write_text(json.dumps({"new_images": sorted(new), "runs": values}, indent=2) + "\n")


if __name__ == "__main__":
    main()
