"""Export KITTI pseudo-labels and fine-tune YOLO on drive-verified frames."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from .evaluation import COLORS, WidthRecall, load_rgb
from .kitti import (
    CLASSES, ROOT, SIZE, TRAINING, Scenes, batches, expanded_training_ids,
    image_path, image_tensor, read_splits,
)
from .yolo import export_subset, yolo_predictor

BASELINE = ROOT / "models/kitti-yolov8n-full.pt"
STUDENT = ROOT / "models/kitti-yolov8n-self-trained.pt"
LABELS = ROOT / "data/self-training/kitti-yolo-labels.zip"
RUN = ROOT / "runs/kitti/self-training"
PSEUDO_SCORE = 0.50
EVAL_SCORE = 0.25
NMS_IOU = 0.50
MAX_DETECTIONS = 100
KITTI_IMAGE_COUNTS = {"training": 7481, "testing": 7518}


def self_training_splits():
    base, extension = read_splits()
    splits = {name: base[name] + extension[name] for name in base}
    splits["pseudo_train"] = sorted(set(expanded_training_ids()) - set(splits["train"]))
    return splits


def checkpoint_digest(checkpoint):
    with Path(checkpoint).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_pseudo_labels(checkpoint=BASELINE, destination=LABELS):
    """Write one YOLO label file per image, referring back to the DVC raw images."""
    split_by_id = {key: split for split, ids in self_training_splits().items() for key in ids}
    groups = {split: sorted((TRAINING.parent / split / "image_2").glob("*.png"))
              for split in KITTI_IMAGE_COUNTS}
    if {split: len(paths) for split, paths in groups.items()} != KITTI_IMAGE_COUNTS:
        raise FileNotFoundError("Run dvc pull data/raw/kitti.dvc to restore the complete KITTI image sets")
    if not split_by_id.keys() <= {path.stem for path in groups["training"]}:
        raise FileNotFoundError("The KITTI training images are incomplete")
    predict = yolo_predictor(checkpoint, PSEUDO_SCORE, NMS_IOU, MAX_DETECTIONS)
    config = {"checkpoint_sha256": checkpoint_digest(checkpoint), "classes": CLASSES,
              "score": PSEUDO_SCORE, "nms_iou": NMS_IOU, "max_detections": MAX_DETECTIONS,
              "width": SIZE[0], "height": SIZE[1]}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        draft = Path(temp) / destination.name
        with ZipFile(draft, "w") as archive:
            def write(name, contents):
                archive.writestr(ZipInfo(name), contents, compress_type=ZIP_DEFLATED)

            write("config.json", json.dumps(config, indent=2) + "\n")
            manifest = []
            batch_size = 16
            for partition, paths in groups.items():
                for start in range(0, len(paths), batch_size):
                    batch = paths[start:start + batch_size]
                    frames = []
                    for path in batch:
                        with Image.open(path) as source:
                            frames.append(image_tensor(source))
                    with torch.inference_mode():
                        predictions = predict(frames)
                    for path, pred in zip(batch, predictions, strict=True):
                        cohort = (split_by_id.get(path.stem, "unmapped")
                                  if partition == "training" else "official_test")
                        label_path = f"labels/{partition}/{path.stem}.txt"
                        rows = []
                        for label, (left, top, right, bottom) in zip(
                            pred["labels"].tolist(), pred["boxes"].tolist(), strict=True
                        ):
                            cx, cy = (left + right) / (2 * SIZE[0]), (top + bottom) / (2 * SIZE[1])
                            width, height = (right - left) / SIZE[0], (bottom - top) / SIZE[1]
                            if width > 0 and height > 0:
                                rows.append(f"{label - 1} {cx:.8f} {cy:.8f} {width:.8f} {height:.8f}\n")
                        write(label_path, "".join(rows))
                        manifest.append({"image": str(path.relative_to(TRAINING.parent)),
                                         "label": label_path, "cohort": cohort, "boxes": len(rows)})
                    if start == 0 or start + batch_size >= len(paths) or start % 1600 == 0:
                        print(f"{partition}: {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
            write("manifest.csv", pd.DataFrame(manifest).to_csv(index=False, lineterminator="\n"))
        draft.replace(destination)
    return destination


def train_student(archive_path=LABELS, baseline=BASELINE, *, epochs=2, device="cpu"):
    """Continue the baseline with original labels and positive pseudo-training frames."""
    splits = self_training_splits()
    RUN.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dataset-", dir=RUN) as temp, ZipFile(archive_path) as archive:
        config = json.loads(archive.read("config.json"))
        if config["checkpoint_sha256"] != checkpoint_digest(baseline) or tuple(config["classes"]) != CLASSES:
            raise ValueError("The pseudo-label archive must match the baseline checkpoint and classes")
        dataset = Path(temp)
        config_path = export_subset(dataset, {name: splits[name] for name in ("train", "val")})
        added = 0
        for key in splits["pseudo_train"]:
            labels = archive.read(f"labels/training/{key}.txt")
            if labels:
                source = image_path(key)
                copyfile(source, dataset / "images/train" / source.name)
                (dataset / "labels/train" / f"{key}.txt").write_bytes(labels)
                added += 1
        if not added:
            raise ValueError("No drive-verified training images have pseudo-labels")
        print(f"Training: {len(splits['train'])} KITTI reference images + {added} pseudo-labeled images",
              flush=True)
        model = YOLO(baseline)
        model.train(data=str(config_path), epochs=epochs, imgsz=640, rect=True, batch=16,
                    freeze=10, optimizer="AdamW", lr0=0.0001, warmup_epochs=0.0,
                    workers=0, device=device, seed=42, amp=False, plots=False,
                    project=str(RUN), name="student", verbose=False)
    return Path(model.trainer.best)


@torch.inference_mode()
def predict_split(checkpoint, image_ids, score):
    """Yield per-image predictions, KITTI boxes and counts on the common input grid."""
    detector = yolo_predictor(checkpoint, score, NMS_IOU, MAX_DETECTIONS)
    scenes = Scenes(image_ids)
    for batch in batches(scenes):
        images, targets = zip(*batch)
        for prediction, target in zip(detector(list(images)), targets, strict=True):
            counts = WidthRecall(score)
            counts.update([prediction], [target])
            scores = prediction["scores"].tolist()
            matched = counts.matched.total()
            report = {"detections": len(scores), "matched": matched,
                      "missed": counts.reference.total() - matched,
                      "false_positive": counts.false_positives,
                      "ignored": len(scores) - matched - counts.false_positives,
                      "scores": scores}
            yield prediction, target, report


def compare_holdout(checkpoints, example_ids=()):
    image_ids = self_training_splits()["holdout"]
    if not set(example_ids) <= set(image_ids):
        raise ValueError("Comparison examples must be from the KITTI holdout")
    rows = []
    examples = {key: {} for key in example_ids}
    for name, checkpoint in checkpoints.items():
        totals = dict.fromkeys(("detections", "matched", "missed", "false_positive", "ignored"), 0)
        scores = []
        for key, (prediction, target, report) in zip(
            image_ids, predict_split(checkpoint, image_ids, EVAL_SCORE), strict=True
        ):
            for metric in totals:
                totals[metric] += report[metric]
            scores.extend(report["scores"])
            if key in examples:
                examples[key]["KITTI-Referenz"] = target
                examples[key][name] = prediction
        confidence = pd.Series(scores, dtype=float)
        rows.append({"Modell": name, **totals, "mean_score": confidence.mean(),
                     "median_score": confidence.median()})
    return pd.DataFrame(rows).set_index("Modell"), examples


def render_examples(examples):
    """Draw class labels and model scores. Reference boxes have no model score."""
    width, height = SIZE
    columns = len(next(iter(examples.values())))
    header = 23
    canvas = Image.new("RGB", (columns * width, len(examples) * (height + header)), "#20252a")
    titles = ImageDraw.Draw(canvas)
    for row, (key, panels) in enumerate(examples.items()):
        frame = load_rgb(key).resize(SIZE, Image.Resampling.BILINEAR)
        for column, (title, prediction) in enumerate(panels.items()):
            x, y = column * width, row * (height + header)
            tile = frame.copy()
            pen = ImageDraw.Draw(tile)
            scores = prediction.get("scores", [None] * len(prediction["labels"]))
            ignore = prediction.get("iscrowd", [False] * len(prediction["labels"]))
            for box, label, score, skipped in zip(
                prediction["boxes"].tolist(), prediction["labels"].tolist(), scores, ignore, strict=True
            ):
                if skipped:
                    continue
                name = CLASSES[label - 1]
                color = COLORS[label - 1]
                pen.rectangle(box, outline=color, width=2)
                caption = name if score is None else f"{name} {score:.2f}"
                pen.text((box[0], max(0, box[1] - 11)), caption, fill=color, stroke_width=1,
                         stroke_fill="black")
            titles.text((x + 5, y + 4), f"{key} | {title}", fill="white")
            canvas.paste(tile, (x, y + header))
    return canvas
