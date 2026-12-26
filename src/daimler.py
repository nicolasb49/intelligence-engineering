"""Paths, classes and Label Studio conversions for the Daimler truck self-training task."""
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data/raw/daimler/images"
WORK = ROOT / "data/daimler"
MANUAL = WORK / "manual-50.json"
PRELABELS = WORK / "prelabels-249.json"
CORRECTED = WORK / "corrected-249.json"

# Project classes. Vans and passenger cars form one class "Car": COCO only knows "car",
# and the hand-labelled images contain 25 vans but a single passenger car.
CLASSES = ("Car", "truck", "bus", "pedestrian", "cyclist", "motorcycle")
# Labels that still exist in the Label Studio project but are merged on reading.
MERGED = {"van": "Car"}

# Label Studio serves local files relative to LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT,
# which points at data/raw (see the label-studio alias in ~/.zshrc).
LOCAL_FILES_URL = "/data/local-files/?d=daimler/images/{}"

# Uploads through the Label Studio UI get an 8-character hash prefix: "f993814f-frame_25_png...".
UPLOAD_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def original_name(task):
    """Return the dataset filename of a Label Studio task, whether uploaded or served locally."""
    if task["data"].get("filename"):
        return task["data"]["filename"]
    return UPLOAD_PREFIX.sub("", Path(task["file_upload"]).name)


def to_label_studio(label, box, width, height, score=None):
    """Convert a pixel box (x1, y1, x2, y2) into a Label Studio rectangle result."""
    x1, y1, x2, y2 = box
    result = {
        "from_name": "label", "to_name": "image", "type": "rectanglelabels",
        "original_width": width, "original_height": height, "image_rotation": 0,
        "value": {"x": 100 * x1 / width, "y": 100 * y1 / height,
                  "width": 100 * (x2 - x1) / width, "height": 100 * (y2 - y1) / height,
                  "rotation": 0, "rectanglelabels": [label]},
    }
    if score is not None:
        result["score"] = round(float(score), 4)
    return result


def from_label_studio(result):
    """Convert a Label Studio rectangle result into (project class, pixel box)."""
    v, w, h = result["value"], result["original_width"], result["original_height"]
    label = v["rectanglelabels"][0]
    x1, y1 = v["x"] * w / 100, v["y"] * h / 100
    return MERGED.get(label, label), (x1, y1, x1 + v["width"] * w / 100, y1 + v["height"] * h / 100)


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(predicted, reference, threshold=0.5):
    """Greedily pair predicted and reference (label, box) objects by IoU, ignoring the class.

    Returns the matched index pairs, the unmatched predictions (false positives)
    and the unmatched references (missed objects).
    """
    pairs = sorted(((iou(p[1], r[1]), i, j) for i, p in enumerate(predicted)
                    for j, r in enumerate(reference)), reverse=True)
    used_p, used_r, matched = set(), set(), []
    for value, i, j in pairs:
        if value < threshold:
            break
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        matched.append((i, j))
    false_positives = [i for i in range(len(predicted)) if i not in used_p]
    missed = [j for j in range(len(reference)) if j not in used_r]
    return matched, false_positives, missed


def slim_export(path):
    """Keep only what the analysis needs from a Label Studio JSON export (no user details)."""
    tasks = []
    for task in json.loads(Path(path).read_text()):
        annotation = next(a for a in task["annotations"] if not a["was_cancelled"])
        tasks.append({
            "filename": original_name(task),
            "labels": [r for r in annotation["result"] if r["type"] == "rectanglelabels"],
            "predictions": [r for p in task.get("predictions", []) for r in p["result"]],
            "lead_time_s": annotation["lead_time"],
        })
    return sorted(tasks, key=lambda t: t["filename"])


def slim_database(db_path, project_id=1):
    """Same as slim_export, but read straight from the Label Studio SQLite database (read-only)."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT t.id, t.data, f.file, c.result, c.lead_time FROM task t"
        " JOIN task_completion c ON c.task_id = t.id AND c.was_cancelled = 0"
        " LEFT JOIN data_import_fileupload f ON f.id = t.file_upload_id"
        " WHERE t.project_id = ? ORDER BY t.id", (project_id,)).fetchall()
    predictions = {}
    for task_id, result in db.execute(
            "SELECT task_id, result FROM prediction WHERE project_id = ?", (project_id,)):
        predictions.setdefault(task_id, []).extend(json.loads(result))
    db.close()
    tasks = []
    for task_id, data, upload, result, lead_time in rows:
        task = {"data": json.loads(data), "file_upload": upload or ""}
        tasks.append({
            "filename": original_name(task),
            "labels": [r for r in json.loads(result) if r["type"] == "rectanglelabels"],
            "predictions": predictions.get(task_id, []),
            "lead_time_s": lead_time,
        })
    return sorted(tasks, key=lambda t: t["filename"])


# Settings of the week-3 retraining (runs/daimler/yolov8m-finetune/args.yaml). Experiments A and B
# reuse them unchanged; warmup_bias_lr=0 keeps the class loss from exploding on Apple MPS.
RETRAIN_SETTINGS = dict(epochs=30, imgsz=640, batch=8, rect=False, freeze=10, optimizer="AdamW",
                        lr0=0.001, warmup_epochs=1, warmup_bias_lr=0.0, workers=0, seed=42,
                        deterministic=True, amp=False)
# Ultralytics' augmentation arguments, logged explicitly so the runs document what was used.
AUGMENTATION = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                "flipud", "fliplr", "bgr", "mosaic", "close_mosaic", "mixup", "cutmix", "copy_paste",
                "auto_augment", "erasing")
# Experiment C: stronger than the defaults used in A and B (degrees 0, hsv_v 0.4, scale 0.5).
# fliplr stays at 0.5, the value with the most variation. The rotation is small because boxes stay
# axis-aligned and get loose around rotated objects. Reasons per value: section 8 of the notebook.
AUGMENTATION_C = dict(degrees=5.0, hsv_v=0.6, scale=0.7)
EXPERIMENT = "daimler-experimente"
TRACKING_URI = "http://127.0.0.1:5000"  # localhost:5000 hits the macOS AirPlay receiver


def train_and_log(run_name, data_yaml, dataset_version, n_train, n_val, *, weights,
                  experiment=EXPERIMENT, tracking_uri=TRACKING_URI, project=None, **overrides):
    """Train YOLO with the week-3 settings and log parameters, metrics and artifacts to MLflow.

    overrides replace single training settings, e.g. augmentation values (AUGMENTATION_C).

    Logs the metrics of the last epoch (the model the table reports) and, prefixed with best_,
    those of best.pt, which Ultralytics selects on the same validation images.
    """
    import csv
    import hashlib
    from time import perf_counter

    import mlflow
    import torch
    from ultralytics import YOLO, settings
    from ultralytics.cfg import get_cfg

    from .train_mlflow import git_commit, log_epoch

    weights = Path(weights)
    train_settings = {**RETRAIN_SETTINGS, **overrides, "plots": True}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    defaults = get_cfg()
    augmentation = {k: train_settings.get(k, getattr(defaults, k)) for k in AUGMENTATION}
    changed = {k: v for k, v in augmentation.items() if v != getattr(defaults, k)}

    settings.update({"mlflow": False})  # avoid a second run from Ultralytics' own callback
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"git_commit": git_commit(), "dataset": "daimler"})
        mlflow.log_params({
            "model_version": weights.name,
            "start_weights_md5": hashlib.md5(weights.read_bytes()).hexdigest(),
            "dataset_version": dataset_version,
            "git_commit": git_commit(),
            "n_train_images": n_train,
            "n_val_images": n_val,
            "device": device,
            **{k: v for k, v in train_settings.items() if k != "plots" and k not in AUGMENTATION},
            **{f"aug_{k}": v for k, v in augmentation.items()},
            "augmentation": "YOLO-Default" + "".join(f", {k}={v}" for k, v in changed.items()),
        })
        mlflow.log_artifact(str(data_yaml), "dataset")

        model = YOLO(weights)
        model.add_callback("on_fit_epoch_end", log_epoch)
        start = perf_counter()
        model.train(data=str(data_yaml), device=device, project=str(project or ROOT / "runs/mlflow"),
                    name=run_name, exist_ok=True, verbose=False, **train_settings)
        train_time = perf_counter() - start
        trainer = model.trainer
        save_dir = Path(trainer.save_dir)

        with (save_dir / "results.csv").open() as file:
            last = {k.strip(): float(v) for k, v in list(csv.DictReader(file))[-1].items()}
        best = trainer.metrics
        metrics = {"precision": last["metrics/precision(B)"], "recall": last["metrics/recall(B)"],
                   "mAP50": last["metrics/mAP50(B)"], "mAP50-95": last["metrics/mAP50-95(B)"],
                   "train_time_s": train_time,
                   "best_precision": best["metrics/precision(B)"], "best_recall": best["metrics/recall(B)"],
                   "best_mAP50": best["metrics/mAP50(B)"], "best_mAP50-95": best["metrics/mAP50-95(B)"]}
        box, names = trainer.validator.metrics.box, trainer.validator.metrics.names
        for i, class_index in enumerate(box.ap_class_index):
            metrics[f"best_mAP50_{names[int(class_index)]}"] = float(box.ap50[i])
        mlflow.log_metrics(metrics)

        for name in ("results.png", "results.csv", "args.yaml", "confusion_matrix.png",
                     "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
            if (save_dir / name).exists():
                mlflow.log_artifact(str(save_dir / name), "plots")
        mlflow.log_artifact(str(trainer.best), "weights")
    return {"run_id": run.info.run_id, "save_dir": save_dir, "last": Path(trainer.last),
            "metrics": metrics}
