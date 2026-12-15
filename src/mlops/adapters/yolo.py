"""Ultralytics YOLO helpers: train a model you configured yourself and log it, and turn any
YOLO checkpoint into a detector for evaluate.

    from ultralytics import YOLO
    from src.mlops.adapters import yolo

    model = YOLO("yolov8s.pt")                       # or YOLO("my-model.yaml"), any version
    with tracking.start(EXP, data, seed=42, model="yolov8s", params=args) as run:
        best = yolo.train(run, model, data, **args)  # args go 1:1 to model.train()
        evaluate.detection(yolo.Detector(best, data), data, run=run)
"""
from pathlib import Path
from time import perf_counter

# Ultralytics arguments that switch every augmentation off.
NO_AUGMENTATION = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0, translate=0.0, scale=0.0,
                       shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, bgr=0.0, mosaic=0.0,
                       mixup=0.0, cutmix=0.0, copy_paste=0.0, erasing=0.0, close_mosaic=0)

PLOTS = ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png",
         "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png", "labels.jpg", "args.yaml")
SKIP_ARGS = {"data", "project", "name", "save_dir", "exist_ok", "verbose"}


def train(run, model, dataset, project="runs/mlflow", weights="best", **train_args):
    """Train an already built YOLO model on `dataset`, logging into `run`:
    epoch curves (epoch/...), every argument Ultralytics actually used (yolo.*, augmentation
    included), train_time_s, plots and best.pt/last.pt. Returns the path of best.pt (or last.pt)."""
    from ultralytics import settings
    from ..config import resolve

    settings.update({"mlflow": False})
    data_yaml = dataset.to_yolo()

    def log_epoch(trainer):
        if trainer.epoch >= trainer.epochs:      # Ultralytics calls this again for the final check
            return
        values = {**trainer.label_loss_items(trainer.tloss, prefix="train"), **trainer.metrics, **trainer.lr}
        run.log_epoch(trainer.epoch + 1, {_name(k): float(v) for k, v in values.items()})

    model.add_callback("on_fit_epoch_end", log_epoch)
    start = perf_counter()
    model.train(data=str(data_yaml), project=str(resolve(project) / run.tags["group"]), name=run.name,
                exist_ok=True, verbose=False, **train_args)
    trainer = model.trainer
    run.log_metrics(train_time_s=perf_counter() - start, epochs_trained=trainer.epoch + 1)
    run.log_params({k: v for k, v in vars(trainer.args).items() if k not in SKIP_ARGS}, prefix="yolo.")
    save_dir = Path(trainer.save_dir)
    for file in PLOTS:
        if (save_dir / file).exists():
            run.log_artifact(save_dir / file, "plots")
    best, last = Path(trainer.best), Path(trainer.last)
    for path in (best, last):
        if path.exists():
            run.log_artifact(path, "model")
    chosen = best if weights == "best" else last
    run.set_tags(model_file=chosen.name, model_local_path=str(chosen.resolve()))
    return chosen


def _name(key):
    return key.strip().replace("(B)", "").replace("metrics/", "val_")


class Detector:
    """Wrap a YOLO checkpoint (path, YOLO object or a TrackedRun) for evaluate.

    Classes are matched by name: model classes that are not in the dataset are dropped, so a
    COCO model can be scored on the project classes too (rename={"car": "Car"} if names differ)."""

    def __init__(self, weights, dataset, imgsz=640, conf=0.001, iou=0.7, max_det=300, device=None, rename=None):
        from ultralytics import YOLO
        if hasattr(weights, "artifact"):            # a TrackedRun
            weights = weights.artifact(f"model/{weights.tags.get('model_file', 'best.pt')}")
        self.model = weights if hasattr(weights, "predict") else YOLO(str(weights))
        self.kwargs = dict(imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, verbose=False)
        if device:
            self.kwargs["device"] = device
        rename = rename or {}
        names = self.model.names
        self.mapping = {i: dataset.classes.index(rename.get(n, n)) for i, n in names.items()
                        if rename.get(n, n) in dataset.classes}
        if not self.mapping:
            raise ValueError(f"No model class matches the dataset classes {dataset.classes}: {names}")

    def __call__(self, image):
        import torch
        result = self.model.predict(str(image), **self.kwargs)[0]
        classes = result.boxes.cls.long().cpu()
        keep = torch.tensor([int(c) in self.mapping for c in classes], dtype=torch.bool)
        labels = torch.tensor([self.mapping[int(c)] for c in classes[keep]], dtype=torch.long)
        return result.boxes.xyxy.cpu()[keep], result.boxes.conf.cpu()[keep], labels
