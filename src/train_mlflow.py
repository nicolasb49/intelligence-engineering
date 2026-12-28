"""Train YOLOv8n on a prepared dataset and track parameters, metrics and artifacts in MLflow.

The training settings default to the YOLOv8n baseline of the previous week
(train_yolo_comparison in results/kitti_cnn_ssd.ipynb): COCO start weights, 5 epochs, imgsz 640, rect, batch 16, freeze 10,
AdamW, lr0 0.001, warmup 0.5, seed 42. Only plots=True differs, so that results.png and
the confusion matrix exist.

    python -m src.train_mlflow --run-name A-baseline --data data/mlflow-datasets/A/data.yaml
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import mlflow
import torch
import yaml
from ultralytics import YOLO, settings

from .kitti import ROOT

TRACKING_URI = "http://127.0.0.1:5000"  # localhost:5000 hits the macOS AirPlay receiver
EXPERIMENT = "adas-objekterkennung"
WEIGHTS = ROOT / "models/yolov8n-coco.pt"
PLOTS = ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
         "BoxPR_curve.png", "results.csv", "args.yaml")


def metric_name(key):
    """Ultralytics keys like 'metrics/mAP50(B)' are not valid MLflow metric names."""
    return key.strip().replace("(B)", "").replace("metrics/", "val/")


def count_images(data_yaml, split):
    config = yaml.safe_load(Path(data_yaml).read_text())
    folder = Path(config["path"]) / config[split]
    return sum(1 for path in folder.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"})


def git_commit():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def log_epoch(trainer):
    """Send the curves of each finished epoch to MLflow and print one line."""
    if trainer.epoch >= trainer.epochs:  # Ultralytics calls this again for the final best.pt check
        return
    values = {**trainer.label_loss_items(trainer.tloss, prefix="train"), **trainer.metrics, **trainer.lr}
    mlflow.log_metrics({metric_name(k): float(v) for k, v in values.items()}, step=trainer.epoch + 1)
    print(f"Epoche {trainer.epoch + 1}/{trainer.epochs}: "
          f"box_loss {values['train/box_loss']:.3f}, cls_loss {values['train/cls_loss']:.3f}, "
          f"Precision {values['metrics/precision(B)']:.3f}, Recall {values['metrics/recall(B)']:.3f}, "
          f"mAP50 {values['metrics/mAP50(B)']:.3f}", flush=True)


def train_and_log(run_name, data, epochs=5, dataset_version=None, *, weights=WEIGHTS, seed=42, imgsz=640,
                  batch=16, fraction=1.0, device=None, tracking_uri=TRACKING_URI, experiment=EXPERIMENT):
    """Train one model, log everything to MLflow and return the run id, paths and final metrics."""
    data, weights = Path(data).resolve(), Path(weights)
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    info_file = data.parent / "dataset_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    dataset_version = dataset_version or info.get("dataset_version")
    if not dataset_version:
        raise ValueError("dataset_version is required when the dataset has no dataset_info.json")

    # This function logs to MLflow itself; Ultralytics' own MLflow callback would open a second run.
    settings.update({"mlflow": False})
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    train_settings = dict(epochs=epochs, imgsz=imgsz, rect=True, batch=batch, freeze=10,
                          optimizer="AdamW", lr0=0.001, warmup_epochs=0.5, workers=0, seed=seed,
                          deterministic=True, amp=False, plots=True, fraction=fraction)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"git_commit": git_commit(), "dataset_variant": info.get("variant", "?"),
                         "dataset_description": info.get("description", "")})
        mlflow.log_params({
            "n_train_images": round(count_images(data, "train") * fraction),
            "n_val_images": count_images(data, "val"),
            "n_auto_label_images": info.get("n_auto_label_images", 0),
            "dataset_version": dataset_version,
            "model_variant": "yolov8n",
            "start_weights": weights.name,
            "start_weights_md5": hashlib.md5(weights.read_bytes()).hexdigest(),
            "device": device,
            "data_yaml": str(data.relative_to(ROOT) if data.is_relative_to(ROOT) else data),
            **train_settings,
        })
        mlflow.log_artifact(str(data), "dataset")
        if info_file.exists():
            mlflow.log_artifact(str(info_file), "dataset")

        model = YOLO(weights)
        model.add_callback("on_fit_epoch_end", log_epoch)
        start = perf_counter()
        model.train(data=str(data), device=device, project=str(ROOT / "runs/mlflow"),
                    name=run_name, verbose=False, **train_settings)
        train_time = perf_counter() - start
        trainer = model.trainer
        save_dir = Path(trainer.save_dir)

        # Final validation of best.pt on the validation images.
        final = trainer.metrics
        metrics = {"precision": final["metrics/precision(B)"], "recall": final["metrics/recall(B)"],
                   "mAP50": final["metrics/mAP50(B)"], "mAP50-95": final["metrics/mAP50-95(B)"],
                   "train_time_s": train_time}
        box, names = trainer.validator.metrics.box, trainer.validator.metrics.names
        for i, class_index in enumerate(box.ap_class_index):
            metrics[f"mAP50_{names[int(class_index)]}"] = float(box.ap50[i])
        mlflow.log_metrics(metrics)

        for name in PLOTS:
            if (save_dir / name).exists():
                mlflow.log_artifact(str(save_dir / name), "plots")
        mlflow.log_artifact(str(trainer.best), "weights")
        print(f"Fertig in {train_time:.0f} s. MLflow-Run {run.info.run_id}, best.pt: {trainer.best}")
    return {"run_id": run.info.run_id, "save_dir": save_dir, "best": Path(trainer.best), "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data", required=True, type=Path, help="data.yaml of the dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dataset-version", help="default: dataset_version from dataset_info.json")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of training images (smoke tests)")
    parser.add_argument("--device", help="default: mps if available, else cpu")
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    parser.add_argument("--experiment", default=EXPERIMENT)
    args = parser.parse_args()
    train_and_log(args.run_name, args.data, args.epochs, args.dataset_version, weights=args.weights,
                  seed=args.seed, imgsz=args.imgsz, batch=args.batch, fraction=args.fraction,
                  device=args.device, tracking_uri=args.tracking_uri, experiment=args.experiment)


if __name__ == "__main__":
    main()
