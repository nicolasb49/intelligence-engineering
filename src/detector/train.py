"""Train the main detector from a config and track the run in MLflow.

    python -m src.detector.train --config configs/detector/<name>.yaml
    python -m src.detector.train --config ... --set train.epochs=5 name=smoke
    python -m src.detector.train --resume runs/detector/<name>

A resumed training continues the same MLflow run. The test split is never touched here.
"""
import argparse
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import mlflow
import torch
import ultralytics
import yaml
from ultralytics import YOLO, settings

from ..train_mlflow import git_commit
from . import config as cfg
from .data import build
from .evaluate import evaluate, flat_metrics
from .infer import default_device, md5

RUNS = cfg.ROOT / "runs/detector"
PLOTS = ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png",
         "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png", "labels.jpg", "val_batch0_labels.jpg",
         "val_batch0_pred.jpg", "args.yaml")


def hardware():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if platform.system() == "Darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


def dirty():
    status = subprocess.run(["git", "status", "--porcelain"], cwd=cfg.ROOT, capture_output=True, text=True).stdout
    return bool(status.strip())


def start_model(config):
    """Load the start weights. class_aliases renames classes (person -> pedestrian), so that
    Ultralytics, which matches heads by class name, also keeps those pretrained outputs."""
    model = YOLO(str(cfg.resolve(config["model"]["weights"])))
    aliases = config["model"].get("class_aliases") or {}
    model.model.names = {i: aliases.get(name, name) for i, name in model.names.items()}
    return model


def parameters(config, info, weights, device):
    train = info["splits"]["train"]
    return {
        "model_variant": config["model"]["name"], "start_weights": cfg.relative(weights),
        "start_weights_md5": md5(weights), "start_weights_origin": config["model"]["origin"],
        "dataset_version": info["dataset_version"], "split_file": info["split_file"],
        "n_train_images": train["images"], "n_train_unique_images": train["unique_images"],
        **{f"n_{split}_images": info["splits"].get(split, {}).get("images", 0) for split in ("val", "test")},
        "annotation_sources": json.dumps(train["images_by_annotation"]),
        "train_objects": json.dumps(train["objects"]), "device": device, "hardware": hardware(),
        "bootstrap_seed": (info.get("bootstrap") or {}).get("seed", "none"),
        "eval_labels": "pseudo (unreviewed)" if info.get("pseudo_eval") else "reviewed",
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    }


def log_epoch(trainer):
    """Curves of each finished epoch as epoch/..., apart from the final metrics of best.pt."""
    if getattr(trainer, "curves_complete", False):  # Ultralytics calls this again for the final best.pt check
        return
    trainer.curves_complete = bool(trainer.stop)
    values = {**trainer.label_loss_items(trainer.tloss, prefix="train"), **trainer.metrics, **trainer.lr}
    values = {k.replace("metrics/", "val/").replace("(B)", ""): float(v) for k, v in values.items()}
    mlflow.log_metrics({f"epoch/{k}": v for k, v in values.items()}, step=trainer.epoch + 1)
    print(f"[{trainer.args.name}] epoch {trainer.epoch + 1}/{trainer.epochs}: "
          f"box {values['train/box_loss']:.3f} cls {values['train/cls_loss']:.3f} | "
          f"val mAP50 {values['val/mAP50']:.3f} mAP50-95 {values['val/mAP50-95']:.3f}", flush=True)


def finish(config, trainer, seconds):
    """Log plots and checkpoints, then score best.pt on val with the shared evaluation."""
    save_dir, best = Path(trainer.save_dir), Path(trainer.best)
    for name in PLOTS:
        if (save_dir / name).exists():
            mlflow.log_artifact(str(save_dir / name), "plots")
    for path in (best, Path(trainer.last)):
        mlflow.log_artifact(str(path), "weights")
    report = evaluate(config, best, "val", output=save_dir / "evaluation")
    mlflow.log_artifacts(str(save_dir / "evaluation"), "evaluation")
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    fitness = trainer.read_results_csv()["metrics/mAP50-95(B)"]
    # Ultralytics' own validation, for comparison with experiments A-C (see evaluate.py for the difference).
    built_in = {f"ultralytics/{k.replace('metrics/', '').replace('(B)', '')}": float(v)
                for k, v in trainer.metrics.items() if k.startswith("metrics/")}
    mlflow.log_metrics({**flat_metrics(report), **built_in, "train_time_s": seconds, "epochs_trained": len(fitness),
                        "best_epoch": max(range(len(fitness)), key=fitness.__getitem__) + 1,
                        "model_size_mb": best.stat().st_size / 1e6,
                        "parameters": sum(p.numel() for p in checkpoint["model"].parameters())})
    return report


def check_resumable(folder, data_yaml):
    """Ultralytics silently starts a new training from a finished checkpoint, so refuse it here."""
    last = folder / "weights/last.pt"
    if not last.exists():
        raise FileNotFoundError(f"{cfg.relative(last)} is missing: no epoch was finished, start a new run")
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
        raise ValueError(f"{cfg.relative(folder)} has finished training; there is nothing to resume")
    arguments = checkpoint["train_args"]
    if Path(arguments["data"]) != data_yaml or Path(arguments["project"]) / arguments["name"] != folder:
        raise ValueError(f"{cfg.relative(folder)} was moved, or its dataset was; start a new run instead")


def run(config, resume=None):
    """Train (or resume) one model. Returns the MLflow run id, the run folder and the val report."""
    if {"split", "data", "cfg"} & set(config["train"]):  # train.split=test would pick best.pt on the test images
        raise ValueError("train.split, train.data and train.cfg are not allowed: best.pt is always chosen on val")
    settings.update({"mlflow": False})  # this module logs; the built-in callback would open a second run
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    experiment = mlflow.set_experiment(config["mlflow"]["experiment"])
    data_yaml, info = build(config["data"])

    if resume:
        state = json.loads((resume / "mlflow_run.json").read_text())
        if state["dataset_version"] != info["dataset_version"]:
            raise ValueError("The dataset changed since this training started; start a new run instead")
        check_resumable(resume, data_yaml)
        save_dir, active = resume, {"run_id": state["run_id"]}
    else:
        # The explicit id matters: if two trainings create the experiment at the same moment, MLflow
        # does not activate it for one of them and its run would end up in "Default".
        save_dir = RUNS / config["name"]
        active = {"run_name": config["name"], "experiment_id": experiment.experiment_id}
        if save_dir.exists():
            raise FileExistsError(f"{cfg.relative(save_dir)} exists: choose another name, --resume it or remove it")

    with mlflow.start_run(**active) as tracked:
        if resume:
            mlflow.set_tag("resumed", "true")
            model, arguments = YOLO(str(resume / "weights/last.pt")), {"resume": True}
        else:
            device = str(config.get("device") or default_device())
            weights = cfg.resolve(config["model"]["weights"])
            mlflow.set_tags({"git_commit": git_commit(), "git_dirty": str(dirty()).lower(),
                             "dataset": config["data"]["name"], "purpose": config.get("purpose", "candidate"),
                             **{k: str(v) for k, v in (config.get("tags") or {}).items()}})
            mlflow.log_params(parameters(config, info, weights, device))
            mlflow.log_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), "config.yaml")
            for path in (data_yaml, data_yaml.with_name("dataset_info.json"), cfg.resolve(info["split_file"])):
                mlflow.log_artifact(str(path), "dataset")
            save_dir.mkdir(parents=True)
            (save_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
            (save_dir / "mlflow_run.json").write_text(json.dumps(
                {"run_id": tracked.info.run_id, "dataset_version": info["dataset_version"]}))
            model = start_model(config)
            arguments = {**config["train"], "data": str(data_yaml), "device": device, "project": str(save_dir.parent),
                         "name": save_dir.name, "exist_ok": True, "plots": True, "verbose": False}

            def log_arguments(trainer):  # what Ultralytics really uses, defaults and augmentation included
                skip = {"data", "device", "project", "name", "save_dir", "exist_ok", "verbose", "model", "mode", "task"}
                mlflow.log_params({k: str(v)[:500] for k, v in vars(trainer.args).items() if k not in skip})

            model.add_callback("on_train_start", log_arguments)
        model.add_callback("on_fit_epoch_end", log_epoch)
        start = perf_counter()
        model.train(**arguments)
        report = finish(config, model.trainer, perf_counter() - start)
    return {"run_id": tracked.info.run_id, "save_dir": save_dir, "report": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--resume", help="run folder of an interrupted training")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    if args.resume:
        if args.set:
            parser.error("--resume continues with the saved config; --set is not possible")
        folder = cfg.resolve(args.resume)
        result = run(cfg.load(folder / "config.yaml"), resume=folder)
    else:
        result = run(cfg.load(args.config, args.set))
    metrics = result["report"]["metrics"]
    print(f"MLflow run {result['run_id']}: val mAP50 {metrics['mAP50']:.3f}, mAP50-95 {metrics['mAP50-95']:.3f}, "
          f"{cfg.relative(result['save_dir'])}")


if __name__ == "__main__":
    main()
