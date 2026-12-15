"""Train models and track them in MLflow, the same way for every experiment.

    runs = train.run_all(cfg, data)       # one run per dataset (bootstrap!) and seed

Each run gets the same tags (group, variant, experiment, seed, dataset_version, git state,
config hash), all Ultralytics training arguments as params (augmentation included, read back
from the trainer, so nothing is missing), per-epoch curves, final val metrics, plots, the
dataset files, config.json and best.pt/last.pt.

A run that already exists (same variant, seed, dataset_version and config hash, status
FINISHED) is reused instead of trained again, so a notebook can simply be re-run.
"""
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .config import ROOT, digest, flatten, git_state, resolve, validate
from .datasets import as_list

RUNS_DIR = ROOT / "runs/mlflow"
PLOTS = ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png",
         "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png", "labels.jpg", "args.yaml")


@dataclass
class Run:
    run_id: str
    name: str
    variant: str
    seed: int
    dataset: object      # datasets.Dataset
    weights: Path        # checkpoint used for evaluation (cfg["weights"])
    reused: bool = False

    def __repr__(self):
        return f"Run({self.name!r}, id={self.run_id[:8]}, reused={self.reused})"


def device_default():
    import torch
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def config_hash(cfg):
    """Hash of everything that changes a training result (not the evaluation settings)."""
    relevant = {k: cfg[k] for k in ("classes", "model", "train", "weights")}
    return digest(relevant)


def run_all(cfg, data, force=False, device=None):
    """Train (or reuse) one run per dataset and seed. Returns a list of Run."""
    validate(cfg)
    runs = []
    for dataset in as_list(data):
        for seed in cfg["seeds"]:
            runs.append(train_one(cfg, dataset, seed, force=force, device=device))
    return runs


def find_run(cfg, dataset, seed):
    import mlflow
    filters = [f"tags.`group` = '{cfg['group']}'", f"tags.variant = '{dataset.name}'", f"tags.seed = '{seed}'",
               f"tags.dataset_version = '{dataset.version}'", f"tags.config_hash = '{config_hash(cfg)}'",
               "attributes.status = 'FINISHED'"]
    found = mlflow.search_runs(filter_string=" and ".join(filters), order_by=["attributes.start_time DESC"],
                               max_results=1, output_format="list")
    return found[0] if found else None


def weights_of(run_id, which="best"):
    """Local path of a run's checkpoint; downloads it from MLflow if the local copy is gone."""
    import mlflow
    run = mlflow.get_run(run_id)
    local = Path(run.data.tags.get(f"weights_{which}", ""))
    if local.is_file():
        return local
    target = Path(tempfile.mkdtemp(prefix="mlflow-weights-"))
    return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=f"weights/{which}.pt",
                                                    dst_path=str(target)))


def train_one(cfg, dataset, seed, force=False, device=None):
    import mlflow
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})  # we log ourselves; Ultralytics would open a second run
    name = f"{dataset.name}-s{seed}"
    if not force:
        existing = find_run(cfg, dataset, seed)
        if existing:
            run_id = existing.info.run_id
            print(f"{name}: vorhandener Run {run_id[:8]} wird verwendet (force=True trainiert neu)")
            return Run(run_id, name, dataset.name, seed, dataset, weights_of(run_id, cfg["weights"]), True)

    device = device or device_default()
    weights = _start_weights(cfg["model"])
    train_args = {**cfg["train"], "seed": seed, "device": device}
    tags = {"group": cfg["group"], "experiment": cfg["name"], "variant": dataset.name, "seed": str(seed),
            "dataset_version": dataset.version, "eval_digest": dataset.info["eval_digest"],
            "config_hash": config_hash(cfg), "model": Path(str(cfg["model"])).name, **git_state()}

    with mlflow.start_run(run_name=name, tags=tags) as run:
        mlflow.log_params({
            "n_train_images": dataset.info["splits"]["train"]["images"],
            "n_train_unique_images": dataset.info["splits"]["train"]["unique_images"],
            "n_val_images": dataset.info["splits"].get("val", {}).get("images", 0),
            "n_test_images": dataset.info["splits"].get("test", {}).get("images", 0),
            "dataset_version": dataset.version,
            "sources": ",".join(s["name"] if isinstance(s, dict) else s for s in cfg["sources"]),
            "classes": ",".join(dataset.info["classes"]),
            "start_weights": Path(str(cfg["model"])).name,
            "weights_evaluated": cfg["weights"],
        })
        _log_json(cfg, "config.json")
        mlflow.log_artifact(str(dataset.yaml), "dataset")
        mlflow.log_artifact(str(dataset.directory / "dataset_info.json"), "dataset")

        model = YOLO(weights)
        model.add_callback("on_fit_epoch_end", _log_epoch)
        start = perf_counter()
        model.train(data=str(dataset.yaml), project=str(RUNS_DIR / cfg["group"]), name=name, exist_ok=True,
                    verbose=False, **train_args)
        train_time = perf_counter() - start
        trainer = model.trainer
        save_dir = Path(trainer.save_dir)

        # Every argument Ultralytics actually used, augmentation included.
        used = {f"yolo.{k}": v for k, v in vars(trainer.args).items()
                if k not in ("data", "project", "name", "save_dir", "exist_ok", "verbose")}
        mlflow.log_params({k: str(v)[:500] for k, v in used.items()})

        final = trainer.metrics
        metrics = {"val/precision": final["metrics/precision(B)"], "val/recall": final["metrics/recall(B)"],
                   "val/mAP50": final["metrics/mAP50(B)"], "val/mAP50-95": final["metrics/mAP50-95(B)"],
                   "train_time_s": train_time, "epochs_trained": trainer.epoch + 1}
        box, names = trainer.validator.metrics.box, trainer.validator.metrics.names
        for i, class_index in enumerate(box.ap_class_index):
            metrics[f"val/mAP50_{names[int(class_index)]}"] = float(box.ap50[i])
        mlflow.log_metrics(metrics)

        for file in PLOTS:
            if (save_dir / file).exists():
                mlflow.log_artifact(str(save_dir / file), "plots")
        best, last = Path(trainer.best), Path(trainer.last)
        for path in (best, last):
            if path.exists():
                mlflow.log_artifact(str(path), "weights")
        mlflow.set_tags({"weights_best": str(best), "weights_last": str(last)})
        print(f"{name}: fertig in {train_time:.0f} s, Run {run.info.run_id[:8]}, "
              f"val mAP50 {metrics['val/mAP50']:.3f}")
    chosen = best if cfg["weights"] == "best" else last
    return Run(run.info.run_id, name, dataset.name, seed, dataset, chosen)


def _start_weights(model):
    """A file in models/ (or any path) if it exists, otherwise an Ultralytics model name."""
    for candidate in (resolve(model), ROOT / "models" / str(model)):
        if Path(candidate).is_file():
            return str(candidate)
    return str(model)


def _log_json(value, name):
    import mlflow
    mlflow.log_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), name)


def _metric_name(key):
    return key.strip().replace("(B)", "").replace("metrics/", "val/")


def _log_epoch(trainer):
    """Per-epoch curves (losses, val metrics, learning rate) for the MLflow charts."""
    import mlflow
    if trainer.epoch >= trainer.epochs:  # Ultralytics calls this again for the final check
        return
    values = {**trainer.label_loss_items(trainer.tloss, prefix="train"), **trainer.metrics, **trainer.lr}
    mlflow.log_metrics({f"epoch/{_metric_name(k)}": float(v) for k, v in values.items()},
                       step=trainer.epoch + 1)


def flat_params(cfg):
    """The config as flat MLflow-style params (handy for a quick look in the notebook)."""
    return flatten(cfg)
