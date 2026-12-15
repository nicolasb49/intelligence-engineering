"""MLflow tracking that works the same for every model and every training loop.

The model is yours: YOLO, a torchvision detector, a network you wrote yourself, scikit-learn.
tracking only makes sure every run is logged with the same structure, so compare.table can put
any two runs side by side.

    with tracking.start(EXP, data, seed=42, model="faster-rcnn-mobilenet",
                        params=dict(lr=0.005, epochs=20, backbone="mobilenet_v3")) as run:
        with run.timer("train_time_s"):
            for epoch in range(20):
                loss = train_one_epoch(...)               # your own loop
                run.log_epoch(epoch, loss=loss, lr=optimizer.param_groups[0]["lr"])
        run.log_model(model)                              # torch: state_dict + architecture text
        evaluate.detection(detector, data, run=run)       # same metrics for every model

Every run gets these tags: group, experiment, variant, seed, model, dataset_version,
eval_digest, fingerprint, git_commit, git_branch, git_dirty. `fingerprint` is a hash of model
name, params and classes: tracking.find(...) uses it to reuse a finished run instead of
training it again.
"""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from .config import active_experiment, classes, digest, flatten, git_state

MAX_PARAM_LENGTH = 500


def _client():
    from mlflow.tracking import MlflowClient
    return MlflowClient()


def _experiment_id():
    import mlflow
    experiment = mlflow.get_experiment_by_name(active_experiment())
    if experiment is None:
        return mlflow.create_experiment(active_experiment())
    return experiment.experiment_id


def fingerprint(cfg, model, params):
    return digest({"model": model, "params": params or {}, "classes": list(classes(cfg)),
                   "cfg_params": cfg.get("params", {})})


class TrackedRun:
    """One MLflow run. All log methods work inside and outside the `with` block."""

    def __init__(self, run_id, dataset=None):
        self.run_id, self.dataset = run_id, dataset
        self._active = None

    # ------------------------------------------------------------ properties
    @property
    def info(self):
        return _client().get_run(self.run_id)

    @property
    def tags(self):
        return self.info.data.tags

    @property
    def name(self):
        return self.tags.get("mlflow.runName", self.run_id[:8])

    @property
    def variant(self):
        return self.tags.get("variant")

    @property
    def metrics(self):
        return self.info.data.metrics

    def __repr__(self):
        return f"TrackedRun({self.name!r}, id={self.run_id[:8]}, status={self.info.info.status})"

    # ------------------------------------------------------------ lifecycle
    def __enter__(self):
        import mlflow
        self._active = mlflow.start_run(run_id=self.run_id)   # so plain mlflow.log_* calls land here too
        self._start = perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback):
        import mlflow
        self.log_metrics(run_time_s=perf_counter() - self._start)
        mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        self._active = None
        return False

    def finish(self, status="FINISHED"):
        """End a run that was used without a `with` block (only FINISHED runs are reused/compared)."""
        _client().set_terminated(self.run_id, status)

    # ------------------------------------------------------------ logging
    def log_params(self, params=None, prefix="", **more):
        client = _client()
        logged = self.info.data.params
        for key, value in flatten({**(params or {}), **more}).items():
            key, value = f"{prefix}{key}", str(value)[:MAX_PARAM_LENGTH]
            if key in logged:
                if logged[key] != value:
                    raise ValueError(f"param {key!r} already logged as {logged[key]!r}, now {value!r}")
                continue
            client.log_param(self.run_id, key, value)

    def log_metrics(self, metrics=None, step=None, **more):
        from mlflow.entities import Metric
        import time
        now = int(time.time() * 1000)
        values = [Metric(key, float(value), now, step or 0) for key, value in {**(metrics or {}), **more}.items()
                  if value is not None]
        for start in range(0, len(values), 500):
            _client().log_batch(self.run_id, metrics=values[start:start + 500])

    def log_epoch(self, epoch, metrics=None, **more):
        """Per-epoch values, shown as curves in MLflow (prefix epoch/)."""
        self.log_metrics({f"epoch/{k}": v for k, v in {**(metrics or {}), **more}.items()}, step=int(epoch))

    def set_tags(self, tags=None, **more):
        for key, value in {**(tags or {}), **more}.items():
            _client().set_tag(self.run_id, key, str(value))

    def log_artifact(self, path, folder=None):
        _client().log_artifact(self.run_id, str(path), folder)

    def log_text(self, text, name):
        _client().log_text(self.run_id, text, name)

    def log_dict(self, value, name):
        self.log_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), name)

    def log_figure(self, figure, name):
        _client().log_figure(self.run_id, figure, name)

    def log_model(self, model, name="model"):
        """Store a model: torch.nn.Module (state_dict + architecture + parameter count),
        a checkpoint file path, or any picklable object (joblib)."""
        folder = Path(tempfile.mkdtemp(prefix="mlflow-model-"))
        if isinstance(model, (str, Path)):
            self.log_artifact(model, name)
            self.set_tags({f"{name}_file": Path(model).name, f"{name}_local_path": str(Path(model).resolve())})
            return
        try:
            import torch
            if isinstance(model, torch.nn.Module):
                torch.save(model.state_dict(), folder / f"{name}.pt")
                (folder / f"{name}_architecture.txt").write_text(repr(model))
                n_params = sum(p.numel() for p in model.parameters())
                self.log_artifact(folder / f"{name}.pt", name)
                self.log_artifact(folder / f"{name}_architecture.txt", name)
                self.log_metrics({f"{name}/parameters": n_params,
                                  f"{name}/size_mb": (folder / f"{name}.pt").stat().st_size / 2 ** 20})
                self.set_tags({f"{name}_file": f"{name}.pt", f"{name}_class": type(model).__name__})
                return
        except ImportError:
            pass
        import joblib
        joblib.dump(model, folder / f"{name}.joblib")
        self.log_artifact(folder / f"{name}.joblib", name)
        self.set_tags({f"{name}_file": f"{name}.joblib", f"{name}_class": type(model).__name__})

    def artifact(self, path):
        """Local path of an artifact of this run (downloaded if needed), e.g. 'model/best.pt'."""
        import mlflow
        local = self.tags.get(f"{Path(path).parent.as_posix()}_local_path")
        if local and Path(local).is_file() and Path(local).name == Path(path).name:
            return Path(local)
        target = tempfile.mkdtemp(prefix="mlflow-artifact-")
        return Path(mlflow.artifacts.download_artifacts(run_id=self.run_id, artifact_path=str(path), dst_path=target))

    def load_state_dict(self, name="model"):
        """The state_dict saved with log_model(torch module): model.load_state_dict(run.load_state_dict())."""
        import torch
        return torch.load(self.artifact(f"{name}/{name}.pt"), map_location="cpu")

    @contextmanager
    def timer(self, metric="train_time_s"):
        """with run.timer("train_time_s"): ... logs the duration in seconds."""
        start = perf_counter()
        yield
        self.log_metrics({metric: perf_counter() - start})


def variant_of(cfg, dataset=None):
    """Variant = experiment name; bootstrap datasets add their suffix (-bag0, -full)."""
    if dataset is not None and dataset.info.get("bootstrap"):
        return cfg["name"] + dataset.name[len(dataset.info["experiment"]):]
    return cfg["name"]


def start(cfg, dataset, seed=None, model=None, params=None, variant=None, run_name=None, tags=None,
          trained_on_dataset=True):
    """Create a new run with the standard tags and params. Use it as a context manager.

    cfg      experiment config (group, name, ...)
    dataset  datasets.Dataset the model is trained on (logs its version and sizes)
    seed     random seed of this run (several seeds per variant are averaged in compare)
    model    short model name, e.g. "yolov8n", "faster-rcnn-mobilenet", "my-cnn-v2"
    params   hyperparameters of the model/training, logged as params (nested dicts are flattened)
    variant  defaults to cfg["name"] (plus -bag0 ... for bootstrap datasets)
    trained_on_dataset  False for runs that only evaluate on `dataset` (ensembles, pretrained
             models): then only the val/test identity is logged, not the training data
    """
    variant = variant or variant_of(cfg, dataset)
    run_name = run_name or (f"{variant}-s{seed}" if seed is not None else variant)
    all_tags = {"group": cfg["group"], "experiment": cfg["name"], "variant": variant,
                "seed": str(seed) if seed is not None else "", "model": model or "",
                "fingerprint": fingerprint(cfg, model, params), **git_state(), **(tags or {})}
    if dataset is not None:
        all_tags["eval_digest"] = dataset.eval_digest
        if trained_on_dataset:
            all_tags["dataset_version"] = dataset.version
    run = _client().create_run(_experiment_id(), run_name=run_name, tags=all_tags)
    tracked = TrackedRun(run.info.run_id, dataset)
    base_params = {"model": model, "seed": seed}
    if dataset is not None:
        splits = dataset.info["splits"]
        base_params.update({"classes": ",".join(dataset.classes),
                            **{f"n_{s}_images": splits[s]["images"] for s in ("val", "test") if s in splits}})
        if trained_on_dataset:
            base_params.update({
                "dataset_version": dataset.version, "n_train_images": splits.get("train", {}).get("images"),
                "sources": ",".join(s if isinstance(s, str) else s["name"] for s in cfg["sources"]),
                "train_sources": ",".join(cfg["train_sources"]) if cfg.get("train_sources") else "all",
            })
            if "bootstrap" in dataset.info:
                base_params["bootstrap"] = json.dumps(dataset.info["bootstrap"])
    tracked.log_params({k: v for k, v in base_params.items() if v is not None})
    tracked.log_params(cfg.get("params", {}), prefix="cfg.")
    tracked.log_params(params or {}, prefix="hp.")
    tracked.log_dict(cfg, "config.json")
    if dataset is not None and trained_on_dataset:
        tracked.log_dict(dataset.info, "dataset/dataset_info.json")
    return tracked


def find(cfg, dataset, seed=None, model=None, params=None, variant=None):
    """The newest FINISHED run with the same variant, seed, data and fingerprint, or None."""
    import mlflow
    variant = variant or variant_of(cfg, dataset)
    filters = [f"tags.`group` = '{cfg['group']}'", f"tags.variant = '{variant}'",
               f"tags.seed = '{seed if seed is not None else ''}'",
               f"tags.fingerprint = '{fingerprint(cfg, model, params)}'", "attributes.status = 'FINISHED'"]
    if dataset is not None:
        filters.append(f"tags.dataset_version = '{dataset.version}'")
    found = mlflow.search_runs(experiment_names=[active_experiment()], filter_string=" and ".join(filters),
                               order_by=["attributes.start_time DESC"], max_results=1, output_format="list")
    return TrackedRun(found[0].info.run_id, dataset) if found else None


def get(run_id, dataset=None):
    return TrackedRun(run_id, dataset)
