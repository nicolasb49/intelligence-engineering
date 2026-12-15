"""Experiment configuration: one shared base, each experiment only states what differs.

The configuration describes the *experiment* (which data, which split, which seeds), not the
model: the model is built and configured in the notebook, with whatever library. Settings that
should be tracked go into `params` (or are passed to tracking.start). A configuration is a
plain dict:

    BASE = config.base(group="w4-autolabel", classes="daimler", split="data/splits/daimler.csv")
    A = config.extend(BASE, name="A-baseline", sources=["daimler_manual"])
    C = config.extend(BASE, name="C-augmentation", sources=["daimler_manual", "daimler_corrected"])

`extend` merges nested dicts (params, evaluate, ...) key by key; lists are replaced as a whole.
"""
import copy
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TRACKING_URI = "http://127.0.0.1:5000"  # localhost:5000 hits the macOS AirPlay receiver
EXPERIMENT = "adas-objekterkennung"

DEFAULTS = {
    "group": None,          # experiments that are compared with each other share a group
    "name": None,           # name of this experiment (variant) inside the group
    "classes": None,        # tuple of class names or a preset name, see CLASS_PRESETS
    "sources": [],          # data sources from src/mlops/catalog.py (name or dict with options)
    "train_sources": None,  # sources allowed in train (None: all). E.g. train on hand labels only
                            # but evaluate on the same val/test images as the other variants
    "eval_sources": None,   # sources allowed in val/test (None: all). Keeps auto-labels out of eval
    "split": None,          # CSV manifest key,group,split (see datasets.make_split)
    "unlisted": "error",    # images missing from the manifest: "error", "train" or "skip"
    "bootstrap": None,      # dict(n=3, size=None, seed=0, baseline=True) for bagging
    "seeds": [42],
    "params": {},           # free-form settings of the experiment, logged as params
    "evaluate": dict(splits=["val", "test"], pr_conf=0.25, pr_iou=0.5, warmup=5),
}

CLASS_PRESETS = {
    "daimler": ("Car", "truck", "bus", "pedestrian", "cyclist", "motorcycle"),
    "kitti": ("Car", "Truck", "Cyclist", "Pedestrian"),
}


def merge(base, overrides):
    """Deep merge: dicts are merged key by key, everything else is replaced."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _check(keys):
    unknown = set(keys) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}. Allowed: {sorted(DEFAULTS)}. "
                       "Free-form settings go into params=dict(...)")


def base(**overrides):
    """The shared configuration of a group of experiments."""
    _check(overrides)
    return merge(DEFAULTS, overrides)


def extend(cfg, **overrides):
    """A copy of cfg with overrides, e.g. one experiment derived from the group's base."""
    _check(overrides)
    return merge(cfg, overrides)


def classes(cfg):
    value = cfg["classes"]
    if value is None:
        raise ValueError("cfg['classes'] is not set")
    return tuple(CLASS_PRESETS.get(value, value)) if isinstance(value, str) else tuple(value)


def validate(cfg):
    for key in ("group", "name", "classes", "split"):
        if not cfg.get(key):
            raise ValueError(f"cfg[{key!r}] is required")
    if not cfg["sources"]:
        raise ValueError("cfg['sources'] is empty")
    return cfg


def flatten(value, prefix=""):
    """{'opt': {'lr': 0.01}} -> {'opt.lr': 0.01}, for MLflow params."""
    if isinstance(value, dict):
        out = {}
        for key, inner in value.items():
            out.update(flatten(inner, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: value}


def digest(value, length=12):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:length]


def resolve(path):
    """Paths in a config are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


_active = {"experiment": EXPERIMENT}


def connect(uri=TRACKING_URI, experiment=EXPERIMENT):
    """Point MLflow at the tracking server and choose the MLflow experiment."""
    import mlflow

    try:  # Ultralytics would otherwise open its own MLflow runs next to ours
        from ultralytics import settings
        settings.update({"mlflow": False})
    except ImportError:
        pass
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    _active["experiment"] = experiment
    return mlflow.get_experiment_by_name(experiment)


def active_experiment():
    """The MLflow experiment chosen in connect() (tracking and compare use it)."""
    return _active["experiment"]


def git_state():
    """Commit and whether the working tree has uncommitted changes (common in notebooks)."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"), "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": str(bool(run("status", "--porcelain", "--untracked-files=no"))).lower()}
