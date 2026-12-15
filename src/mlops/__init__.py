"""Shared MLflow workflow for all experiments, independent of the model library.

    from src.mlops import config, sources, datasets, tracking, evaluate, compare
    from src.mlops.adapters import yolo, torchvision as tv      # optional helpers

config -> datasets.build -> (your model + your training) inside tracking.start -> evaluate -> compare
"""
from . import catalog, compare, config, datasets, evaluate, sources, tracking  # noqa: F401
