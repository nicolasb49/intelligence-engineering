"""Main object detector: dataset build, audit, training, evaluation and inference.

    python -m src.detector.data      build and check the dataset of a config
    python -m src.detector.audit     integrity, duplicates, class distribution, split similarity
    python -m src.detector.train     train or resume, tracked in MLflow
    python -m src.detector.evaluate  score any checkpoint on val or test
    python -m src.detector.infer     run the selected model on images

Everything that may change between runs is in configs/detector/*.yaml.
"""
import os

# Ultralytics installs missing packages while running, e.g. pi-heif when an upload is not an image.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
