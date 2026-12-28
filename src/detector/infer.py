"""Inference with the selected main model; the interface for backend, frontend and AutoML.

    from src.detector.infer import ObjectDetector

    detector = ObjectDetector()               # model described in models/adas-detector.json
    result = detector.predict("image.jpg")    # path, bytes, PIL image or RGB array
    result["detections"][0]
    # {"class_id": 0, "class_name": "Car", "confidence": 0.91,
    #  "box": {"x1": 12.0, "y1": 40.5, "x2": 88.1, "y2": 97.3}}      pixels of the input image

To use another model pass weights=..., set ADAS_MODEL_WEIGHTS, or select it with
`python -m src.detector.select`. Any Ultralytics detection checkpoint works.

    python -m src.detector.infer image.jpg --conf 0.3 --save out.jpg
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import config as cfg

CARD = cfg.ROOT / "models/adas-detector.json"
# Class names of COCO and KITTI checkpoints -> project classes. A COCO bicycle box is only the bicycle,
# a cyclist here is rider and bicycle, so COCO models score too low on cyclist.
CLASS_NAMES = {"car": "Car", "person": "pedestrian", "bicycle": "cyclist",
               "Truck": "truck", "Pedestrian": "pedestrian", "Cyclist": "cyclist"}
FORMATS = ("JPEG", "PNG", "WEBP", "BMP")
MAX_PIXELS = 50_000_000


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def default_device():
    import torch

    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_image(source):
    """RGB PIL image from a path, encoded bytes, a PIL image or an RGB array (H x W x 3, uint8).

    Raises ValueError for anything that is not a usable image, so a backend can answer with 4xx.
    """
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3 or not source.size:
            raise ValueError(f"Expected a non-empty H x W x 3 uint8 array, got {source.shape} {source.dtype}")
        source = Image.fromarray(source)
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        image = source if isinstance(source, Image.Image) else Image.open(source, formats=FORMATS)
        if not 0 < image.width * image.height <= MAX_PIXELS:  # known before the pixels are decoded
            raise ValueError(f"Image size {image.width} x {image.height} is not supported")
        return ImageOps.exif_transpose(image).convert("RGB")
    except FileNotFoundError:
        raise
    except (OSError, SyntaxError, ModuleNotFoundError, Image.DecompressionBombError) as error:
        # ModuleNotFoundError: Ultralytics replaces Image.open and asks for pi-heif if no format fits
        raise ValueError(f"Not a readable image ({', '.join(FORMATS)})") from error


class ObjectDetector:
    """Loads a checkpoint once and answers predict() calls, also from several threads."""

    def __init__(self, weights=None, conf=None, iou=None, imgsz=None, device=None):
        from ultralytics import YOLO

        card = json.loads(CARD.read_text()) if CARD.exists() else {}
        chosen = weights or os.environ.get("ADAS_MODEL_WEIGHTS")
        self.weights = cfg.resolve(chosen or card.get("weights", "models/adas-detector.pt"))
        if not self.weights.exists():
            raise FileNotFoundError(f"{cfg.relative(self.weights)} is missing. docs/detector/README.md explains "
                                    "how to get or retrain the model; ADAS_MODEL_WEIGHTS selects another file.")
        if not chosen and card and md5(self.weights) != card["md5"]:
            raise ValueError(f"{cfg.relative(self.weights)} is not the checkpoint described in {cfg.relative(CARD)}")
        defaults = {} if chosen else card
        self.conf = conf if conf is not None else defaults.get("conf", 0.25)
        self.iou = iou if iou is not None else defaults.get("iou", 0.7)
        self.model = YOLO(str(self.weights))
        self.imgsz = imgsz or defaults.get("imgsz") or (self.model.ckpt or {}).get("train_args", {}).get("imgsz", 640)
        self.device = device or default_device()
        self.version = self.weights.stem if chosen else card.get("version", self.weights.stem)
        # The same names for every checkpoint, so that statistics per class stay comparable.
        self.class_names = {int(i): CLASS_NAMES.get(name, name) for i, name in self.model.names.items()}
        self._lock = Lock()  # an Ultralytics predictor keeps state between calls

    def predict(self, source, conf=None, iou=None):
        """Detect objects in one image. conf and iou override the defaults for this call."""
        image = load_image(source)
        pixels = np.asarray(image)[..., ::-1].copy()  # Ultralytics expects BGR arrays
        with self._lock:
            start = perf_counter()
            boxes = self.model.predict(pixels, conf=self.conf if conf is None else conf,
                                       iou=self.iou if iou is None else iou, imgsz=self.imgsz,
                                       device=self.device, verbose=False)[0].boxes.cpu()
            elapsed = (perf_counter() - start) * 1000
        return {
            "model": self.version,
            "image": {"width": image.width, "height": image.height},
            "inference_ms": round(elapsed, 2),
            "detections": [
                {"class_id": int(c), "class_name": self.class_names[int(c)], "confidence": round(float(s), 4),
                 "box": dict(zip(("x1", "y1", "x2", "y2"), (round(float(v), 2) for v in b)))}
                for c, s, b in zip(boxes.cls, boxes.conf, boxes.xyxy)],
        }


def draw(source, result):
    """The input image with boxes, class names and scores."""
    image = load_image(source)
    pen = ImageDraw.Draw(image)
    colors = ("#3ce7ff", "#ffae32", "#ee8cff", "#aaff4e", "#ffe14e", "#ff6b6b")
    for found in result["detections"]:
        color, box = colors[found["class_id"] % len(colors)], found["box"]
        pen.rectangle((box["x1"], box["y1"], box["x2"], box["y2"]), outline=color, width=2)
        pen.text((box["x1"] + 2, max(box["y1"] - 11, 0)), f"{found['class_name']} {found['confidence']:.2f}", fill=color)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device")
    parser.add_argument("--save", type=Path, help="write the annotated image (one input image only)")
    args = parser.parse_args()
    if args.save and len(args.images) > 1:
        parser.error("--save works with one image")
    detector = ObjectDetector(args.weights, args.conf, args.iou, args.imgsz, args.device)
    for path in args.images:
        result = detector.predict(path)
        print(json.dumps({"file": str(path), **result}, indent=2))
        if args.save:
            draw(path, result).save(args.save)


if __name__ == "__main__":
    main()
