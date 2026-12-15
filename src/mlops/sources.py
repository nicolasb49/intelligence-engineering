"""Data sources: every dataset enters the experiments through this one interface.

A source turns some data on disk into a list of `Sample`s (image path, YOLO boxes with class
*names*, a group for leakage-free splitting). The rest of the pipeline only sees samples, so a new
dataset needs no new code, only a `register(...)` line, either in `catalog.py` or in a notebook:

    sources.register("dt_v2", sources.autolabel, images="data/raw/dt-v2/images",
                     teacher="models/daimler-yolov8m.pt", group="sequence")

Loaders for the common formats:
    label_studio  Label Studio JSON (full export or the slim format in data/daimler/*.json)
    yolo_folder   images/ + labels/ in YOLO format, class order from a list or data.yaml
    autolabel     unlabelled images, boxes predicted by a teacher checkpoint (cached on disk)
    kitti         KITTI label_2 files with the drive-disjoint split manifests
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

from .config import ROOT, digest, resolve

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Box:
    name: str     # class name as the source calls it (mapped to the experiment's classes later)
    cx: float     # centre and size, relative to the image (0..1), like YOLO
    cy: float
    w: float
    h: float


@dataclass
class Sample:
    image: Path               # absolute path of the image file
    boxes: list               # list[Box]; empty list = background image
    group: str                # images of one group always land in the same split
    source: str = ""          # name of the registered source
    meta: dict = field(default_factory=dict)

    @property
    def key(self):
        """Stable id used in split manifests: the image path relative to the project root."""
        try:
            return self.image.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return self.image.resolve().as_posix()


# --------------------------------------------------------------------------- registry

_REGISTRY = {}


def register(name, loader, **options):
    """Make `loader(**options)` available as source `name` (overwrites an existing entry)."""
    _REGISTRY[name] = (loader, options)
    return name


def available():
    return {name: {"loader": loader.__name__, **options} for name, (loader, options) in _REGISTRY.items()}


def load(spec):
    """Load one source. spec is a registered name or dict(name=..., **option overrides)."""
    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    name = spec.pop("name")
    if name not in _REGISTRY:
        raise KeyError(f"Unknown source {name!r}. Registered: {sorted(_REGISTRY)}")
    loader, options = _REGISTRY[name]
    samples = loader(**{**options, **spec})
    for sample in samples:
        sample.source = name
    return samples


def describe(spec):
    """Everything that identifies a source's content, for the dataset version."""
    if isinstance(spec, str):
        spec = {"name": spec}
    loader, options = _REGISTRY[spec["name"]]
    return {"loader": loader.__name__, **{k: str(v) for k, v in {**options, **spec}.items()}}


# --------------------------------------------------------------------------- grouping

def time_block(path):
    """Recording block of a Daimler image: date + 10-minute window, or 100 video frames.

    Same rule as in results/prelabeling-yolo-task.ipynb. Images of one block are nearly
    identical, so they must not be split across train/val/test.
    """
    name = Path(path).name
    snapshot = re.match(r"vlcsnap-(\d{4}-\d{2}-\d{2})-(\d{2})h(\d)", name)
    if snapshot:
        return f"{snapshot[1]} {snapshot[2]}:{snapshot[3]}0"
    frame = re.match(r"frame_(\d+)", name)
    if frame:
        return f"frame {int(frame[1]) // 100:03d}"
    return Path(path).stem


GROUPERS = {
    "time_block": time_block,
    "image": lambda path: Path(path).stem,              # every image is its own group
    "folder": lambda path: Path(path).parent.name,       # one group per sub-folder (e.g. a sequence)
}


def grouper(rule):
    """'time_block', 'image', 'folder', 're:<pattern>' (first capture group) or a function."""
    if callable(rule):
        return rule
    if rule in GROUPERS:
        return GROUPERS[rule]
    if isinstance(rule, str) and rule.startswith("re:"):
        pattern = re.compile(rule[3:])

        def by_pattern(path):
            match = pattern.search(Path(path).name)
            if not match:
                raise ValueError(f"Group pattern {rule!r} does not match {Path(path).name}")
            return match.group(1) if match.groups() else match.group(0)
        return by_pattern
    raise ValueError(f"Unknown group rule {rule!r}. Use {sorted(GROUPERS)}, 're:<pattern>' or a function")


def _images(folder):
    folder = resolve(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} does not exist (dvc pull?)")
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


# --------------------------------------------------------------------------- loaders

def label_studio(export, images, group="time_block", rename=None, use="annotations", require_images=True):
    """Label Studio rectangles. Works with a full JSON export, with an import file of
    predictions and with the slim format (filename, labels, predictions) written by
    src/daimler.slim_export / slim_database. use="predictions" reads the model proposals
    instead of the human annotations."""
    export, images, rename, group_of = resolve(export), resolve(images), rename or {}, grouper(group)
    if use not in ("annotations", "predictions"):
        raise ValueError("use must be 'annotations' or 'predictions'")
    samples = []
    for task in json.loads(export.read_text()):
        if "filename" in task and ("labels" in task or "predictions" in task) and "data" not in task:
            filename = task["filename"]                       # slim format
            results = task.get("labels", []) if use == "annotations" else task.get("predictions", [])
        else:                                                 # Label Studio export / import file
            from ..daimler import original_name
            filename = task.get("data", {}).get("filename") or original_name(task)
            if use == "predictions":
                results = [r for p in task.get("predictions", []) for r in p.get("result", [])]
            else:
                annotation = next((a for a in task.get("annotations", []) if not a.get("was_cancelled")), None)
                if annotation is None:
                    continue
                results = annotation["result"]
        path = images / filename
        if require_images and not path.exists():
            raise FileNotFoundError(f"{path} is listed in {export.name} but missing (dvc pull?)")
        boxes = []
        for result in results:
            if result.get("type") != "rectanglelabels":
                continue
            v = result["value"]
            name = v["rectanglelabels"][0]
            boxes.append(Box(rename.get(name, name), (v["x"] + v["width"] / 2) / 100,
                             (v["y"] + v["height"] / 2) / 100, v["width"] / 100, v["height"] / 100))
        samples.append(Sample(path, boxes, group_of(path)))
    return samples


def yolo_folder(images, labels=None, names=None, group="image", rename=None):
    """Images plus YOLO label files. `labels` defaults to the images path with images -> labels.
    `names` is the class list of these label files, or the path of their data.yaml."""
    rename, group_of = rename or {}, grouper(group)
    if isinstance(names, (str, Path)):
        names = yaml.safe_load(resolve(names).read_text())["names"]
        names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    if not names:
        raise ValueError("yolo_folder needs names (class list or data.yaml)")
    image_dir = resolve(images)
    label_dir = resolve(labels) if labels else Path(str(image_dir).replace("/images", "/labels"))
    samples = []
    for path in _images(image_dir):
        label_file = label_dir / path.relative_to(image_dir).with_suffix(".txt")
        boxes = []
        if label_file.exists():
            for line in label_file.read_text().split("\n"):
                if line.strip():
                    c, x, y, w, h = line.split()[:5]
                    name = names[int(c)]
                    boxes.append(Box(rename.get(name, name), float(x), float(y), float(w), float(h)))
        samples.append(Sample(path, boxes, group_of(path)))
    return samples


def autolabel(images, teacher, conf=0.5, iou=0.5, imgsz=640, group="image", rename=None,
              device=None, cache_dir="data/autolabels"):
    """Unlabelled images, labelled by a teacher checkpoint. Predictions are cached per
    (teacher file, images, settings), so a notebook re-run does not predict again."""
    rename, group_of, teacher = rename or {}, grouper(group), resolve(teacher)
    paths = _images(images)
    import hashlib
    teacher_sha = hashlib.sha256(teacher.read_bytes()).hexdigest()
    key = digest({"teacher": teacher_sha, "images": [str(p) for p in paths], "conf": conf, "iou": iou,
                  "imgsz": imgsz})
    cache = resolve(cache_dir) / f"{teacher.stem}-{key}.json"
    if cache.exists():
        predicted = json.loads(cache.read_text())
    else:
        from ultralytics import YOLO
        model, predicted = YOLO(teacher), {}
        for path in paths:
            result = model.predict(path, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
            predicted[str(path)] = [[model.names[int(c)], *map(float, box), float(s)] for c, box, s in
                                    zip(result.boxes.cls, result.boxes.xywhn, result.boxes.conf)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"teacher": str(teacher), "teacher_sha256": teacher_sha,
                                     "conf": conf, "iou": iou, "imgsz": imgsz, "boxes": predicted}))
        predicted = json.loads(cache.read_text())
    boxes_by_image = predicted["boxes"]
    return [Sample(path, [Box(rename.get(n, n), x, y, w, h) for n, x, y, w, h, _ in boxes_by_image[str(path)]
                          if w > 0 and h > 0], group_of(path),
                   meta={"teacher": teacher.name, "teacher_sha256": teacher_sha[:12]})
            for path in paths]


def kitti(splits=("train", "val", "holdout"), manifests=("kitti-cnn-split.csv", "kitti-cnn-extension.csv")):
    """KITTI reference labels for the images of the given manifests; group = drive."""
    import pandas as pd
    from .. import kitti as k

    frame = pd.concat([pd.read_csv(k.SPLITS_DIR / name, dtype=str) for name in manifests])
    frame = frame[frame.split.isin(splits)]
    samples = []
    for image_id, drive, split in zip(frame.image_id, frame.drive, frame.split):
        path = k.image_path(image_id)
        with Image.open(path) as photo:
            width, height = photo.size
        boxes = [Box(name, (l + r) / 2 / width, (t + b) / 2 / height, (r - l) / width, (b - t) / height)
                 for name, (l, t, r, b) in k.annotations(image_id, width, height)]
        samples.append(Sample(path, boxes, f"drive {drive}", meta={"kitti_split": split}))
    return samples
