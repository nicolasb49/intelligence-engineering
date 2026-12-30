"""Build the YOLO dataset of a config from labelled sources and a split manifest.

The manifest (CSV: key,group,split) decides where an image goes. `key` is the image path relative
to the project root, `group` keeps images together that belong together, ideally a driving sequence.
A group in more than one split is an error.
Sources marked `train_only` (e.g. KITTI) are not in the manifest and only ever reach training.

    python -m src.detector.data --config configs/detector/<name>.yaml
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from .. import daimler, kitti
from ..mlflow_data import dvc_md5
from . import config as cfg
from .infer import md5

OUT = cfg.ROOT / "data/mlflow-datasets/detector"
SPLITS = ("train", "val", "test")
ANNOTATIONS = ("manual", "corrected", "reference", "pseudo")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Item:
    path: Path         # image file
    boxes: tuple       # (class name, x1, y1, x2, y2), relative to the image (0..1), unclipped
    source: str
    annotation: str    # one of ANNOTATIONS
    group: str = None  # driving sequence, for train_only sources; the manifest names it for all others

    @property
    def key(self):
        return cfg.relative(self.path)


# ---------------------------------------------------------------- sources

def label_studio(spec):
    """Slim Label Studio export (src/daimler.slim_export): filename plus rectangle labels."""
    images = cfg.resolve(spec["images"])
    items = []
    for task in json.loads(cfg.resolve(spec["export"]).read_text()):
        boxes = []
        for result in task["labels"]:
            name, (x1, y1, x2, y2) = daimler.from_label_studio(result)
            w, h = result["original_width"], result["original_height"]
            boxes.append((name, x1 / w, y1 / h, x2 / w, y2 / h))
        items.append(Item(images / task["filename"], tuple(boxes), spec["name"], spec["annotation"]))
    return items


def yolo_folder(spec):
    """images/ and labels/ in YOLO format; `names` lists the classes of these label files.

    A missing label file is an error: an image without objects needs an empty label file.
    `reviewed` names a text file with one image file name per line whose labels a person has checked;
    those images count as `corrected`, the others keep the annotation of the source.
    """
    images, labels, names = cfg.resolve(spec["images"]), cfg.resolve(spec["labels"]), spec["names"]
    reviewed = set()
    if spec.get("reviewed") and cfg.resolve(spec["reviewed"]).exists():
        reviewed = {line.strip() for line in cfg.resolve(spec["reviewed"]).read_text().splitlines() if line.strip()}
    items, missing = [], []
    for path in sorted(p for p in images.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        label = labels / path.relative_to(images).with_suffix(".txt")
        if not label.exists():
            missing.append(path.name)
            continue
        boxes = []
        for number, line in enumerate(label.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5 or not fields[0].isdigit() or int(fields[0]) >= len(names):
                raise ValueError(f"{label}:{number}: expected 'class x y w h' with class 0-{len(names) - 1}: {line!r}")
            x, y, w, h = map(float, fields[1:])
            if not all(map(math.isfinite, (x, y, w, h))):
                raise ValueError(f"{label}:{number}: {line!r} is not finite")
            boxes.append((names[int(fields[0])], x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        annotation = "corrected" if path.name in reviewed else spec["annotation"]
        items.append(Item(path, tuple(boxes), spec["name"], annotation))
    if missing:
        raise FileNotFoundError(f"{spec['name']}: {len(missing)} images without a label file, e.g. {missing[0]}")
    return items


def kitti_reference(spec):
    """KITTI training drives with their reference labels, only for train_only use."""
    from PIL import Image

    base, extension = kitti.read_splits()
    drives = {}
    for name in ("kitti-cnn-split.csv", "kitti-cnn-extension.csv"):
        with (kitti.SPLITS_DIR / name).open(newline="") as handle:
            drives.update((row["image_id"], row["drive"]) for row in csv.DictReader(handle))
    items = []
    for image_id in base["train"] + extension["train"]:
        path = kitti.image_path(image_id)
        with Image.open(path) as image:
            width, height = image.size
        # Read the raw file: kitti.annotations() keeps four classes and would drop vans, which
        # this project counts as Car. An unlabelled van would teach the model to ignore vans.
        boxes = []
        for line in (kitti.TRAINING / "label_2" / f"{image_id}.txt").read_text().splitlines():
            fields = line.split()
            x1, y1, x2, y2 = map(float, fields[4:8])
            if fields[0] != "DontCare":
                boxes.append((fields[0], x1 / width, y1 / height, x2 / width, y2 / height))
        items.append(Item(path, tuple(boxes), spec["name"], spec["annotation"], drives[image_id]))
    return items


LOADERS = {"label_studio": label_studio, "yolo_folder": yolo_folder, "kitti_reference": kitti_reference}


def sources(data):
    """The source settings with their names; a source set to null in a derived config is left out."""
    return [{"name": name, **spec} for name, spec in data["sources"].items() if spec]


def load_source(spec):
    """Load a source and apply its class mapping; classes mapped to null are dropped.

    `exclude_boxes` leaves out single wrong labels ({image, box number, class, reason}) without
    changing the shared label file.
    """
    mapping, excluded = spec.get("class_map", {}), {(e["image"], e["box"]): e for e in spec.get("exclude_boxes", ())}
    items = []
    for item in LOADERS[spec["type"]](spec):
        boxes = []
        for i, (name, *box) in enumerate(item.boxes):
            entry = excluded.pop((item.path.name, i), None)
            if entry and entry["class"] != name:
                raise ValueError(f"exclude_boxes: box {i} of {item.path.name} is {name!r}, not {entry['class']!r}")
            if not entry and mapping.get(name, name):
                boxes.append((mapping.get(name, name), *box))
        items.append(replace(item, boxes=tuple(boxes)))
    if excluded:
        raise ValueError(f"exclude_boxes without a matching label: {sorted(excluded)}")
    return items


# ---------------------------------------------------------------- split and labels

def read_manifest(path):
    with cfg.resolve(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if "subset" in rows[0]:  # format of daimler-ab-split.csv; both training subsets together are experiment B
        rows = [{"key": cfg.relative(daimler.IMAGES / row["filename"]), "group": row["time_block"],
                 "split": "val" if row["subset"] == "val" else "train"} for row in rows]
    splits_of = {}
    for row in rows:
        if row["split"] not in SPLITS:
            raise ValueError(f"{path}: unknown split {row['split']!r}")
        splits_of.setdefault(row["group"], set()).add(row["split"])
    shared = [group for group, splits in splits_of.items() if len(splits) > 1]
    if shared:
        raise ValueError(f"{path}: groups in more than one split: {shared}")
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: an image is listed twice")
    return {row["key"]: row for row in rows}


def clip(box):
    """Clip a relative box to the image; None if nothing is left."""
    name, x1, y1, x2, y2 = box
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
    return (name, x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def yolo_text(item, classes):
    rows = []
    for box in filter(None, map(clip, item.boxes)):
        name, x1, y1, x2, y2 = box
        if name not in classes:
            raise ValueError(f"{item.key}: class {name!r} is not in {classes}; add it to class_map")
        rows.append(f"{classes.index(name)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                    f"{x2 - x1:.6f} {y2 - y1:.6f}\n")
    return "".join(rows)


def bootstrap(items, spec):
    """Draw training images with replacement (bagging). spec: {seed, size}; size defaults to the number
    of distinct training images, so each sample is as large as the original training set."""
    if not isinstance(spec, dict) or type(spec.get("seed")) is not int:
        raise ValueError(f"bootstrap needs a whole-number seed, e.g. {{seed: 1}}, not {spec!r}")
    unique = sorted({item.key: item for item in items}.values(), key=lambda i: i.key)
    if len(unique) != len(items):
        raise ValueError("bootstrap and repeat cannot be combined: the sample would no longer be uniform")
    size = spec.get("size") or len(unique)
    drawn = np.random.default_rng(spec["seed"]).integers(0, len(unique), size)
    return [unique[i] for i in sorted(drawn)]


def assign(data):
    """Items per split. `repeat` lists the training images of a source several times.

    `bootstrap: {seed, size}` replaces the training images by a sample drawn with replacement.
    Validation and test are never sampled. `pseudo_eval: {allowed: true, reason: ...}` lets
    unreviewed labels into val and test; the reason is recorded with the dataset.
    """
    manifest = read_manifest(data["split"])
    pseudo_eval = data.get("pseudo_eval") or {}
    if pseudo_eval.get("allowed") and not pseudo_eval.get("reason"):
        raise ValueError("pseudo_eval.allowed needs a reason")
    parts, seen = {split: [] for split in SPLITS}, set()
    for spec in sources(data):
        if spec["annotation"] not in ANNOTATIONS:  # a typo would get past the check for pseudo-labels
            raise ValueError(f"{spec['name']}: annotation must be one of {ANNOTATIONS}, not {spec['annotation']!r}")
        repeat = spec.get("repeat", 1)
        if type(repeat) is not int or repeat < 1:
            raise ValueError(f"{spec['name']}: repeat must be a positive whole number, not {repeat!r}")
        for item in load_source(spec):
            if item.key in seen:
                raise ValueError(f"{item.key} comes from two sources")
            seen.add(item.key)
            row = manifest.get(item.key)
            if spec.get("train_only"):
                if row:
                    raise ValueError(f"{item.key} is train_only but listed in the manifest")
                split = "train"
            elif row is None:
                raise ValueError(f"{item.key} is not in {data['split']}")
            else:
                split = row["split"]
            if not item.path.exists():
                raise FileNotFoundError(f"{item.key} is missing (dvc pull?)")
            if split != "train" and item.annotation == "pseudo" and not pseudo_eval.get("allowed"):
                raise ValueError(f"{item.key}: pseudo-labels must not be used in {split} (see pseudo_eval)")
            parts[split] += [item] * (repeat if split == "train" else 1)
    absent = set(manifest) - seen
    if absent:
        raise ValueError(f"{len(absent)} manifest images have no source, e.g. {sorted(absent)[0]}")
    if data.get("bootstrap"):
        parts["train"] = bootstrap(parts["train"], data["bootstrap"])
    return parts


def build(data):
    """Write the YOLO folder (symlinked images) and return (data.yaml, info). Unchanged data is reused.

    The version covers image names, labels, split and the images themselves: by their DVC hash, or
    by their content for a source without `dvc`. `dvc status` shows local changes to DVC data.
    """
    classes = list(data["classes"])
    parts = {split: items for split, items in assign(data).items() if items}
    hashes, splits, texts = {}, {}, {}
    for split, items in parts.items():
        digest, objects = hashlib.sha256(), Counter()
        for item in sorted(items, key=lambda i: i.key):
            text = texts.setdefault(item.key, yolo_text(item, classes))
            digest.update(item.key.encode() + b"\0" + text.encode() + b"\0")
            objects.update(classes[int(row.split()[0])] for row in text.splitlines())
        hashes[split] = digest.hexdigest()
        unique = {item.key: item for item in items}
        once = Counter(classes[int(row.split()[0])] for key in unique for row in texts[key].splitlines())
        splits[split] = {
            "images": len(items), "unique_images": len(unique),
            "background_images": sum(not texts[key] for key in unique),
            "images_by_source": dict(Counter(i.source for i in unique.values())),
            "images_by_annotation": dict(Counter(i.annotation for i in unique.values())),
            "objects": {name: objects[name] for name in classes},  # per epoch, with repeated images
            "unique_objects": {name: once[name] for name in classes},
        }
    dvc = {spec["dvc"]: dvc_md5(spec["dvc"]) for spec in sources(data) if "dvc" in spec}
    for name in (spec["name"] for spec in sources(data) if "dvc" not in spec):
        images = {i.key: i.path for items in parts.values() for i in items if i.source == name}
        dvc[name] = hashlib.md5("".join(md5(images[key]) for key in sorted(images)).encode()).hexdigest()
    identity = json.dumps([classes, hashes, dvc], sort_keys=True)
    version = f"{data['name']}-{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
    info = {"dataset_version": version, "classes": classes, "split_file": data["split"],
            "split_sha256": hashlib.sha256(cfg.resolve(data["split"]).read_bytes()).hexdigest(),
            "label_sha256": hashes, "dvc_md5": dvc, "splits": splits}
    if data.get("bootstrap"):
        info["bootstrap"] = {**data["bootstrap"], "drawn": splits["train"]["images"],
                             "distinct": splits["train"]["unique_images"]}
    if (data.get("pseudo_eval") or {}).get("allowed"):
        info["pseudo_eval"] = data["pseudo_eval"]

    directory = OUT / version
    text = json.dumps(info, indent=2, ensure_ascii=False) + "\n"
    for split, items in parts.items():
        if directory.exists() and any(len(list((directory / kind / split).glob(pattern))) != len(items)
                                      for kind, pattern in (("images", "*"), ("labels", "*.txt"))):
            raise ValueError(f"{cfg.relative(directory)} is incomplete; delete this folder to build it again")
    if (directory / "dataset_info.json").exists():
        if (directory / "dataset_info.json").read_text() != text:  # e.g. images regrouped in the manifest
            (directory / "dataset_info.json").write_text(text)
    else:
        # Build beside the target and rename, so an interrupted build is never mistaken for a dataset.
        partial = OUT / f".{version}-{os.getpid()}"
        shutil.rmtree(partial, ignore_errors=True)
        same_name = Counter((i.source, i.path.stem) for i in {i.key: i for p in parts.values() for i in p}.values())
        for split, items in parts.items():
            for kind in ("images", "labels"):
                (partial / kind / split).mkdir(parents=True)
            copies = Counter()
            for item in items:
                copies[item.key] += 1
                name = item.path.stem
                if same_name[item.source, name] > 1:  # the same file name in two recording folders
                    name += "_" + hashlib.md5(item.key.encode()).hexdigest()[:8]
                stem = f"{item.source}__{name}__{copies[item.key]}"
                (partial / "images" / split / f"{stem}{item.path.suffix}").symlink_to(item.path.resolve())
                (partial / "labels" / split / f"{stem}.txt").write_text(texts[item.key])
        (partial / "data.yaml").write_text(yaml.safe_dump(
            {"path": str(directory), **{split: f"images/{split}" for split in parts}, "names": classes},
            sort_keys=False))
        (partial / "dataset_info.json").write_text(text)
        partial.rename(directory)
    return directory / "data.yaml", info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    path, info = build(cfg.load(args.config)["data"])
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(cfg.relative(path))


if __name__ == "__main__":
    main()
