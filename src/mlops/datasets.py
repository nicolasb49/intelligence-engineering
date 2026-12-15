"""Datasets for experiments: built from registered sources, independent of any model library.

    data = datasets.build(cfg)            # one Dataset, or a list with bootstrap samples
    datasets.summary(data)

A Dataset keeps its samples in memory, split into train/val/test, and hands them out in the
format a model needs:

    data.samples("train")                 # list of Sample (image path + boxes with class names)
    data.targets(sample)                  # boxes (xyxy pixels) and class indices, numpy
    data.torch("train", label_offset=1)   # torch Dataset for torchvision-style detectors
    data.to_yolo()                        # YOLO folder + data.yaml (written once per version)

What build() guarantees, whatever the sources and the model are:
- every image is in exactly one split and every group (time block, drive, sequence) too,
  so near-identical frames cannot leak from training into val/test;
- val/test come from the fixed split manifest, so all variants of a group are measured on the
  same images (check_same_eval compares the label content);
- boxes of classes the experiment does not use are dropped and counted;
- dataset_version is a hash of the actual label content, not of a name.
"""
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import catalog  # noqa: F401  (registers the project's sources)
from .config import ROOT, classes, digest, resolve, validate
from .sources import describe, load

OUT = ROOT / "data/mlflow-datasets"
SPLITS = ("train", "val", "test")


@dataclass
class Dataset:
    name: str                  # variant name, becomes the MLflow tag "variant"
    group: str
    classes: tuple
    parts: dict                # split -> list[Sample]; train may contain repeats (bootstrap)
    info: dict = field(default_factory=dict)

    @property
    def version(self):
        return self.info["dataset_version"]

    @property
    def eval_digest(self):
        return self.info["eval_digest"]

    def samples(self, split):
        return self.parts.get(split, [])

    def targets(self, sample):
        """Boxes as xyxy pixels (float32, shape N x 4) and class indices (int64) of one sample."""
        import numpy as np
        from PIL import Image

        with Image.open(sample.image) as image:
            width, height = image.size
        rows = [(self.classes.index(b.name), b) for b in sample.boxes if b.name in self.classes]
        boxes = np.array([[(b.cx - b.w / 2) * width, (b.cy - b.h / 2) * height,
                           (b.cx + b.w / 2) * width, (b.cy + b.h / 2) * height] for _, b in rows],
                         dtype=np.float32).reshape(-1, 4)
        return boxes, np.array([c for c, _ in rows], dtype=np.int64)

    def torch(self, split, transform=None, label_offset=1):
        """A torch Dataset yielding (image tensor CxHxW in 0..1, {"boxes", "labels"}).
        label_offset=1 leaves 0 for the background class, as torchvision detectors expect."""
        return TorchDetection(self, split, transform, label_offset)

    def to_yolo(self, out=OUT, force=False):
        """Write the dataset as YOLO folders (symlinked images) and return data.yaml."""
        directory = Path(out) / self.group / self.name
        marker = directory / "dataset_info.json"
        if not force and marker.exists() and json.loads(marker.read_text()).get("dataset_version") == self.version:
            return directory / "data.yaml"
        if directory.exists():
            shutil.rmtree(directory)
        for split, samples in self.parts.items():
            if not samples:
                continue
            (directory / "images" / split).mkdir(parents=True)
            (directory / "labels" / split).mkdir(parents=True)
            for stem, sample, text in _yolo_rows(samples, self.classes):
                (directory / "images" / split / f"{stem}{sample.image.suffix}").symlink_to(sample.image.resolve())
                (directory / "labels" / split / f"{stem}.txt").write_text(text)
        import yaml
        config = {"path": str(directory), "train": "images/train", "val": "images/val", "names": list(self.classes)}
        if self.parts.get("test"):
            config["test"] = "images/test"
        (directory / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        marker.write_text(json.dumps(self.info, indent=2, ensure_ascii=False) + "\n")
        return directory / "data.yaml"

    def __repr__(self):
        counts = ", ".join(f"{s} {len(p)}" for s, p in self.parts.items() if p)
        return f"Dataset({self.name!r}, {counts}, version={self.version})"


class TorchDetection:
    """Minimal torch-style dataset (works with torch.utils.data.DataLoader)."""

    def __init__(self, dataset, split, transform=None, label_offset=1):
        self.dataset, self.samples = dataset, dataset.samples(split)
        self.transform, self.label_offset = transform, label_offset

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        sample = self.samples[index]
        boxes, labels = self.dataset.targets(sample)
        image = Image.open(sample.image).convert("RGB")
        target = {"boxes": torch.as_tensor(boxes), "labels": torch.as_tensor(labels) + self.label_offset}
        if self.transform:
            image, target = self.transform(image, target)
        if not torch.is_tensor(image):
            image = pil_to_tensor(image).float() / 255
        return image, target

    @staticmethod
    def collate(batch):
        return tuple(zip(*batch))


def _yolo_rows(samples, names):
    used = Counter()
    for sample in sorted(samples, key=lambda s: s.key):
        used[sample.key] += 1
        stem = sample.key.replace("/", "__").rsplit(".", 1)[0]
        if used[sample.key] > 1:                       # bootstrap duplicates need own file names
            stem += f"__dup{used[sample.key] - 1}"
        text = "".join(f"{names.index(b.name)} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n"
                       for b in sample.boxes if b.name in names)
        yield stem, sample, text


# --------------------------------------------------------------------------- loading

def collect(source_specs):
    """All samples of the given sources; an image may only come from one source."""
    samples, origin = [], {}
    for spec in source_specs:
        for sample in load(spec):
            if sample.key in origin:
                raise ValueError(f"{sample.key} comes from both {origin[sample.key]!r} and {sample.source!r}")
            origin[sample.key] = sample.source
            samples.append(sample)
    return samples


# --------------------------------------------------------------------------- split manifests

def make_split(sources, path, val=0.15, test=0.15, seed=0, overwrite=False):
    """Write a split manifest (CSV: key, group, split) for the images of `sources`.

    Whole groups are assigned: groups are shuffled with `seed`, then test and val are filled
    until they hold the requested share of images. The manifest is meant to be created once,
    committed and then reused by every experiment of a group. Images that come later (new
    sources) are added with extend_split, without moving the existing ones.
    """
    path = resolve(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Use extend_split for new images or overwrite=True")
    samples = collect(sources)
    rows = _assign_groups(samples, val, test, seed)
    _write_manifest(path, rows)
    return split_table(path)


def extend_split(sources, path, val=0.15, test=0.15, seed=0):
    """Add images that are not yet in the manifest. Groups that already have a split keep it;
    new groups are distributed like in make_split. Existing rows never change."""
    path = resolve(path)
    existing = _read_manifest(path)
    group_split = {row["group"]: row["split"] for row in existing.values()}
    new = [s for s in collect(sources) if s.key not in existing]
    rows = dict(existing)
    unseen = [s for s in new if s.group not in group_split]
    for sample in new:
        if sample.group in group_split:
            rows[sample.key] = {"key": sample.key, "group": sample.group, "split": group_split[sample.group]}
    rows.update(_assign_groups(unseen, val, test, seed))
    _write_manifest(path, rows)
    print(f"{len(new)} neue Bilder ergänzt ({len(unseen)} davon in neuen Gruppen)")
    return split_table(path)


def split_table(path):
    import pandas as pd
    frame = pd.DataFrame(_read_manifest(resolve(path)).values())
    return frame.groupby("split").agg(images=("key", "size"), groups=("group", "nunique")).reindex(SPLITS)


def _assign_groups(samples, val, test, seed):
    sizes = Counter(s.group for s in samples)
    groups = sorted(sizes)
    random.Random(seed).shuffle(groups)
    total, targets = sum(sizes.values()), {"test": test, "val": val}
    filled, split_of = Counter(), {}
    for group in groups:
        split = next((s for s, share in targets.items() if filled[s] < share * total), "train")
        split_of[group] = split
        filled[split] += sizes[group]
    return {s.key: {"key": s.key, "group": s.group, "split": split_of[s.group]} for s in samples}


def _write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "group", "split"])
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: (r["split"], r["group"], r["key"])))


def _read_manifest(path):
    with resolve(path).open(newline="") as handle:
        rows = {row["key"]: row for row in csv.DictReader(handle)}
    bad = {row["split"] for row in rows.values()} - set(SPLITS)
    if bad:
        raise ValueError(f"Unknown split names in {path}: {bad}")
    return rows


# --------------------------------------------------------------------------- building

def build(cfg):
    """Build the dataset of an experiment. With cfg['bootstrap'] a list is returned:
    one dataset per bootstrap sample plus (by default) the baseline on all unique images."""
    validate(cfg)
    names = classes(cfg)
    parts, notes = _split(collect(cfg["sources"]), cfg)
    base_info = {
        "group": cfg["group"], "experiment": cfg["name"], "classes": list(names),
        "sources": [describe(s) for s in cfg["sources"]], "eval_sources": cfg["eval_sources"],
        "train_sources": cfg.get("train_sources"),
        "split_file": str(cfg["split"]), "split_sha256": _sha(resolve(cfg["split"]).read_bytes()), **notes,
    }
    boot = cfg.get("bootstrap")
    if not boot:
        return _dataset(cfg["name"], cfg["group"], parts, names, base_info)

    boot = {"n": 3, "size": None, "seed": 0, "baseline": True, **boot}
    built = []
    for i in range(boot["n"]):
        rng = random.Random(boot["seed"] + i)
        size = boot["size"] or len(parts["train"])
        drawn = [rng.choice(parts["train"]) for _ in range(size)]
        info = {**base_info, "bootstrap": {"index": i, "seed": boot["seed"] + i, "size": size,
                                           "unique_images": len({s.key for s in drawn})}}
        built.append(_dataset(f"{cfg['name']}-bag{i}", cfg["group"], {**parts, "train": drawn}, names, info))
    if boot["baseline"]:
        built.append(_dataset(f"{cfg['name']}-full", cfg["group"], parts, names,
                              {**base_info, "bootstrap": {"baseline": True}}))
    return built


def _split(samples, cfg):
    manifest = _read_manifest(cfg["split"])
    eval_sources = set(cfg["eval_sources"]) if cfg["eval_sources"] else None
    train_sources = set(cfg.get("train_sources") or []) or None
    parts, unlisted, kept_out, kept_out_train = {s: [] for s in SPLITS}, [], Counter(), Counter()
    for sample in samples:
        row = manifest.get(sample.key)
        if row is None:
            unlisted.append(sample)
            continue
        split = row["split"]
        if split != "train" and eval_sources is not None and sample.source not in eval_sources:
            kept_out[sample.source] += 1   # e.g. auto-labels of an eval group: neither eval nor train
            continue
        if split == "train" and train_sources is not None and sample.source not in train_sources:
            kept_out_train[sample.source] += 1   # e.g. variant A: hand labels only, same val/test as B
            continue
        parts[split].append(sample)
    if unlisted and train_sources is not None:
        unlisted = [s for s in unlisted if s.source in train_sources]
    if unlisted:
        if cfg["unlisted"] == "error":
            raise ValueError(f"{len(unlisted)} images are not in {cfg['split']}, e.g. {unlisted[0].key}. "
                             "Add them with datasets.extend_split(...) or set unlisted='train'/'skip'")
        if cfg["unlisted"] == "train":
            eval_groups = {s.group for split in ("val", "test") for s in parts[split]}
            leaking = [s.key for s in unlisted if s.group in eval_groups]
            if leaking:
                raise ValueError(f"Unlisted images belong to val/test groups, e.g. {leaking[0]}")
            parts["train"].extend(unlisted)
    check_leakage(parts)
    return parts, {"unlisted_images": len(unlisted), "unlisted_policy": cfg["unlisted"],
                   "kept_out_of_eval": dict(kept_out), "kept_out_of_train": dict(kept_out_train)}


def check_leakage(parts):
    """No image and no group may appear in more than one split."""
    seen_key, seen_group = {}, {}
    for split, samples in parts.items():
        for sample in samples:
            for seen, value in ((seen_key, sample.key), (seen_group, sample.group)):
                other = seen.setdefault(value, split)
                if other != split:
                    raise ValueError(f"Leakage: {value!r} is in {other} and {split}")


def _dataset(name, group, parts, names, info):
    dropped, splits, label_digests = Counter(), {}, {}
    for split, samples in parts.items():
        if not samples:
            continue
        objects, hasher = Counter(), hashlib.sha256()
        for stem, sample, text in _yolo_rows(samples, names):
            hasher.update(stem.encode() + b"\0" + text.encode())
        for sample in samples:
            for box in sample.boxes:
                (objects if box.name in names else dropped)[box.name] += 1
        label_digests[split] = hasher.hexdigest()
        splits[split] = {"images": len(samples), "unique_images": len({s.key for s in samples}),
                         "objects": {n: objects[n] for n in names}}
    info = {**info, "name": name, "splits": splits, "dropped_boxes": dict(dropped),
            "label_sha256": label_digests,
            "eval_digest": digest([label_digests.get("val"), label_digests.get("test")], 16),
            "dataset_version": f"data-{digest([label_digests, list(names)], 10)}"}
    return Dataset(name, group, tuple(names), {s: list(p) for s, p in parts.items() if p}, info)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- inspection

def as_list(data):
    return data if isinstance(data, list) else [data]


def summary(data):
    """Images and objects per split and class for one dataset or a list of them."""
    import pandas as pd
    rows = []
    for ds in as_list(data):
        for split, part in ds.info["splits"].items():
            rows.append({"dataset": ds.name, "split": split, "images": part["images"],
                         "unique": part["unique_images"], **part["objects"]})
    return pd.DataFrame(rows).set_index(["dataset", "split"])


def check_same_eval(*datasets_or_lists):
    """Raise unless all datasets were built with identical val/test labels."""
    found = {ds.name: ds.eval_digest for item in datasets_or_lists for ds in as_list(item)}
    if len(set(found.values())) > 1:
        raise ValueError(f"val/test differ between datasets: {found}")
    return True
