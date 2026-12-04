"""KITTI paths, drive-disjoint splits and image/box transforms shared by the notebooks."""
from collections import Counter
from functools import cached_property
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "data/raw/kitti/training"
SPLITS_DIR = ROOT / "data/splits"
CLASSES = ("Car", "Truck", "Cyclist", "Pedestrian")
SIZE = (640, 192)  # width, height


def image_path(image_id):
    return TRAINING / "image_2" / f"{image_id}.png"


def annotations(image_id, width, height):
    """Read the four experiment classes as clipped KITTI pixel coordinates."""
    objects = []
    label_file = TRAINING / "label_2" / f"{image_id}.txt"
    for line in label_file.read_text().splitlines():
        fields = line.split()
        name = fields[0]
        if name not in CLASSES:
            continue
        left, top, right, bottom = map(float, fields[4:8])
        left, top = max(left, 0), max(top, 0)
        right, bottom = min(right, width), min(bottom, height)
        if right > left and bottom > top:
            objects.append((name, (left, top, right, bottom)))
    return objects


def read_splits():
    """Return the original and additional image IDs, preserving manifest order."""
    frames = [pd.read_csv(SPLITS_DIR / name, dtype=str) for name in
              ("kitti-cnn-split.csv", "kitti-cnn-extension.csv")]
    all_images = pd.concat(frames)
    if (not all_images.image_id.is_unique or all_images.duplicated(["drive", "frame"]).any()
            or all_images.groupby("drive").split.nunique().max() != 1):
        raise ValueError("KITTI splits must have unique frames and disjoint drives")
    splits = [{key: rows.image_id.tolist() for key, rows in frame.groupby("split")}
              for frame in frames]
    for split, counts in zip(splits, [(1536, 192, 256), (2350, 320, 1445)]):
        if {k: len(v) for k, v in split.items()} != dict(zip(("train", "val", "holdout"), counts)):
            raise ValueError("Unexpected image counts in the KITTI split")
    return splits


def image_tensor(image, size=SIZE):
    resized = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return pil_to_tensor(resized).float().div_(255)


class Scenes(Dataset):
    def __init__(self, ids, augment=False, zoom=False, size=SIZE):
        self.size = size
        self.ids = list(ids)
        self.augment = augment
        self.zoom = zoom
        self.jitter = ColorJitter(brightness=0.18, contrast=0.15, saturation=0.18)

    @cached_property
    def samples(self):
        # Cache resized RGB bytes so each epoch can draw fresh augmentations.
        samples = []
        for key in self.ids:
            with Image.open(image_path(key)) as photo:
                width, height = photo.size
                image = photo.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            objects = annotations(key, width, height)
            boxes = [box for _, box in objects]
            labels = [CLASSES.index(name) + 1 for name, _ in objects]
            crowd = [False] * len(boxes)
            if not self.augment:
                for line in (TRAINING / "label_2" / f"{key}.txt").read_text().splitlines():
                    fields = line.split()
                    if fields[0] == "DontCare":
                        x1, y1, x2, y2 = map(float, fields[4:8])
                        box = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
                        if box[2] > box[0] and box[3] > box[1]:
                            boxes.extend([box] * len(CLASSES))
                            labels.extend(range(1, len(CLASSES) + 1))
                            crowd.extend([True] * len(CLASSES))
            scale = torch.tensor([self.size[0] / width, self.size[1] / height] * 2)
            target = dict(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4) * scale,
                          labels=torch.tensor(labels, dtype=torch.long),
                          iscrowd=torch.tensor(crowd, dtype=torch.bool))
            samples.append((image, target))
        return samples

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image, target = self.samples[index]
        if self.augment:
            image = self.jitter(image)
            if torch.rand(1).item() < 0.5:
                image = ImageOps.mirror(image)
                boxes = target["boxes"].clone()
                boxes[:, [0, 2]] = image.width - boxes[:, [2, 0]]
                target = {**target, "boxes": boxes}
            if self.zoom and torch.rand(()).item() < 0.5:
                image, target = zoom_scene(image, target)
        return pil_to_tensor(image).float().div_(255), target


def zoom_scene(image, target):
    """Resize a random landscape crop and keep boxes whose centres remain visible."""
    fraction = torch.empty(()).uniform_(0.55, 1.0).item()
    w, h = round(image.width * fraction), round(image.height * fraction)
    x = torch.randint(image.width - w + 1, ()).item()
    y = torch.randint(image.height - h + 1, ()).item()
    crop = image.crop((x, y, x + w, y + h)).resize(image.size, Image.Resampling.BILINEAR)
    boxes = target["boxes"] - torch.tensor([x, y, x, y])
    cx, cy = ((boxes[:, :2] + boxes[:, 2:]) / 2).unbind(1)
    keep = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
    boxes = boxes[keep]
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w) * (image.width / w)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h) * (image.height / h)
    return crop, {"boxes": boxes, "labels": target["labels"][keep], "iscrowd": target["iscrowd"][keep]}


def batches(scenes, shuffle=False, seed=42, batch_size=8):
    return DataLoader(scenes, batch_size=batch_size, shuffle=shuffle, collate_fn=list,
                      generator=torch.Generator().manual_seed(seed))


def expanded_training_ids():
    original = pd.concat([pd.read_csv(SPLITS_DIR / name, dtype=str) for name in
                          ("kitti-cnn-split.csv", "kitti-cnn-extension.csv")])
    extra = pd.read_csv(SPLITS_DIR / "kitti-ssd-additional-train.csv", dtype=str)
    combined = pd.concat([original, extra])
    if (not extra.split.eq("train").all() or not combined.image_id.is_unique
            or combined.duplicated(["drive", "frame"]).any()
            or combined.groupby("drive").split.nunique().max() != 1):
        raise ValueError("Invalid additional training frames or overlapping KITTI drives")
    return combined.loc[combined.split == "train", "image_id"].tolist()


def sampling_weights(ids):
    """Use square-root inverse image frequency, bounded by the rarest class present."""
    labels = [{line.split()[0] for line in (TRAINING / "label_2" / f"{key}.txt").read_text().splitlines()}
              & set(CLASSES) for key in ids]
    counts = Counter(name for names in labels for name in names)
    return [max(((max(counts.values()) / counts[name]) ** 0.5 for name in names), default=1.0)
            for names in labels]
