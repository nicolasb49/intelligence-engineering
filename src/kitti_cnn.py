"""Dataset and evaluation for the drive-disjoint KITTI CNN experiment."""
from functools import cached_property

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD
from torchvision.ops import Conv2dNormActivation, batched_nms, box_iou
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import pil_to_tensor

from .kitti import CLASSES, SPLITS_DIR, TRAINING, annotations, image_path

SIZE = (640, 192)  # width, height
HIGH_RES_SIZE = (960, 288)
SCALES = [0.045, 0.10, 0.22, 0.45, 0.90]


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


class RoadBackbone(torch.nn.Module):
    """Return four feature maps at strides 8, 16, 32 and 64."""

    out_channels = [48, 64, 96, 128]

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(
            Conv2dNormActivation(3, 16, stride=2),
            Conv2dNormActivation(16, 32, stride=2),
        )
        self.stages = torch.nn.ModuleList()
        channels = 32
        for width in self.out_channels:
            self.stages.append(torch.nn.Sequential(
                Conv2dNormActivation(channels, width, stride=2),
                Conv2dNormActivation(width, width),
            ))
            channels = width

    def forward(self, image):
        features = {}
        x = self.stem(image)
        for index, stage in enumerate(self.stages):
            x = stage(x)
            features[str(index)] = x
        return features


class PyramidRoadBackbone(RoadBackbone):
    """Add deeper context to each finer SSD detection map at its native width."""

    def __init__(self):
        super().__init__()
        self.projections = torch.nn.ModuleList()
        for fine, coarse in zip(self.out_channels, self.out_channels[1:]):
            layer = torch.nn.Conv2d(coarse, fine, kernel_size=1, bias=False)
            torch.nn.init.zeros_(layer.weight)
            self.projections.append(layer)

    def forward(self, image):
        features = super().forward(image)
        for index in reversed(range(len(self.projections))):
            fine = features[str(index)]
            context = self.projections[index](features[str(index + 1)])
            features[str(index)] = fine + torch.nn.functional.interpolate(
                context, size=fine.shape[-2:], mode="nearest")
        return features


def build_detector(architecture="road", size=SIZE, scales=SCALES):
    """Build a randomly initialized SSD. No external weights are loaded."""
    anchors = DefaultBoxGenerator([[3, 8] for _ in range(4)], scales=scales)
    backbone = {"road": RoadBackbone, "road-pyramid": PyramidRoadBackbone}[architecture]()
    return SSD(backbone, anchors, size=size, num_classes=len(CLASSES) + 1,
               image_mean=[0.5] * 3, image_std=[0.5] * 3, score_thresh=0.001, detections_per_img=100)


class TwoViewSSD(torch.nn.Module):
    """Run one set of SSD weights on the image and its horizontal reflection."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.score_thresh = detector.score_thresh
        self.nms_thresh = detector.nms_thresh
        self.detections_per_img = detector.detections_per_img

    @property
    def transform(self):
        return self.detector.transform

    @property
    def backbone(self):
        return self.detector.backbone

    def forward(self, images, targets=None):
        if self.training:
            return self.detector(images, targets)
        direct = self.detector(images)
        mirrored = self.detector([image.flip([-1]) for image in images])
        return [self.merge(first, second, image.shape[-1])
                for first, second, image in zip(direct, mirrored, images)]

    def merge(self, direct, mirrored, width):
        reflected = mirrored["boxes"].clone()
        reflected[:, [0, 2]] = width - reflected[:, [2, 0]]
        boxes = torch.cat((direct["boxes"], reflected))
        scores = torch.cat((direct["scores"], mirrored["scores"]))
        labels = torch.cat((direct["labels"], mirrored["labels"]))
        keep = batched_nms(boxes, scores, labels, self.nms_thresh)
        fused, confidence = boxes[keep], scores[keep]
        if len(direct["boxes"]) and len(reflected):
            # Refine each surviving box with its best same-class match in the other view.
            view = torch.arange(len(boxes), device=boxes.device) >= len(direct["boxes"])
            overlaps = box_iou(fused, boxes)
            overlaps.masked_fill_((labels[keep, None] != labels) | (view[keep, None] == view), 0)
            iou, match = overlaps.max(1)
            weight = scores[match] * (iou >= 0.5)
            fused = (confidence[:, None] * fused + weight[:, None] * boxes[match]) / (confidence + weight)[:, None]
            confidence = confidence + (1 - confidence) * weight

        order = confidence.argsort(descending=True)[:self.detections_per_img]
        order = order[confidence[order] >= self.score_thresh]
        return {"boxes": fused[order], "scores": confidence[order], "labels": labels[keep][order]}


def load_detector(checkpoint):
    """Restore the selected weights for inference on CPU."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    size = tuple(state["size"])
    scales = state["scales"]
    if size not in (SIZE, HIGH_RES_SIZE) or tuple(state["classes"]) != CLASSES:
        raise ValueError("Checkpoint configuration differs from the KITTI detector")
    if scales not in (SCALES, [s * SIZE[0] / size[0] for s in SCALES]):
        raise ValueError("Checkpoint configuration differs from the KITTI detector")
    model = build_detector(state.get("architecture", "road"), size, scales)
    model.load_state_dict(state["model"])
    if state.get("flip_fusion", False):
        model = TwoViewSSD(model)
    model.display_threshold = state.get("display_threshold", 0.25)
    return model.eval()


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


@torch.inference_mode()
def evaluate(model, scenes):
    return evaluate_predictions(model.eval(), scenes)


@torch.inference_mode()
def evaluate_predictions(predict, scenes, observe=None):
    """Score 1-based class IDs and resized KITTI boxes identically for both detectors."""
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(class_metrics=True)
    support = torch.zeros(len(CLASSES) + 1, dtype=torch.long)
    # Score all resolutions in the original experiment's 640 x 192 reference grid.
    size = getattr(scenes, "size", SIZE)
    scale = torch.tensor([SIZE[0] / size[0], SIZE[1] / size[1]] * 2)
    for batch in batches(scenes):
        images, targets = zip(*batch)
        predictions = predict(list(images))
        if size != SIZE:
            targets = [{**t, "boxes": t["boxes"] * scale} for t in targets]
            predictions = [{**p, "boxes": p["boxes"] * scale} for p in predictions]
        metric.update(predictions, list(targets))
        if observe is not None:
            observe(predictions, targets)
        for target in targets:
            labels = target["labels"][~target["iscrowd"]]
            support += labels.bincount(minlength=len(support))
    scores = metric.compute()
    if not support[1:].all():
        raise ValueError("Evaluation split has no reference box for at least one class")
    per_class = {CLASSES[i - 1]: value for i, value in
                 zip(scores["classes"].tolist(), scores["map_per_class"].tolist())}
    return {"mAP": scores["map"].item(), "AP50": scores["map_50"].item(),
            "AP75": scores["map_75"].item(), **per_class}, support[1:].tolist()
