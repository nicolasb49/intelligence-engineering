"""Train the YOLOv8n comparison model and adapt its output to KITTI class IDs."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
import yaml
from PIL import Image
from ultralytics import YOLO

from .kitti import CLASSES, ROOT, SIZE, annotations, image_path, read_splits


def export_subset(directory, split_ids):
    for split, image_ids in split_ids.items():
        images = directory / "images" / split
        labels = directory / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for image_id in image_ids:
            source = image_path(image_id)
            copyfile(source, images / source.name)
            with Image.open(source) as photo:
                width, height = photo.size
            rows = []
            for name, (left, top, right, bottom) in annotations(image_id, width, height):
                cx, cy = (left + right) / (2 * width), (top + bottom) / (2 * height)
                w, h = (right - left) / width, (bottom - top) / height
                rows.append(f"{CLASSES.index(name)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")
            (labels / f"{image_id}.txt").write_text("".join(rows))
    config = directory / "dataset.yaml"
    config.write_text(yaml.safe_dump(dict(path=str(directory), train="images/train",
                                          val="images/val", names=list(CLASSES))))
    return config


def train_comparison(device):
    base, extra = read_splits()
    splits = {key: base[key] + extra[key] for key in ("train", "val")}
    with TemporaryDirectory(prefix="kitti-yolov8n-") as temp:
        config = export_subset(Path(temp), splits)
        model = YOLO(ROOT / "models/yolov8n-coco.pt")
        model.train(data=str(config), epochs=5, imgsz=640, rect=True, batch=16,
                    freeze=10, optimizer="AdamW", lr0=0.001, warmup_epochs=0.5,
                    workers=0, device=device, seed=42, amp=False, plots=False,
                    project=str(ROOT / "runs/kitti"), name="yolov8n-full", verbose=False)
    return model.trainer.best


def yolo_predictor(checkpoint, score, nms_iou, max_detections):
    model = YOLO(checkpoint)
    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
        raise ValueError("YOLO checkpoint uses different KITTI classes")

    def predict(images):
        results = model.predict(torch.stack(images), imgsz=SIZE[::-1], device="cpu", quantize=None,
                                conf=score, iou=nms_iou, max_det=max_detections, verbose=False)
        return [{"boxes": r.boxes.xyxy, "scores": r.boxes.conf, "labels": r.boxes.cls.long() + 1}
                for r in results]

    threads = torch.get_num_threads()
    predict([torch.zeros(3, SIZE[1], SIZE[0])])
    torch.set_num_threads(threads)
    return predict


if __name__ == "__main__":
    print(train_comparison("cpu"))
