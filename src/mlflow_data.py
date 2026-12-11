"""Build the two YOLO datasets for the MLflow comparison.

A  KITTI reference labels (human-annotated) for the 3,886 training and 512 validation images.
B  A plus the drive-verified additional training frames with YOLO auto-labels (score >= 0.50).

Both datasets share the same validation images and label files. Images are symlinked to
data/raw/kitti, so a dataset only stores label files, data.yaml and dataset_info.json.

    python -m src.mlflow_data A
    python -m src.mlflow_data B --teacher runs/mlflow/<run A>/weights/best.pt
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from PIL import Image

from .kitti import CLASSES, ROOT, annotations, expanded_training_ids, image_path, read_splits

OUT = ROOT / "data/mlflow-datasets"
PSEUDO_SCORE = 0.50
NMS_IOU = 0.50
MAX_DETECTIONS = 100


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def dvc_md5(dvc_file):
    return yaml.safe_load((ROOT / dvc_file).read_text())["outs"][0]["md5"].split(".")[0]


def split_digest():
    names = ("kitti-cnn-split.csv", "kitti-cnn-extension.csv", "kitti-ssd-additional-train.csv")
    return sha256(b"".join((ROOT / "data/splits" / name).read_bytes() for name in names))


def reference_label(image_id):
    """Convert the KITTI label file of one image to YOLO rows for the four classes."""
    with Image.open(image_path(image_id)) as photo:
        width, height = photo.size
    rows = []
    for name, (left, top, right, bottom) in annotations(image_id, width, height):
        cx, cy = (left + right) / (2 * width), (top + bottom) / (2 * height)
        w, h = (right - left) / width, (bottom - top) / height
        rows.append(f"{CLASSES.index(name)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")
    return "".join(rows)


def add_image(directory, split, image_id, label_text):
    source = image_path(image_id)
    (directory / "images" / split / source.name).symlink_to(source)
    (directory / "labels" / split / f"{image_id}.txt").write_text(label_text)


def labels_digest(directory, split):
    files = sorted((directory / "labels" / split).glob("*.txt"))
    return sha256(b"".join(f.name.encode() + f.read_bytes() for f in files))


def new_dataset(name):
    directory = OUT / name
    if directory.exists():
        shutil.rmtree(directory)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (directory / kind / split).mkdir(parents=True)
    return directory


def write_config(directory, info):
    (directory / "data.yaml").write_text(yaml.safe_dump(
        dict(path=str(directory), train="images/train", val="images/val", names=list(CLASSES)),
        sort_keys=False))
    (directory / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return directory / "data.yaml"


def reference_splits():
    base, extension = read_splits()
    return {split: base[split] + extension[split] for split in ("train", "val", "holdout")}


def build_a():
    splits = reference_splits()
    directory = new_dataset("A")
    for split in ("train", "val"):
        for image_id in splits[split]:
            add_image(directory, split, image_id, reference_label(image_id))
    raw, splits_sha = dvc_md5("data/raw/kitti.dvc"), split_digest()
    return write_config(directory, {
        "variant": "A",
        "description": "KITTI-Referenzlabels (manuell annotiert), Splits aus data/splits",
        "dataset_version": f"A-kitti-ref_raw-{raw[:8]}_splits-{splits_sha[:8]}",
        "kitti_raw_dvc_md5": raw,
        "splits_sha256": splits_sha,
        "n_train_images": len(splits["train"]),
        "n_val_images": len(splits["val"]),
        "n_auto_label_images": 0,
        "val_labels_sha256": labels_digest(directory, "val"),
    })


def build_b(teacher):
    from ultralytics import YOLO

    splits = reference_splits()
    candidates = sorted(set(expanded_training_ids()) - set(splits["train"]))
    # Fairness: auto-labelled images must never be validation or holdout images.
    if set(candidates) & (set(splits["val"]) | set(splits["holdout"])):
        raise ValueError("Auto-label candidates overlap the validation or holdout images")

    a_info = json.loads((OUT / "A/dataset_info.json").read_text())
    directory = new_dataset("B")
    for split in ("train", "val"):
        for image_id in splits[split]:
            add_image(directory, split, image_id, reference_label(image_id))
    if labels_digest(directory, "val") != a_info["val_labels_sha256"]:
        raise ValueError("Validation set of B differs from A")

    model = YOLO(teacher)
    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
        raise ValueError("Teacher checkpoint uses different classes")
    added, boxes = [], 0
    for image_id in candidates:
        result = model.predict(image_path(image_id), imgsz=640, conf=PSEUDO_SCORE, iou=NMS_IOU,
                               max_det=MAX_DETECTIONS, verbose=False)[0]
        rows = [f"{int(c)} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
                for c, (x, y, w, h) in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist())
                if w > 0 and h > 0]
        if rows:  # as in week 4: only images with at least one auto-label box
            add_image(directory, "train", image_id, "".join(rows))
            added.append(image_id)
            boxes += len(rows)

    teacher_sha = sha256(Path(teacher).read_bytes())
    auto_sha = sha256("".join(added).encode() + labels_digest(directory, "train").encode())
    return write_config(directory, {
        **{k: a_info[k] for k in ("kitti_raw_dvc_md5", "splits_sha256", "val_labels_sha256")},
        "variant": "B",
        "description": "A plus YOLO-Auto-Labels (Score >= 0,50, unkorrigiert) auf Zusatzbildern "
                       "aus Trainingsfahrten",
        "dataset_version": f"B-kitti-ref+auto{len(added)}_raw-{a_info['kitti_raw_dvc_md5'][:8]}"
                           f"_auto-{auto_sha[:8]}",
        "n_train_images": len(splits["train"]) + len(added),
        "n_val_images": len(splits["val"]),
        "n_auto_label_images": len(added),
        "n_auto_label_boxes": boxes,
        "n_auto_label_candidates": len(candidates),
        "auto_label_image_ids": added,
        "auto_label_score": PSEUDO_SCORE,
        "teacher_checkpoint": str(teacher),
        "teacher_sha256": teacher_sha,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("variant", choices=("A", "B"))
    parser.add_argument("--teacher", type=Path, help="Checkpoint that produces the auto-labels (B only)")
    args = parser.parse_args()
    if args.variant == "B" and not args.teacher:
        parser.error("B needs --teacher")
    config = build_a() if args.variant == "A" else build_b(args.teacher)
    print(config.parent.joinpath("dataset_info.json").read_text())
