"""Pseudo-labels from a pretrained detector (the teacher), checked against reviewed labels.

The teacher is a COCO model or a model trained on the project classes. COCO classes are mapped to
the project classes like the hand labels:
a person on a bicycle or motorcycle becomes one box of class cyclist or motorcycle (rider and
vehicle together), a bicycle without a rider is dropped (parked bicycles are not labelled), and a
person left over is a pedestrian.

    # 1. How good is a teacher? Score it on reviewed Daimler labels (same camera as DT V2)
    python -m src.detector.autolabel check --split-file data/splits/daimler-main-split.csv --split val
    python -m src.detector.autolabel check --teacher yolov8x.pt --split-file ... --split val

    # 2. Label a folder: writes labels/<name>.txt (YOLO format) and autolabel.json (provenance).
    #    DT V2: the teacher trained on the reviewed Daimler images, completed by YOLOv8m for truck/bus.
    #    DT V3 (other camera, real traffic): YOLOv8m alone (see docs/experiment_d.md).
    python -m src.detector.autolabel label --root data/raw/dt-v2
    python -m src.detector.autolabel label --root data/raw/dt-v3 --teacher yolov8m.pt

    # 3. Label Studio import with the proposals as predictions, e.g. to review val and test
    python -m src.detector.autolabel studio --root data/raw/dt-v2 --manifest data/splits/dt-v2v3-split.csv \\
        --splits val test --out data/dt-review/dt-v2-val-test.json

    # 4. After the review: Label Studio export (JSON) back into the label files + reviewed.txt.
    #    Only one Roboflow copy per frame is reviewed; its boxes are mapped onto the other two copies.
    python -m src.detector.autolabel review export.json

The thresholds per class come from `check`: the score that maximises F1 against the reviewed labels.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import config as cfg

CLASSES = ["Car", "truck", "bus", "pedestrian", "cyclist", "motorcycle"]  # order of the label files
COCO = {"car": "Car", "truck": "truck", "bus": "bus", "person": "pedestrian",
        "bicycle": "cyclist", "motorcycle": "motorcycle"}
RIDDEN = ("cyclist", "motorcycle")
RIDER_OVERLAP = 0.3     # share of the person box that must lie on the bicycle/motorcycle box
# Score thresholds per class. Project-class teacher: best F1 (IoU 0.5) with `check` on the 56 validation
# images of daimler-main-split.csv for the classes with enough objects there; truck, bus and motorcycle
# (7, 2 and 7 objects) keep 0.25, the threshold of the application. COCO teacher: 0.25 for all,
# which is about where its F1 on the 299 reviewed images peaks for Car and pedestrian.
THRESHOLDS = {"Car": 0.45, "truck": 0.25, "bus": 0.25, "pedestrian": 0.60, "cyclist": 0.30, "motorcycle": 0.25}
THRESHOLDS_COCO = dict.fromkeys(THRESHOLDS, 0.25)
IMGSZ = 640
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# Default teacher: YOLOv8s trained on the reviewed Daimler training split (docs/experiment_d.md), and
# YOLOv8m (COCO) for truck and bus, which the reviewed training images do not contain.
TEACHER = "models/dt-teacher-v1-yolov8s.pt"
COCO_TEACHER = "yolov8m.pt"


def overlap(person, vehicle):
    """Share of the person box covered by the vehicle box."""
    w = min(person[2], vehicle[2]) - max(person[0], vehicle[0])
    h = min(person[3], vehicle[3]) - max(person[1], vehicle[1])
    area = (person[2] - person[0]) * (person[3] - person[1])
    return max(w, 0) * max(h, 0) / area if area > 0 else 0.0


def to_project(detections):
    """COCO detections [(coco name, score, (x1, y1, x2, y2))] -> project boxes [(class, score, box)].

    Riders are merged into their vehicle; each person joins at most one vehicle (the best overlap).
    A bicycle without a rider is dropped. Classes outside the project are ignored.
    """
    persons = [(s, b) for n, s, b in detections if n == "person"]
    vehicles = [(COCO[n], s, b) for n, s, b in detections if n in ("bicycle", "motorcycle")]
    taken, result = set(), []
    for name, score, box in sorted(vehicles, key=lambda v: -v[1]):
        candidates = [(overlap(p, box), i) for i, (_, p) in enumerate(persons) if i not in taken]
        best = max(candidates, default=(0.0, None))
        if best[0] >= RIDER_OVERLAP:
            taken.add(best[1])
            rider = persons[best[1]][1]
            box = (min(box[0], rider[0]), min(box[1], rider[1]), max(box[2], rider[2]), max(box[3], rider[3]))
            result.append((name, min(score, persons[best[1]][0]), box))
        elif name == "motorcycle":
            result.append((name, score, box))
    result += [("pedestrian", s, b) for i, (s, b) in enumerate(persons) if i not in taken]
    result += [(COCO[n], s, b) for n, s, b in detections if n in ("car", "truck", "bus")]
    return result


class Teacher:
    def __init__(self, weights="yolov8x.pt", imgsz=IMGSZ, device=None, thresholds=None):
        from ultralytics import YOLO

        from .infer import default_device

        local = cfg.resolve(weights)
        self.model = YOLO(str(local) if local.exists() else weights)
        self.weights, self.imgsz = Path(self.model.ckpt_path or weights), imgsz
        self.device = device or default_device()
        names = set(self.model.names.values())
        # A COCO model needs the rider rules; a model trained on the project classes is used as it is.
        self.coco = set(COCO) <= names
        self.thresholds = {**(THRESHOLDS_COCO if self.coco else THRESHOLDS), **(thresholds or {})}
        if not self.coco and not set(CLASSES) <= names:
            raise ValueError(f"The teacher must know the COCO classes {sorted(COCO)} or the project classes "
                             f"{CLASSES}: {self.model.names}")
        wanted = set(COCO) if self.coco else set(CLASSES)
        self.keep = [i for i, n in self.model.names.items() if n in wanted]

    def detect(self, paths, low=0.05, batch=16):
        """Project boxes with scores (down to `low`) per image, in pixels."""
        out = []
        for start in range(0, len(paths), batch):
            results = self.model.predict([str(p) for p in paths[start:start + batch]], imgsz=self.imgsz, conf=low,
                                         iou=0.6, classes=self.keep, device=self.device, verbose=False)
            for r in results:
                boxes = r.boxes.cpu()
                raw = [(self.model.names[int(c)], float(s), tuple(map(float, b)))
                       for c, s, b in zip(boxes.cls, boxes.conf, boxes.xyxy)]
                out.append({"size": (r.orig_shape[1], r.orig_shape[0]), "boxes": to_project(raw) if self.coco else raw})
        return out

    def accept(self, boxes):
        return [b for b in boxes if b[1] >= self.thresholds[b[0]]]

    def describe(self):
        return {"weights": cfg.relative(self.weights), "md5": hashlib.md5(self.weights.read_bytes()).hexdigest(),
                "imgsz": self.imgsz, "mode": "coco" if self.coco else "project classes"}


def box_iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class HybridTeacher:
    """A teacher trained on the project classes, completed by a COCO teacher for classes it never
    saw (the reviewed Daimler training images contain no truck and no bus).

    From the COCO teacher only `classes` are taken, and only boxes that do not overlap (IoU >= 0.5) a
    box the first teacher accepts: a van is a Car in this project, COCO often calls it a truck.
    """

    def __init__(self, primary, secondary, classes=("truck", "bus"), overlap=0.5):
        self.primary, self.secondary, self.classes, self.overlap = primary, secondary, set(classes), overlap
        self.thresholds = primary.thresholds
        self.imgsz = primary.imgsz

    def detect(self, paths, low=0.05, batch=16):
        out = []
        for a, b in zip(self.primary.detect(paths, low, batch), self.secondary.detect(paths, low, batch)):
            own = [x for x in a["boxes"] if x[0] not in self.classes]
            accepted = self.primary.accept(own)
            extra = [x for x in b["boxes"] if x[0] in self.classes
                     and all(box_iou(x[2], y[2]) < self.overlap for y in accepted)]
            out.append({"size": a["size"], "boxes": own + extra})
        return out

    def accept(self, boxes):
        return [b for b in boxes if b[1] >= self.thresholds[b[0]]]

    def describe(self):
        return {"primary": self.primary.describe(), "secondary": self.secondary.describe(),
                "secondary_classes": sorted(self.classes), "overlap": self.overlap}


def yolo_lines(boxes, size):
    width, height = size
    lines = []
    for name, _, (x1, y1, x2, y2) in boxes:
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{CLASSES.index(name)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n")
    return "".join(lines)


def images_of(root):
    root = cfg.resolve(root) / "images"
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def label(root, teacher, overwrite=False):
    """Write labels/<image stem>.txt for every image under root/images, plus root/autolabel.json."""
    root = cfg.resolve(root)
    paths, labels = images_of(root), root / "labels"
    if labels.exists() and any(labels.iterdir()) and not overwrite:
        raise FileExistsError(f"{cfg.relative(labels)} is not empty; pass --overwrite to replace the labels")
    labels.mkdir(parents=True, exist_ok=True)
    counts, empty = Counter(), 0
    for start in range(0, len(paths), 256):
        chunk = paths[start:start + 256]
        for path, found in zip(chunk, teacher.detect(chunk)):
            kept = teacher.accept(found["boxes"])
            text = yolo_lines(kept, found["size"])
            (labels / path.relative_to(root / "images").with_suffix(".txt")).write_text(text)
            counts.update(CLASSES[int(line.split()[0])] for line in text.splitlines())
            empty += not text
        print(f"{cfg.relative(root)}: {min(start + 256, len(paths))}/{len(paths)} images", flush=True)
    info = {"teacher": teacher.describe(), "thresholds": teacher.thresholds, "rider_overlap": RIDER_OVERLAP,
            "classes": CLASSES, "images": len(paths), "images_without_objects": empty,
            "objects": {c: counts[c] for c in CLASSES}, "annotation": "pseudo",
            "note": "Unreviewed teacher proposals. Review in Label Studio before using them for val/test."}
    (root / "autolabel.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


# ---------------------------------------------------------------- check against reviewed labels

def reviewed_daimler():
    """The 299 reviewed Daimler images (50 by hand, 249 corrected proposals) as (path, [(class, box px)])."""
    from .. import daimler

    items = []
    for name in ("manual-50.json", "corrected-249.json"):
        for task in json.loads((daimler.WORK / name).read_text()):
            items.append((daimler.IMAGES / task["filename"],
                          [daimler.from_label_studio(r) for r in task["labels"]]))
    return items


def best_thresholds(records):
    """Per class: the score threshold with the best F1 at IoU 0.5, with precision and recall there."""
    from .evaluate import match

    result = {}
    for c, name in enumerate(CLASSES):
        truth = sum(int((r["true_cls"] == c).sum()) for r in records)
        if not truth:
            continue
        best = None
        for threshold in np.arange(0.05, 0.96, 0.05):
            tp = fp = 0
            for r in records:
                keep = (r["pred_cls"] == c) & (r["conf"] >= threshold)
                hit = match(r["pred_boxes"][keep], r["pred_cls"][keep], r["true_boxes"][r["true_cls"] == c],
                            r["true_cls"][r["true_cls"] == c], [0.5])[:, 0] >= 0
                tp, fp = tp + int(hit.sum()), fp + int((~hit).sum())
            precision, recall = tp / max(tp + fp, 1), tp / truth
            f1 = 2 * precision * recall / max(precision + recall, 1e-9)
            if best is None or f1 > best["F1"]:
                best = {"threshold": round(float(threshold), 2), "precision": precision, "recall": recall,
                        "F1": f1, "objects": truth}
        result[name] = best
    return result


def check(teacher, split_file=None, split=None):
    """Score the teacher on the reviewed Daimler labels (all 299, or one split of a manifest such as
    data/splits/daimler-main-split.csv, e.g. to compare with a teacher trained on its train split)."""
    from ultralytics.utils.metrics import ap_per_class

    from .evaluate import IOU_THRESHOLDS, match

    items = [(p, boxes) for p, boxes in reviewed_daimler() if p.exists()]
    if split_file:
        from .data import read_manifest

        chosen = {key for key, row in read_manifest(split_file).items() if row["split"] == split}
        items = [(p, boxes) for p, boxes in items if cfg.relative(p) in chosen]
    if not items:
        raise FileNotFoundError("Reviewed Daimler images are missing: dvc pull data/raw/daimler.dvc")
    records = []
    for (path, truth), found in zip(items, teacher.detect([p for p, _ in items], low=0.001)):
        boxes = sorted(found["boxes"], key=lambda b: -b[1])
        r = {"pred_cls": np.array([CLASSES.index(b[0]) for b in boxes], int),
             "conf": np.array([b[1] for b in boxes], np.float32),
             "pred_boxes": np.array([b[2] for b in boxes], np.float32).reshape(-1, 4),
             "true_cls": np.array([CLASSES.index(n) for n, _ in truth], int),
             "true_boxes": np.array([b for _, b in truth], np.float32).reshape(-1, 4)}
        r["tp"] = match(r["pred_boxes"], r["pred_cls"], r["true_boxes"], r["true_cls"], IOU_THRESHOLDS) >= 0
        records.append(r)
    tp, conf, pred_cls, true_cls = (np.concatenate([r[k] for r in records]) for k in ("tp", "conf", "pred_cls", "true_cls"))
    _, _, _, _, _, ap, present, *_ = ap_per_class(tp, conf, pred_cls, true_cls)
    per_class = {CLASSES[int(c)]: {"AP50": float(ap[i, 0]), "AP50-95": float(ap[i].mean())} for i, c in enumerate(present)}
    return {"teacher": teacher.describe(), "images": len(records),
            "evaluated_on": f"{split_file}:{split}" if split_file else "all reviewed Daimler images",
            "mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean()), "per_class": per_class,
            "best_thresholds": best_thresholds(records)}


# ---------------------------------------------------------------- copies of a DT V2 frame

COPY_NAME = re.compile(r"^(?P<frame>.+)_(png|jpg|jpeg)\.rf\.[0-9a-f]+\.jpg$")
MIN_ALIGNMENT = 0.95   # correlation after registration below which a transfer is refused


def copies_of(paths):
    """{frame: [paths]} for Roboflow exports (`<frame>_png.rf.<hash>.jpg`); other files are their own frame."""
    frames = defaultdict(list)
    for path in sorted(paths):
        match = COPY_NAME.match(path.name)
        frames[match["frame"] if match else path.stem].append(path)
    return frames


def register(source, target):
    """Homography that maps pixels of `source` onto `target` and the correlation after alignment.

    The three Roboflow copies of a frame differ by tilt, shear and brightness; ECC on blurred grey
    images aligns them (median correlation 0.998 on DT V2). Returns (None, value) if it fails.
    """
    import cv2

    def grey(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        return cv2.GaussianBlur(image, (5, 5), 0)

    a, b = grey(source), grey(target)
    best = (None, -1.0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    for motion, start in ((cv2.MOTION_HOMOGRAPHY, np.eye(3, dtype=np.float32)),
                          (cv2.MOTION_AFFINE, np.eye(2, 3, dtype=np.float32))):
        try:
            value, warp = cv2.findTransformECC(a, b, start, motion, criteria, None, 5)
        except cv2.error:
            continue
        if value > best[1]:
            best = (np.vstack([warp, [0, 0, 1]]) if warp.shape == (2, 3) else warp, float(value))
    return best


def warp_boxes(boxes, matrix, size):
    """Map boxes (class, score, (x1, y1, x2, y2)) with a homography; each box becomes the axis-aligned
    hull of its four mapped corners, clipped to the image."""
    width, height = size
    result = []
    for name, score, (x1, y1, x2, y2) in boxes:
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], np.float64) @ matrix.T
        corners = corners[:, :2] / corners[:, 2:]
        nx1, ny1 = np.clip(corners.min(0), 0, [width, height])
        nx2, ny2 = np.clip(corners.max(0), 0, [width, height])
        if nx2 - nx1 >= 1 and ny2 - ny1 >= 1:
            result.append((name, score, (float(nx1), float(ny1), float(nx2), float(ny2))))
    return result


def read_labels(path, size):
    width, height = size
    boxes = []
    for line in path.read_text().splitlines() if path.exists() else ():
        c, x, y, w, h = line.split()
        x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        boxes.append((CLASSES[int(c)], 1.0, (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return boxes


# ---------------------------------------------------------------- Label Studio review file

def studio(root, manifest=None, splits=(), out=None, url="/data/local-files/?d={}", one_copy=True, todo=False):
    """Label Studio tasks with the current labels as predictions, for review. `url` is formatted with
    the image path relative to data/raw (Label Studio's LOCAL_FILES_DOCUMENT_ROOT, see src/daimler.py).
    With one_copy only the first copy of each Roboflow frame is listed; `review` transfers its boxes."""
    from PIL import Image

    from ..daimler import to_label_studio

    root = cfg.resolve(root)
    chosen = None
    if manifest:
        from .data import read_manifest

        chosen = {key for key, row in read_manifest(manifest).items() if not splits or row["split"] in splits}
    paths = [p for p in images_of(root) if chosen is None or cfg.relative(p) in chosen]
    if todo:  # only the copies `review` could not align
        listed = set((root / "review-todo.txt").read_text().split()) if (root / "review-todo.txt").exists() else set()
        paths, one_copy = [p for p in paths if p.name in listed], False
    if one_copy:
        paths = [group[0] for group in copies_of(paths).values()]
    tasks = []
    for path in paths:
        with Image.open(path) as image:
            width, height = image.size
        label = root / "labels" / path.relative_to(root / "images").with_suffix(".txt")
        results = [to_label_studio(name, box, width, height) for name, _, box in read_labels(label, (width, height))]
        base = cfg.ROOT / "data/raw" if path.is_relative_to(cfg.ROOT / "data/raw") else root.parent
        relative = path.relative_to(base).as_posix()
        tasks.append({"data": {"image": url.format(relative), "filename": path.name},
                      "predictions": [{"model_version": "autolabel", "result": results}]})
    out = cfg.resolve(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tasks, indent=1) + "\n")
    return len(tasks)


def import_review(export, roots=("data/raw/dt-v2", "data/raw/dt-v3"), transfer=True):
    """Write the reviewed boxes of a Label Studio JSON export back into labels/<stem>.txt and add the
    image names to <root>/reviewed.txt. Images not in the export keep their teacher labels.

    With transfer, the boxes of a reviewed Roboflow copy are mapped onto the other copies of the same
    frame by image registration (only if the alignment reaches MIN_ALIGNMENT)."""
    from ..daimler import MERGED, from_label_studio, original_name

    roots = [cfg.resolve(r) for r in roots]
    where = {p.name: root for root in roots for p in images_of(root)}
    done, transferred, refused = defaultdict(list), [], []
    for task in json.loads(cfg.resolve(export).read_text()):
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue
        name = task["data"].get("filename") or original_name(task)
        root = where.get(name)
        if root is None:
            raise ValueError(f"{name} is not an image of {[cfg.relative(r) for r in roots]}")
        boxes = []
        for result in annotations[-1]["result"]:
            if result.get("type") != "rectanglelabels":
                continue
            label, box = from_label_studio(result)
            label = MERGED.get(label, label)
            if label not in CLASSES:
                raise ValueError(f"{name}: unknown class {label!r}")
            boxes.append((label, 1.0, box))
        size = (annotations[-1]["result"][0]["original_width"], annotations[-1]["result"][0]["original_height"]) \
            if annotations[-1]["result"] else (320, 320)
        stem = Path(name).stem
        (root / "labels" / f"{stem}.txt").write_text(yolo_lines(boxes, size))
        done[root].append(name)
        if transfer:
            source = root / "images" / name
            for copy in copies_of(images_of(root)).get(COPY_NAME.match(name)["frame"] if COPY_NAME.match(name) else "", []):
                if copy == source:
                    continue
                matrix, value = register(source, copy)
                if matrix is None or value < MIN_ALIGNMENT:
                    refused.append(f"{copy.name} (alignment {value:.3f})")
                    continue
                (root / "labels" / f"{copy.stem}.txt").write_text(yolo_lines(warp_boxes(boxes, matrix, size), size))
                done[root].append(copy.name)
                transferred.append(copy.name)
    if transferred:
        print(f"{len(transferred)} copies got the reviewed boxes by registration")
    for root in roots:  # copies to review by hand: studio --todo exports them
        todo = root / "review-todo.txt"
        names = sorted(r.split(" (")[0] for r in refused if (root / "images" / r.split(" (")[0]).exists())
        old = set(todo.read_text().split()) if todo.exists() else set()
        reviewed_now = set(done.get(root, []))
        remaining = sorted((old - reviewed_now) | set(names))
        if remaining:
            todo.write_text("".join(f"{n}\n" for n in remaining))
        elif todo.exists():
            todo.unlink()
    if refused:
        print(f"{len(refused)} copies could not be aligned well enough. They are listed in review-todo.txt; export "
              f"them with: python -m src.detector.autolabel studio --root <folder> --todo --out todo.json")
    for root, names in done.items():
        listed = root / "reviewed.txt"
        old = set(listed.read_text().split()) if listed.exists() else set()
        listed.write_text("".join(f"{n}\n" for n in sorted(old | set(names))))
        print(f"{cfg.relative(root)}: {len(names)} reviewed images written, {len(old | set(names))} reviewed in total")
    return {cfg.relative(r): len(n) for r, n in done.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "label"):
        p = sub.add_parser(name)
        p.add_argument("--teacher", default=TEACHER, help="checkpoint: project classes or COCO (downloaded if missing)")
        p.add_argument("--imgsz", type=int, default=IMGSZ)
        p.add_argument("--coco", default=COCO_TEACHER, help="COCO checkpoint for --coco-classes; 'none' to switch off")
        p.add_argument("--coco-classes", nargs="*", default=["truck", "bus"])
        p.add_argument("--device")
    sub.choices["label"].add_argument("--root", required=True, help="folder with images/; labels/ is written beside it")
    sub.choices["label"].add_argument("--overwrite", action="store_true")
    sub.choices["check"].add_argument("--output", help="write the report as JSON")
    sub.choices["check"].add_argument("--split-file", help="only score one split of this manifest")
    sub.choices["check"].add_argument("--split", default="val")
    p = sub.add_parser("review")
    p.add_argument("export", help="Label Studio JSON export with the reviewed tasks")
    p.add_argument("--no-transfer", action="store_true", help="do not copy boxes to the other Roboflow copies")
    p = sub.add_parser("studio")
    p.add_argument("--root", required=True)
    p.add_argument("--manifest")
    p.add_argument("--splits", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--all-copies", action="store_true", help="list all three Roboflow copies instead of one")
    p.add_argument("--todo", action="store_true", help="only the copies listed in review-todo.txt")
    args = parser.parse_args()
    if args.command == "review":
        print(import_review(args.export, transfer=not args.no_transfer))
        return
    if args.command == "studio":
        print(f"{studio(args.root, args.manifest, args.splits, args.out, one_copy=not args.all_copies, todo=args.todo)} tasks -> {args.out}")
        return
    teacher = Teacher(args.teacher, args.imgsz, args.device)
    if args.coco != "none" and not teacher.coco:
        teacher = HybridTeacher(teacher, Teacher(args.coco, args.imgsz, args.device), args.coco_classes)
    if args.command == "label":
        print(json.dumps(label(args.root, teacher, args.overwrite), indent=2))
    else:
        report = check(teacher, args.split_file, args.split)
        text = json.dumps(report, indent=2)
        print(text)
        if args.output:
            cfg.resolve(args.output).write_text(text + "\n")


if __name__ == "__main__":
    main()
