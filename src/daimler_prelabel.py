"""Pre-label the unlabelled Daimler images with COCO YOLOv8n for import into Label Studio.

    python -m src.daimler_prelabel --manual-export <Label Studio JSON export of the 50 manual images>

Writes data/daimler/manual-50.json (the manual labels, slimmed) and
data/daimler/prelabels-249.json (Label Studio tasks with YOLO predictions).
"""
import argparse
import json

from PIL import Image
from ultralytics import YOLO

from .daimler import (CLASSES, IMAGES, LOCAL_FILES_URL, MANUAL, PRELABELS, ROOT,
                      slim_export, to_label_studio)

WEIGHTS = ROOT / "models/yolov8n.pt"  # COCO-pretrained, no Daimler data seen
MODEL_VERSION = "yolov8n-coco"
CONFIDENCE = 0.25  # Ultralytics default
IMAGE_SIZE = 640  # the 320 px images are upscaled so that small road users stay detectable

# COCO classes that map directly onto a project class.
DIRECT = {"car": "Car", "truck": "truck", "bus": "bus", "person": "pedestrian"}
# A person riding one of these vehicles becomes one box around rider and vehicle,
# matching how cyclists were labelled by hand (wider boxes than pedestrians).
RIDDEN = {"bicycle": "cyclist", "motorcycle": "motorcycle"}
RIDER_OVERLAP = 0.3  # intersection relative to the smaller box


def overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller


def to_project_classes(detections):
    """Map (coco_name, confidence, box) detections onto the seven project classes."""
    persons = [d for d in detections if d[0] == "person"]
    vehicles = [d for d in detections if d[0] in RIDDEN]
    pairs = sorted(((overlap(p[2], v[2]), i, j) for i, p in enumerate(persons)
                    for j, v in enumerate(vehicles)), reverse=True)
    riders, ridden, objects = set(), set(), []
    for score, i, j in pairs:
        if score < RIDER_OVERLAP:
            break
        if i in riders or j in ridden:
            continue
        riders.add(i)
        ridden.add(j)
        (_, p_conf, p), (name, v_conf, v) = persons[i], vehicles[j]
        union = (min(p[0], v[0]), min(p[1], v[1]), max(p[2], v[2]), max(p[3], v[3]))
        objects.append((RIDDEN[name], min(p_conf, v_conf), union))
    for i, (_, conf, box) in enumerate(persons):
        if i not in riders:
            objects.append(("pedestrian", conf, box))
    for j, (name, conf, box) in enumerate(vehicles):
        # A bicycle without rider is parked and not a road user; a lone motorcycle still is.
        if j not in ridden and name == "motorcycle":
            objects.append(("motorcycle", conf, box))
    objects += [(DIRECT[name], conf, box) for name, conf, box in detections
                if name in DIRECT and name != "person"]
    assert all(label in CLASSES for label, _, _ in objects)
    return objects


def prelabel(paths):
    model = YOLO(WEIGHTS)
    tasks = []
    for path in paths:
        result = model.predict(path, imgsz=IMAGE_SIZE, conf=CONFIDENCE, device="cpu",
                               verbose=False)[0]
        detections = [(model.names[int(c)], float(s), tuple(b.tolist()))
                      for c, s, b in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)]
        objects = to_project_classes(detections)
        with Image.open(path) as image:
            width, height = image.size
        results = [to_label_studio(label, box, width, height, score)
                   for label, score, box in objects]
        tasks.append({
            "data": {"image": LOCAL_FILES_URL.format(path.name), "filename": path.name},
            "predictions": [{
                "model_version": MODEL_VERSION,
                "score": round(sum(r["score"] for r in results) / len(results), 4) if results else 0,
                "result": results,
            }],
        })
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manual-export", help="Label Studio JSON export of the manual images")
    args = parser.parse_args()
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    if args.manual_export:
        MANUAL.write_text(json.dumps(slim_export(args.manual_export), indent=1) + "\n")
    labelled = {task["filename"] for task in json.loads(MANUAL.read_text())}
    unlabelled = sorted(p for p in IMAGES.glob("*.jpg") if p.name not in labelled)
    tasks = prelabel(unlabelled)
    PRELABELS.write_text(json.dumps(tasks, indent=1) + "\n")
    boxes = sum(len(t["predictions"][0]["result"]) for t in tasks)
    print(f"{len(labelled)} manual images, {len(tasks)} pre-labelled images with {boxes} boxes "
          f"-> {PRELABELS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
