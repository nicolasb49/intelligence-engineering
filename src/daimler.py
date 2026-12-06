"""Paths, classes and Label Studio conversions for the Daimler truck self-training task."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data/raw/daimler/images"
WORK = ROOT / "data/daimler"
MANUAL = WORK / "manual-50.json"
PRELABELS = WORK / "prelabels-249.json"

# Same names and order as the RectangleLabels in the Label Studio project.
CLASSES = ("Car", "truck", "bus", "van", "pedestrian", "cyclist", "motorcycle")

# Label Studio serves local files relative to LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT,
# which points at data/raw (see the label-studio alias in ~/.zshrc).
LOCAL_FILES_URL = "/data/local-files/?d=daimler/images/{}"

# Uploads through the Label Studio UI get an 8-character hash prefix: "f993814f-frame_25_png...".
UPLOAD_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def original_name(task):
    """Return the dataset filename of a Label Studio task, whether uploaded or served locally."""
    if task["data"].get("filename"):
        return task["data"]["filename"]
    return UPLOAD_PREFIX.sub("", Path(task["file_upload"]).name)


def to_label_studio(label, box, width, height, score=None):
    """Convert a pixel box (x1, y1, x2, y2) into a Label Studio rectangle result."""
    x1, y1, x2, y2 = box
    result = {
        "from_name": "label", "to_name": "image", "type": "rectanglelabels",
        "original_width": width, "original_height": height, "image_rotation": 0,
        "value": {"x": 100 * x1 / width, "y": 100 * y1 / height,
                  "width": 100 * (x2 - x1) / width, "height": 100 * (y2 - y1) / height,
                  "rotation": 0, "rectanglelabels": [label]},
    }
    if score is not None:
        result["score"] = round(float(score), 4)
    return result


def from_label_studio(result):
    """Convert a Label Studio rectangle result into (label, pixel box)."""
    v, w, h = result["value"], result["original_width"], result["original_height"]
    x1, y1 = v["x"] * w / 100, v["y"] * h / 100
    return v["rectanglelabels"][0], (x1, y1, x1 + v["width"] * w / 100, y1 + v["height"] * h / 100)


def slim_export(path):
    """Keep only what the analysis needs from a Label Studio JSON export (no user details)."""
    tasks = []
    for task in json.loads(Path(path).read_text()):
        annotation = next(a for a in task["annotations"] if not a["was_cancelled"])
        tasks.append({
            "filename": original_name(task),
            "labels": [r for r in annotation["result"] if r["type"] == "rectanglelabels"],
            "predictions": [r for p in task.get("predictions", []) for r in p["result"]],
            "lead_time_s": annotation["lead_time"],
        })
    return sorted(tasks, key=lambda t: t["filename"])
