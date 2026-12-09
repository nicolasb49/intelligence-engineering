"""Paths, classes and Label Studio conversions for the Daimler truck self-training task."""
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data/raw/daimler/images"
WORK = ROOT / "data/daimler"
MANUAL = WORK / "manual-50.json"
PRELABELS = WORK / "prelabels-249.json"
CORRECTED = WORK / "corrected-249.json"

# Project classes. Vans and passenger cars form one class "Car": COCO only knows "car",
# and the hand-labelled images contain 25 vans but a single passenger car.
CLASSES = ("Car", "truck", "bus", "pedestrian", "cyclist", "motorcycle")
# Labels that still exist in the Label Studio project but are merged on reading.
MERGED = {"van": "Car"}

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
    """Convert a Label Studio rectangle result into (project class, pixel box)."""
    v, w, h = result["value"], result["original_width"], result["original_height"]
    label = v["rectanglelabels"][0]
    x1, y1 = v["x"] * w / 100, v["y"] * h / 100
    return MERGED.get(label, label), (x1, y1, x1 + v["width"] * w / 100, y1 + v["height"] * h / 100)


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(predicted, reference, threshold=0.5):
    """Greedily pair predicted and reference (label, box) objects by IoU, ignoring the class.

    Returns the matched index pairs, the unmatched predictions (false positives)
    and the unmatched references (missed objects).
    """
    pairs = sorted(((iou(p[1], r[1]), i, j) for i, p in enumerate(predicted)
                    for j, r in enumerate(reference)), reverse=True)
    used_p, used_r, matched = set(), set(), []
    for value, i, j in pairs:
        if value < threshold:
            break
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        matched.append((i, j))
    false_positives = [i for i in range(len(predicted)) if i not in used_p]
    missed = [j for j in range(len(reference)) if j not in used_r]
    return matched, false_positives, missed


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


def slim_database(db_path, project_id=1):
    """Same as slim_export, but read straight from the Label Studio SQLite database (read-only)."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT t.id, t.data, f.file, c.result, c.lead_time FROM task t"
        " JOIN task_completion c ON c.task_id = t.id AND c.was_cancelled = 0"
        " LEFT JOIN data_import_fileupload f ON f.id = t.file_upload_id"
        " WHERE t.project_id = ? ORDER BY t.id", (project_id,)).fetchall()
    predictions = {}
    for task_id, result in db.execute(
            "SELECT task_id, result FROM prediction WHERE project_id = ?", (project_id,)):
        predictions.setdefault(task_id, []).extend(json.loads(result))
    db.close()
    tasks = []
    for task_id, data, upload, result, lead_time in rows:
        task = {"data": json.loads(data), "file_upload": upload or ""}
        tasks.append({
            "filename": original_name(task),
            "labels": [r for r in json.loads(result) if r["type"] == "rectanglelabels"],
            "predictions": predictions.get(task_id, []),
            "lead_time_s": lead_time,
        })
    return sorted(tasks, key=lambda t: t["filename"])
