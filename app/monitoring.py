"""Saves every prediction request and calculates the numbers for the monitoring page.

Each request is one row in a SQLite file, failed ones too. We use SQLite because it needs no server,
keeps the data after a restart and can handle parallel requests. With a JSON or CSV file we would
have to do the locking ourselves.

Requests that FastAPI rejects before the endpoint runs (status 422, e.g. no file) are missing here.
Set ADAS_MONITORING_DB to use another file than runs/monitoring/requests.db.
"""
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from statistics import fmean

from src.detector import config as cfg

DEFAULT_DATABASE = "runs/monitoring/requests.db"
TABLE = """
    CREATE TABLE IF NOT EXISTS requests (
        id INTEGER PRIMARY KEY,
        time TEXT NOT NULL,
        model TEXT NOT NULL,
        status INTEGER NOT NULL,   -- HTTP status, 200 for success
        api_ms REAL NOT NULL,
        inference_ms REAL,         -- NULL if the request failed
        objects INTEGER NOT NULL,
        classes TEXT NOT NULL,     -- JSON list, one entry per detected object
        confidences TEXT NOT NULL  -- JSON list in the same order
    )
"""


def connect():
    """Open the database. File and table are created on first use."""
    path = cfg.resolve(os.environ.get("ADAS_MONITORING_DB", DEFAULT_DATABASE))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(TABLE)
    return connection


def record(model, status, api_ms, result=None):
    """Save one request. result is what the detector returned, or None if the request failed."""
    detections = result["detections"] if result else []
    row = (
        datetime.now().astimezone().isoformat(timespec="seconds"),
        model,
        status,
        api_ms,
        result["inference_ms"] if result else None,
        len(detections),
        json.dumps([found["class_name"] for found in detections]),
        json.dumps([found["confidence"] for found in detections]),
    )
    with closing(connect()) as connection, connection:
        connection.execute(
            "INSERT INTO requests (time, model, status, api_ms, inference_ms, objects, classes, confidences) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)


def read_requests():
    """All recorded requests as dicts, oldest first."""
    with closing(connect()) as connection:
        rows = [dict(row) for row in connection.execute("SELECT * FROM requests ORDER BY id")]
    for row in rows:
        row["classes"] = json.loads(row["classes"])
        row["confidences"] = json.loads(row["confidences"])
    return rows


def mean(values, digits=2):
    """Rounded mean, or None for an empty list."""
    values = list(values)
    return round(fmean(values), digits) if values else None


def summarise_classes(requests):
    """Number of detections and mean confidence per class, most frequent class first."""
    scores = defaultdict(list)
    for request in requests:
        for name, confidence in zip(request["classes"], request["confidences"]):
            scores[name].append(confidence)
    ranked = sorted(scores.items(), key=lambda item: -len(item[1]))
    return {name: {"count": len(values), "mean_confidence": mean(values, 4)} for name, values in ranked}


def summary(recent=0):
    """Key figures over all requests, and the last ones if recent is set.

    The means only use successful requests. A rejected file is answered right away and would make
    the service look faster than it is.
    """
    requests = read_requests()
    successful = [request for request in requests if request["status"] == 200]
    return {
        "requests": {"total": len(requests), "successful": len(successful),
                     "failed": len(requests) - len(successful)},
        "processed_images": len(successful),
        "detected_objects": sum(request["objects"] for request in successful),
        "mean_objects_per_image": mean(request["objects"] for request in successful),
        "mean_inference_ms": mean(request["inference_ms"] for request in successful),
        "mean_api_ms": mean(request["api_ms"] for request in successful),
        "mean_confidence": mean((score for request in successful for score in request["confidences"]), 4),
        "classes": summarise_classes(successful),
        "recent": requests[-recent:] if recent else [],
    }
