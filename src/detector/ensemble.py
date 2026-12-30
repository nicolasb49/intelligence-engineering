"""Score several detectors alone and combined (bagging ensemble), all with the same code.

    python -m src.detector.ensemble --config configs/detector/dt-v2v3.yaml --split val \\
        --baseline runs/detector/d-baseline --members runs/detector/d-bag1 runs/detector/d-bag2 runs/detector/d-bag3

Members and baseline are run folders of src.detector.train or plain .pt files, so any Ultralytics
detector can be put in later. Every model predicts every image once (score >= 0.001, its own NMS).
The member predictions are then fused per image:

- nms: all member boxes together, class-wise NMS (torchvision.ops.batched_nms); the strongest box
  of a cluster survives with its score.
- wbf: Weighted Boxes Fusion (pip install ensemble-boxes); overlapping boxes are averaged, weighted
  by score. A box only one of three members found keeps a third of its score.

Single models and fusions are scored by evaluate.py (mAP, precision/recall at the application
threshold, intervals over image groups), so the rows of the table are comparable. Latency per image
is the median over the split; for an ensemble it is the time of all members one after another plus
the fusion, as it would run on one device in the vehicle.

Each fusion is logged as its own MLflow run (tag role=ensemble). With --log-singles the scores of
baseline and members are added to their own training runs as <split>/... metrics.
The test split needs --final and is meant for the one comparison after training, not for tuning.
"""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from . import config as cfg
from .data import assign, read_manifest
from .evaluate import (IOU_THRESHOLDS, MAX_DETECTIONS, average_precision, draw_errors, flat_metrics, intervals,
                       match, operating_point, predict, refuse_seen_images)
from .infer import default_device, md5

FUSIONS = ("nms", "wbf")


def resolve_model(path):
    """(name, weights, MLflow run id or None) for a run folder or a checkpoint."""
    path = cfg.resolve(path)
    if path.is_dir():
        state = path / "mlflow_run.json"
        run_id = json.loads(state.read_text())["run_id"] if state.exists() else None
        return path.name, path / "weights/best.pt", run_id
    return path.stem, path, None


def with_matches(record, pred_cls, conf, boxes):
    order = np.argsort(-conf, kind="stable")[:MAX_DETECTIONS]
    fused = {**record, "pred_cls": pred_cls[order].astype(int), "conf": conf[order].astype(np.float32),
             "pred_boxes": boxes[order].astype(np.float32).reshape(-1, 4)}
    fused["tp"] = match(fused["pred_boxes"], fused["pred_cls"], fused["true_boxes"], fused["true_cls"],
                        IOU_THRESHOLDS) >= 0
    return fused


def fuse_nms(records, iou):
    """Class-wise NMS over the boxes of all members of one image."""
    boxes = np.concatenate([r["pred_boxes"] for r in records])
    conf = np.concatenate([r["conf"] for r in records])
    pred_cls = np.concatenate([r["pred_cls"] for r in records])
    if not len(boxes):
        return with_matches(records[0], pred_cls, conf, boxes)
    keep = batched_nms(torch.as_tensor(boxes), torch.as_tensor(conf), torch.as_tensor(pred_cls), iou).numpy()
    return with_matches(records[0], pred_cls[keep], conf[keep], boxes[keep])


def fuse_wbf(records, iou, size):
    """Weighted Boxes Fusion; boxes are normalised to 0..1 for ensemble-boxes and scaled back."""
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError as error:
        raise SystemExit("WBF needs the package ensemble-boxes: pip install ensemble-boxes") from error
    width, height = size
    scale = np.array([width, height, width, height], np.float32)
    boxes = [np.clip(r["pred_boxes"] / scale, 0, 1).tolist() for r in records]
    if not any(boxes):
        return with_matches(records[0], np.zeros(0, int), np.zeros(0, np.float32), np.zeros((0, 4), np.float32))
    fused, conf, labels = weighted_boxes_fusion(boxes, [r["conf"].tolist() for r in records],
                                                [r["pred_cls"].tolist() for r in records],
                                                iou_thr=iou, skip_box_thr=0.001)
    return with_matches(records[0], np.asarray(labels, int), np.asarray(conf, np.float32),
                        np.asarray(fused, np.float32).reshape(-1, 4) * scale)


def report_of(name, records, config, split, groups, extra=None, device=""):
    data, settings = config["data"], config["evaluate"]
    classes = list(data["classes"])
    point, errors = operating_point(records, classes, settings["conf"])
    times = [r["ms"] for r in records]
    report = {"model": name, "split": split, "split_file": data["split"], "images": len(records),
              "metrics": average_precision(records, classes, settings["core_classes"]),
              "interval_95": intervals(records, groups, classes, settings["core_classes"], settings["bootstrap"]),
              "operating_point": point,
              "latency_ms": {"device": str(device), "median": statistics.median(times),
                             "p95": float(np.percentile(times, 95))}, **(extra or {})}
    return report, errors


def run(config, members, baseline=None, split="val", fusions=("nms",), fusion_iou=None, device=None,
        run_name=None, log_singles=False, log=True):
    """Score baseline, members and their fusions on one split. Returns {row name: report}."""
    data, settings = config["data"], config["evaluate"]
    classes = list(data["classes"])
    items = assign(data)[split]
    groups = {key: row["group"] for key, row in read_manifest(data["split"]).items()}
    device = device or default_device()
    fusion_iou = fusion_iou or settings["iou"]
    models = [("baseline", baseline)] * bool(baseline) + [(f"member{i + 1}", m) for i, m in enumerate(members)]
    predictions, info = {}, {}
    for role, path in models:
        name, weights, run_id = resolve_model(path)
        refuse_seen_images(weights, items, split)
        records = predict(YOLO(str(weights)), items, classes, imgsz=config["train"]["imgsz"], device=device,
                          nms_iou=settings["iou"])
        predictions[role] = records
        info[role] = {"name": name, "weights": cfg.relative(weights), "md5": md5(weights), "run_id": run_id}
        print(f"{role} ({name}): {len(records)} images predicted", flush=True)

    rows, errors = {}, {}
    for role in predictions:
        rows[role], errors[role] = report_of(info[role]["name"], predictions[role], config, split, groups,
                                             {"role": role, **info[role]}, device)
    member_roles = [r for r in predictions if r.startswith("member")]
    for fusion in fusions if len(member_roles) > 1 else ():
        fused = []
        for i in range(len(items)):
            parts = [predictions[r][i] for r in member_roles]
            start = perf_counter()
            if fusion == "nms":
                record = fuse_nms(parts, fusion_iou)
            else:
                record = fuse_wbf(parts, fusion_iou, items_size(items[i]))
            # latency: all members one after another, plus the fusion
            record["ms"] = sum(p["ms"] for p in parts) + (perf_counter() - start) * 1000
            fused.append(record)
        role = f"ensemble_{fusion}"
        rows[role], errors[role] = report_of(role, fused, config, split, groups, {
            "role": role, "fusion": fusion, "fusion_iou": fusion_iou,
            "members": [info[r] for r in member_roles]}, device)

    table = comparison(rows, split, device)
    print(table)
    out = cfg.ROOT / "runs/detector/ensemble" / (run_name or "ensemble") / split
    out.mkdir(parents=True, exist_ok=True)
    (out / f"comparison_{split}.md").write_text(table)
    (out / f"reports_{split}.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
    for role, error in errors.items():
        draw_errors(error, classes, out / f"errors_{role}.jpg")
    if log:
        log_runs(config, rows, out, split, run_name, info, log_singles)
    return rows


def items_size(item):
    from PIL import Image

    with Image.open(item.path) as image:
        return image.size


def comparison(rows, split, device):
    """Markdown table of the deliverables: precision, recall, mAP50, mAP50-95, latency."""
    lines = [f"Split `{split}`, {next(iter(rows.values()))['images']} images, device {device}. "
             "Precision and recall at the application threshold (confidence 0.25, IoU 0.5).\n",
             "| Model | Precision | Recall | mAP50 | mAP50-95 | mAP50-95 core [95 % interval] | Latency ms/image |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for role, report in rows.items():
        m, p, interval = report["metrics"], report["operating_point"], report["interval_95"]
        core = f"{m.get('mAP50-95_core', float('nan')):.3f}"
        if "mAP50-95_core" in interval:
            core += f" [{interval['mAP50-95_core'][0]:.3f}, {interval['mAP50-95_core'][1]:.3f}]"
        label = role if role == report["model"] else f"{role} ({report['model']})"
        lines.append(f"| {label} | {p['precision']:.3f} | {p['recall']:.3f} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f} "
                     f"| {core} | {report['latency_ms']['median']:.1f} |")
    return "\n".join(lines) + "\n"


def log_runs(config, rows, out, split, run_name, info, log_singles):
    import mlflow

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    experiment = mlflow.set_experiment(config["mlflow"]["experiment"])
    tags = {k: str(v) for k, v in (config.get("tags") or {}).items() if k != "role"}
    for role, report in rows.items():
        metrics = flat_metrics(report)
        if role.startswith("ensemble"):
            with mlflow.start_run(run_name=f"{run_name or 'ensemble'}-{role.split('_')[1]}-{split}",
                                  experiment_id=experiment.experiment_id):
                mlflow.set_tags({**tags, "role": "ensemble", "fusion": report["fusion"], "split_eval": split})
                mlflow.log_params({"fusion": report["fusion"], "fusion_iou": report["fusion_iou"], "split_eval": split,
                                   "n_members": len(report["members"]), f"n_{split}_images": report["images"],
                                   "split_file": report["split_file"],
                                   "eval_labels": "pseudo (unreviewed)" if (config["data"].get("pseudo_eval") or {}).get("allowed")
                                   else "reviewed",
                                   **{f"member{i + 1}_run": m["run_id"] or m["weights"]
                                      for i, m in enumerate(report["members"])},
                                   **({"baseline_run": info["baseline"]["run_id"]} if "baseline" in info else {})})
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(out / f"comparison_{split}.md"))
                mlflow.log_artifact(str(out / f"reports_{split}.json"))
                if (out / f"errors_{role}.jpg").exists():
                    mlflow.log_artifact(str(out / f"errors_{role}.jpg"))
        elif log_singles and info[role]["run_id"]:
            with mlflow.start_run(run_id=info[role]["run_id"]):
                mlflow.log_metrics(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True, help="config of the dataset and the evaluation settings")
    parser.add_argument("--members", nargs="+", required=True, help="run folders or .pt files")
    parser.add_argument("--baseline", help="run folder or .pt file of the single model to compare with")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final", action="store_true", help="confirm that training is finished (needed for test)")
    parser.add_argument("--fusion", nargs="+", choices=FUSIONS, default=["nms"])
    parser.add_argument("--fusion-iou", type=float, help="IoU threshold of the fusion (default: evaluate.iou)")
    parser.add_argument("--device")
    parser.add_argument("--run-name", help="MLflow run name prefix and output folder")
    parser.add_argument("--log-singles", action="store_true", help="add the scores to the members' MLflow runs")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split is for the one comparison after training: add --final")
    config = cfg.load(args.config, args.set)
    config.get("data", {}).pop("bootstrap", None)  # the evaluation never depends on a member's sample
    run(config, args.members, args.baseline, args.split, args.fusion, args.fusion_iou, args.device, args.run_name,
        args.log_singles, not args.no_mlflow)


if __name__ == "__main__":
    main()
