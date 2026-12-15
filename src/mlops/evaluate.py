"""One evaluation for every model: anything that turns an image into boxes can be scored.

A *detector* is any callable

    detector(image_path) -> (boxes, scores, labels)

boxes: N x 4 in pixels (x1, y1, x2, y2), scores: N, labels: N class indices of the dataset
(0 .. len(classes)-1). numpy arrays, torch tensors or lists are fine. Ready-made detectors for
YOLO and torchvision are in src/mlops/adapters; for your own model write a small function.

    evaluate.detection(detector, data, run=run)                 # logs into the run
    evaluate.ensemble([d1, d2, d3], data, cfg, fusion="nms")    # own run, variant <name>-ensemble-nms

Logged metrics (same names for every model, so compare.table works across models):
    <split>/mAP50, <split>/mAP50-95          torchmetrics MeanAveragePrecision (COCO-style)
    <split>/precision, <split>/recall        at score >= pr_conf, IoU >= pr_iou, class-aware
    <split>/AP50_<class>                     per class
    <split>/latency_ms, latency_ms           median time per image, batch 1, after warm-up
"""
import statistics
from pathlib import Path
from time import perf_counter

from .config import DEFAULTS

FUSIONS = ("none", "nms", "wbf")


def _settings(cfg=None, **overrides):
    settings = dict(DEFAULTS["evaluate"])
    if cfg:
        settings.update(cfg.get("evaluate", {}))
    settings.update({k: v for k, v in overrides.items() if v is not None})
    return settings


def detection(detector, dataset, splits=None, run=None, cfg=None, **options):
    """Score one detector on the given splits (default: cfg/DEFAULTS evaluate.splits present in
    the dataset) and log the metrics into `run` if given. Returns the metrics dict."""
    settings = _settings(cfg, **options)
    splits = [s for s in (splits or settings["splits"]) if dataset.samples(s)]
    metrics = {}
    for split in splits:
        metrics.update(score([detector], dataset, split, fusion="none", **_score_args(settings)))
    if splits:
        metrics["latency_ms"] = metrics[f"{splits[-1]}/latency_ms"]
    if run is not None:
        run.log_metrics(metrics)
        run.set_tags(evaluated_splits=",".join(splits))
    _print(getattr(run, "name", "detector"), metrics, splits)
    return metrics


def ensemble(detectors, dataset, cfg, fusion="nms", splits=None, name=None, members=None, **options):
    """Fuse several detectors and log the result as its own run (variant = name).
    members: the runs of the single models, stored as tag for traceability."""
    from . import tracking
    if fusion not in ("nms", "wbf"):
        raise ValueError("ensemble fusion must be 'nms' or 'wbf'")
    settings = _settings(cfg, **options)
    name = name or f"{cfg['name']}-ensemble-{fusion}"
    splits = [s for s in (splits or settings["splits"]) if dataset.samples(s)]
    params = {"fusion": fusion, "n_models": len(detectors), "fusion_iou": settings.get("fusion_iou", 0.55)}
    tags = {"ensemble_members": ",".join(m.run_id for m in members)} if members else {}
    with tracking.start(cfg, dataset, model=f"ensemble-{fusion}", params=params, variant=name, tags=tags,
                        trained_on_dataset=False) as run:
        metrics = {}
        for split in splits:
            metrics.update(score(detectors, dataset, split, fusion=fusion, **_score_args(settings)))
        metrics["latency_ms"] = metrics[f"{splits[-1]}/latency_ms"]
        run.log_metrics(metrics)
    _print(name, metrics, splits)
    return run


def _score_args(settings):
    keys = ("pr_conf", "pr_iou", "warmup", "fusion_iou", "max_det")
    return {k: settings[k] for k in keys if k in settings}


def _print(name, metrics, splits):
    parts = [f"{s} mAP50 {metrics[f'{s}/mAP50']:.3f}" for s in splits]
    print(f"{name}: " + ", ".join(parts) + f", {metrics.get('latency_ms', float('nan')):.1f} ms/Bild")


def score(detectors, dataset, split, fusion="none", pr_conf=0.25, pr_iou=0.5, warmup=5, fusion_iou=0.55,
          max_det=100):
    """Run the detectors over one split, fuse, and score against the dataset's labels."""
    import torch
    from PIL import Image
    from torchmetrics.detection import MeanAveragePrecision

    if fusion not in FUSIONS:
        raise ValueError(f"fusion must be one of {FUSIONS}")
    if fusion == "none" and len(detectors) != 1:
        raise ValueError("fusion='none' needs exactly one detector")
    samples = list({s.key: s for s in dataset.samples(split)}.values())   # unique images
    for detector in detectors:
        for sample in samples[:warmup]:
            detector(sample.image)

    # COCO standard: at most 100 detections per image are scored (max_det), like most papers.
    coco = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    at50 = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", iou_thresholds=[0.5], class_metrics=True)
    for metric in (coco, at50):
        metric.warn_on_many_detections = False
    times, tp, fp, fn = [], 0, 0, 0
    for sample in samples:
        with Image.open(sample.image) as image:
            size = image.size
        start = perf_counter()
        outputs = [_as_prediction(detector(sample.image)) for detector in detectors]
        boxes, scores, labels = _fuse(outputs, fusion, fusion_iou, max_det, size)
        times.append((perf_counter() - start) * 1000)
        truth_boxes, truth_labels = (torch.as_tensor(x) for x in dataset.targets(sample))
        prediction = [{"boxes": boxes, "scores": scores, "labels": labels}]
        truth = [{"boxes": truth_boxes, "labels": truth_labels}]
        coco.update(prediction, truth)
        at50.update(prediction, truth)
        keep = scores >= pr_conf
        t, f, n = _match(boxes[keep], labels[keep], truth_boxes, truth_labels, pr_iou)
        tp, fp, fn = tp + t, fp + f, fn + n
    overall, per_class = coco.compute(), at50.compute()
    metrics = {f"{split}/mAP50": float(overall["map_50"]), f"{split}/mAP50-95": float(overall["map"]),
               f"{split}/precision": tp / (tp + fp) if tp + fp else 0.0,
               f"{split}/recall": tp / (tp + fn) if tp + fn else 0.0,
               f"{split}/latency_ms": statistics.median(times) if times else float("nan")}
    class_ids = per_class["classes"].reshape(-1).tolist()
    values = per_class["map_per_class"].reshape(-1).tolist()
    for class_id, value in zip(class_ids, values):
        if value >= 0:                                      # -1: class absent in labels and predictions
            metrics[f"{split}/AP50_{dataset.classes[int(class_id)]}"] = value
    return metrics


def _as_prediction(output):
    """Accept (boxes, scores, labels) or a dict with these keys; return float/long tensors."""
    import torch
    if isinstance(output, dict):
        output = (output["boxes"], output["scores"], output["labels"])
    boxes, scores, labels = output
    return (torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4).cpu(),
            torch.as_tensor(scores, dtype=torch.float32).reshape(-1).cpu(),
            torch.as_tensor(labels, dtype=torch.long).reshape(-1).cpu())


def _fuse(outputs, fusion, iou, max_det, size):
    import torch
    import torchvision

    if fusion == "none":
        boxes, scores, labels = outputs[0]
        order = scores.argsort(descending=True)[:max_det]
        return boxes[order], scores[order], labels[order]
    boxes = torch.cat([o[0] for o in outputs])
    scores = torch.cat([o[1] for o in outputs])
    labels = torch.cat([o[2] for o in outputs])
    if fusion == "nms":
        keep = torchvision.ops.batched_nms(boxes, scores, labels, iou)[:max_det]
        return boxes[keep], scores[keep], labels[keep]
    from ensemble_boxes import weighted_boxes_fusion    # pip install ensemble-boxes
    width, height = size
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        [(o[0] / scale).clamp(0, 1).tolist() for o in outputs], [o[1].tolist() for o in outputs],
        [o[2].tolist() for o in outputs], iou_thr=iou, skip_box_thr=0.0)
    fused_scores = torch.as_tensor(fused_scores, dtype=torch.float32).reshape(-1)
    order = fused_scores.argsort(descending=True)[:max_det]
    return (torch.as_tensor(fused_boxes, dtype=torch.float32).reshape(-1, 4)[order] * scale,
            fused_scores[order], torch.as_tensor(fused_labels).long().reshape(-1)[order])


def _match(boxes, labels, truth_boxes, truth_labels, iou_threshold):
    """Greedy class-aware matching in score order: true positives, false positives, misses."""
    import torchvision
    if len(truth_boxes) == 0 or len(boxes) == 0:
        return 0, len(boxes), len(truth_boxes)
    ious = torchvision.ops.box_iou(boxes, truth_boxes)
    used, tp = set(), 0
    for i in range(len(boxes)):
        best, best_j = iou_threshold, None
        for j in range(len(truth_boxes)):
            if j not in used and labels[i] == truth_labels[j] and ious[i, j] >= best:
                best, best_j = float(ious[i, j]), j
        if best_j is not None:
            used.add(best_j)
            tp += 1
    return tp, len(boxes) - tp, len(truth_boxes) - tp


def latency(detector, images, warmup=5):
    """Median/mean/p95 time per image of any detector (for a quick check outside score())."""
    images = [Path(p) for p in images]
    for image in images[:warmup]:
        detector(image)
    times = []
    for image in images:
        start = perf_counter()
        detector(image)
        times.append((perf_counter() - start) * 1000)
    return {"latency_ms": statistics.median(times), "latency_mean_ms": statistics.fmean(times),
            "latency_p95_ms": sorted(times)[int(0.95 * (len(times) - 1))]}
