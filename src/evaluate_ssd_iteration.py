"""Compare the previous and top-down SSD on identical KITTI drives."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torchvision.ops import box_iou

from .compare_kitti import DISPLAY_SCORE, TIMED_IMAGES, benchmark
from .kitti import CLASSES, ROOT
from .kitti_cnn import Scenes, evaluate_predictions, load_detector, read_splits


class WidthRecall:
    """One-to-one, class-correct matches at IoU 0.5 and the display threshold."""

    def __init__(self, threshold=DISPLAY_SCORE, collect_false_scores=False):
        self.threshold = threshold
        self.false_scores = [] if collect_false_scores else None
        self.reference = Counter()
        self.matched = Counter()
        self.false_positives = 0

    def update(self, predictions, targets):
        for pred, target in zip(predictions, targets):
            valid = ~target["iscrowd"]
            boxes, labels = target["boxes"][valid], target["labels"][valid]
            buckets = [(CLASSES[label - 1], "under_16" if width < 16 else "at_least_16")
                       for label, width in zip(labels.tolist(), (boxes[:, 2] - boxes[:, 0]).tolist())]
            self.reference.update(buckets)
            keep = pred["scores"] >= self.threshold
            ious = box_iou(pred["boxes"][keep], boxes)
            ious[pred["labels"][keep, None] != labels] = -1
            remaining = torch.ones(int(keep.sum()), dtype=torch.bool)
            if buckets:
                for index in pred["scores"][keep].argsort(descending=True):
                    value, match = ious[index].max(0)
                    if value >= 0.5:
                        self.matched[buckets[match.item()]] += 1
                        remaining[index] = False
                        ious[:, match] = -1

            # COCO crowd matching ignores unmatched detections sufficiently inside DontCare.
            candidates = pred["boxes"][keep][remaining]
            crowd = target["boxes"][~valid]
            corner1 = torch.maximum(candidates[:, None, :2], crowd[:, :2])
            corner2 = torch.minimum(candidates[:, None, 2:], crowd[:, 2:])
            intersection = (corner2 - corner1).clamp(min=0).prod(-1)
            area = (candidates[:, 2:] - candidates[:, :2]).prod(-1).clamp_min(1e-8)
            same_class = pred["labels"][keep][remaining, None] == target["labels"][~valid]
            ignored = ((intersection / area[:, None] >= 0.5) & same_class).any(1)
            self.false_positives += (~ignored).sum().item()
            if self.false_scores is not None:
                self.false_scores.extend(pred["scores"][keep][remaining][~ignored].tolist())

    def rows(self):
        return [{"class": c, "width_px": width, "matched": self.matched[c, width],
                 "reference": count} for (c, width), count in sorted(self.reference.items())]


@torch.inference_mode()
def compare(candidate, output, previous=ROOT / "models/kitti-ssd-pyramid.pt"):
    torch.set_num_threads(5)
    base, extra = read_splits()
    paths = {"Previous": previous, "Pyramid": candidate}
    models = {name: load_detector(path) for name, path in paths.items()}
    results = {name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "display_threshold": models[name].display_threshold,
                      "parameters": sum(p.numel() for p in models[name].parameters()),
                      "checkpoint_bytes": path.stat().st_size} for name, path in paths.items()}
    input_sizes = {name: model.transform.fixed_size for name, model in models.items()}
    for split in ("val", "holdout"):
        for name, model in models.items():
            scenes = Scenes(base[split] + extra[split], size=input_sizes[name])
            recall = WidthRecall(model.display_threshold)
            scores, _ = evaluate_predictions(model, scenes, observe=recall.update)
            results[name][split] = {"images": len(scenes), "scores": scores, "recall": recall.rows()}
            results[name][split]["false_positives_at_display_score"] = recall.false_positives
            print(f"{split} {name}: mAP {scores['mAP']:.4f}", flush=True)
            if split == "val" and name == "Pyramid":
                ablated = load_detector(candidate)
                for projection in ablated.backbone.projections:
                    projection.weight.zero_()
                scores, _ = evaluate_predictions(ablated, scenes)
                results[name]["val_without_projections"] = scores

    for model in models.values():
        model.score_thresh = model.display_threshold
    ids = (base["holdout"] + extra["holdout"])[:TIMED_IMAGES]
    times = benchmark(models, ids, input_sizes)
    output.mkdir(parents=True, exist_ok=True)
    times.to_csv(output / "timings.csv", index=False)
    for (name, batch), group in times.groupby(["model", "batch"]):
        results[name].setdefault("timing", {})[str(batch)] = {
            "p50_ms": group.ms.median(), "p95_ms": group.ms.quantile(0.95),
            "images_per_second": len(group) * batch * 1000 / group.ms.sum()}
    (output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/kitti-ssd-resolution.pt")
    parser.add_argument("--previous", type=Path, default=ROOT / "models/kitti-ssd-pyramid.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/kitti/ssd-resolution-evaluation")
    args = parser.parse_args()
    compare(args.checkpoint, args.output, args.previous)
