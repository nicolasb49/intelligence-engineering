"""Warm-start a top-down KITTI SSD from the published class-aware checkpoint."""
import argparse
import hashlib

import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..kitti import ROOT, SPLITS_DIR
from ..kitti_cnn import HIGH_RES_SIZE, SCALES, SIZE, Scenes, TwoViewSSD, build_detector, evaluate, evaluate_predictions, load_detector, read_splits
from .refine_ssd import sampling_weights
from .ssd import train_epoch

MANIFEST = SPLITS_DIR / "kitti-ssd-additional-train.csv"
PARENT = ROOT / "models/kitti-ssd-refined.pt"
OUTPUT = ROOT / "runs/kitti/ssd-pyramid"


def expanded_training_ids():
    original = pd.concat([pd.read_csv(SPLITS_DIR / name, dtype=str) for name in
                          ("kitti-cnn-split.csv", "kitti-cnn-extension.csv")])
    extra = pd.read_csv(MANIFEST, dtype=str)
    combined = pd.concat([original, extra])
    if (not extra.split.eq("train").all() or not combined.image_id.is_unique
            or combined.duplicated(["drive", "frame"]).any()
            or combined.groupby("drive").split.nunique().max() != 1):
        raise ValueError("Invalid additional training frames or overlapping KITTI drives")
    return combined.loc[combined.split == "train", "image_id"].tolist()


def train(resolution=None, pixel_anchors=False):
    size = resolution or SIZE
    parent = ROOT / "models/kitti-ssd-pyramid.pt" if resolution else PARENT
    output = OUTPUT.with_name(f"ssd-resolution-{size[0]}") if resolution else OUTPUT
    scales = SCALES
    if pixel_anchors:
        scales = [s * SIZE[0] / size[0] for s in SCALES]
        output = output.with_name(output.name + "-pixel-anchors")
    torch.manual_seed(42)
    torch.set_num_threads(5)
    base, extra = read_splits()
    ids = expanded_training_ids()
    generator = torch.Generator().manual_seed(42)
    sampler = WeightedRandomSampler(sampling_weights(ids), len(ids), generator=generator)
    loader = DataLoader(Scenes(ids, augment=True, zoom=True, size=size), batch_size=16,
                        sampler=sampler, collate_fn=list)
    validation = Scenes(base["val"] + extra["val"], size=size)
    state = torch.load(parent, map_location="cpu", weights_only=True)
    model = build_detector("road-pyramid", size=size, scales=scales)
    # Only the first pyramid training run introduces zero-initialized projections.
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    new_weights = {f"backbone.projections.{name}" for name in model.backbone.projections.state_dict()}
    expected_missing = set() if resolution else new_weights
    if set(missing) != expected_missing or unexpected:
        raise ValueError("Parent SSD is incompatible with the top-down backbone")
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98), use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00035 if resolution else 0.00055, weight_decay=0.0005)
    epochs = 3 if resolution else 8
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00007)
    output.mkdir(parents=True, exist_ok=True)
    best = -1
    history = []
    for epoch in range(epochs + 1):
        loss = train_epoch(model, loader, optimizer, average) if epoch else None
        scores, _ = evaluate(average.module, validation)
        history.append({"epoch": epoch, "loss": loss, **scores})
        pd.DataFrame(history).to_csv(output / "validation.csv", index=False)
        if scores["mAP"] > best:
            best = scores["mAP"]
            checkpoint = {**state, "model": average.module.state_dict(), "val_map": best,
                          "architecture": "road-pyramid", "size": size, "scales": scales,
                          "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
                          "additional_split_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()}
            checkpoint["resolution_epoch" if resolution else "pyramid_epoch"] = epoch
            torch.save(checkpoint, output / "best.tmp")
            (output / "best.tmp").replace(output / "best.pt")
        if epoch:
            schedule.step()
        print(f"Epoch {epoch}: validation mAP {scores['mAP']:.4f}", flush=True)

    if resolution:
        save_two_view_checkpoint(output, validation)


def save_two_view_checkpoint(output, validation):
    """Keep the validation-selected weights and record their two-view operating mode."""
    best = output / "best.pt"
    from ..evaluate_ssd_iteration import WidthRecall

    # Select the lowest threshold which fits the deployed parent's validation false-alarm budget.
    parent = load_detector(ROOT / "models/kitti-ssd-pyramid.pt")
    baseline = WidthRecall(parent.display_threshold)
    evaluate_predictions(parent, Scenes(validation.ids, size=parent.transform.fixed_size), observe=baseline.update)
    candidate = TwoViewSSD(load_detector(best)).eval()
    operating = WidthRecall(candidate.score_thresh, collect_false_scores=True)
    scores, _ = evaluate_predictions(candidate, validation, observe=operating.update)
    false_scores = sorted(operating.false_scores, reverse=True)
    threshold = parent.display_threshold
    if len(false_scores) > baseline.false_positives:
        excluded = torch.tensor(false_scores[baseline.false_positives])
        threshold = max(threshold, torch.nextafter(excluded, torch.tensor(float("inf"))).item())
    state = torch.load(best, map_location="cpu", weights_only=True)
    state.update(flip_fusion=True, single_view_val_map=state["val_map"], val_map=scores["mAP"],
                 display_threshold=threshold, validation_false_positive_budget=baseline.false_positives)
    torch.save(state, output / "two-view.tmp")
    (output / "two-view.tmp").replace(output / "best-two-view.pt")
    print(f"{output.name}: two-view validation mAP {scores['mAP']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution-study", action="store_true",
                        help="fine-tune the published pyramid checkpoint at two input resolutions")
    if parser.parse_args().resolution_study:
        for size in (HIGH_RES_SIZE, SIZE):
            train(size)
        train(HIGH_RES_SIZE, pixel_anchors=True)
    else:
        train()
