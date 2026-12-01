"""Warm-start a top-down KITTI SSD from the published class-aware checkpoint."""
import hashlib

import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..kitti import ROOT, SPLITS_DIR
from ..kitti_cnn import Scenes, build_detector, evaluate, read_splits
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


def train():
    torch.manual_seed(42)
    torch.set_num_threads(5)
    base, extra = read_splits()
    ids = expanded_training_ids()
    generator = torch.Generator().manual_seed(42)
    sampler = WeightedRandomSampler(sampling_weights(ids), len(ids), generator=generator)
    loader = DataLoader(Scenes(ids, augment=True, zoom=True), batch_size=16,
                        sampler=sampler, collate_fn=list)
    validation = Scenes(base["val"] + extra["val"])
    state = torch.load(PARENT, map_location="cpu", weights_only=True)
    model = build_detector("road-pyramid")
    # Transfer every existing tensor. The only new weights are zero-initialized projections.
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    new_weights = {f"backbone.projections.{name}" for name in model.backbone.projections.state_dict()}
    if set(missing) != new_weights or unexpected:
        raise ValueError("Parent SSD is incompatible with the top-down backbone")
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98), use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00055, weight_decay=0.0005)
    epochs = 8
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00007)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    best = -1
    history = []
    for epoch in range(epochs + 1):
        loss = train_epoch(model, loader, optimizer, average) if epoch else None
        scores, _ = evaluate(average.module, validation)
        history.append({"epoch": epoch, "loss": loss, **scores})
        pd.DataFrame(history).to_csv(OUTPUT / "validation.csv", index=False)
        if scores["mAP"] > best:
            best = scores["mAP"]
            checkpoint = {**state, "model": average.module.state_dict(), "val_map": best,
                          "architecture": "road-pyramid", "pyramid_epoch": epoch,
                          "parent_sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                          "additional_split_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()}
            torch.save(checkpoint, OUTPUT / "best.tmp")
            (OUTPUT / "best.tmp").replace(OUTPUT / "best.pt")
        if epoch:
            schedule.step()
        print(f"Epoch {epoch}: validation mAP {scores['mAP']:.4f}", flush=True)


if __name__ == "__main__":
    train()
