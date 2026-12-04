"""Fine-tune the published KITTI SSD with class-aware image sampling."""
from collections import Counter

import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..kitti import CLASSES, ROOT, TRAINING
from ..kitti_cnn import Scenes, evaluate, load_detector, read_splits
from .ssd import train_epoch


def sampling_weights(ids):
    """Use square-root inverse image frequency, bounded by the rarest class present."""
    labels = [{line.split()[0] for line in (TRAINING / "label_2" / f"{key}.txt").read_text().splitlines()}
              & set(CLASSES) for key in ids]
    counts = Counter(name for names in labels for name in names)
    return [max(((max(counts.values()) / counts[name]) ** 0.5 for name in names), default=1.0)
            for names in labels]


def train():
    torch.manual_seed(42)
    torch.set_num_threads(min(5, torch.get_num_threads()))
    base, extra = read_splits()
    ids = base["train"] + extra["train"]
    validation = Scenes(base["val"] + extra["val"])
    generator = torch.Generator().manual_seed(42)
    sampler = WeightedRandomSampler(sampling_weights(ids), len(ids), generator=generator)
    loader = DataLoader(Scenes(ids, augment=True, zoom=True), batch_size=16,
                        sampler=sampler, collate_fn=list)
    original = ROOT / "models/kitti-ssd.pt"
    model = load_detector(original)
    state = torch.load(original, map_location="cpu", weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00015, weight_decay=0.0005)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98), use_buffers=True)
    output = ROOT / "runs/kitti/ssd-refined"
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1
    for epoch in range(4):
        loss = train_epoch(model, loader, optimizer, average) if epoch else None
        scores, _ = evaluate(average.module, validation)
        history.append({"epoch": epoch, "loss": loss, **scores})
        pd.DataFrame(history).to_csv(output / "validation.csv", index=False)
        if scores["mAP"] > best:
            best = scores["mAP"]
            torch.save({**state, "model": average.module.state_dict(), "val_map": best,
                        "refinement_epoch": epoch}, output / "best.pt")
        print(f"Refinement epoch {epoch}: mAP {scores['mAP']:.4f}", flush=True)


if __name__ == "__main__":
    train()
