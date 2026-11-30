"""Train the KITTI SSD in two stages and save the best validation checkpoints."""
import hashlib

import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ..kitti import CLASSES, ROOT
from ..kitti_cnn import SCALES, SIZE, Scenes, batches, build_detector, evaluate, load_detector, read_splits


def train_epoch(model, loader, optimizer, average):
    model.train()
    total = 0.0
    for batch in loader:
        images, targets = zip(*batch)
        optimizer.zero_grad(set_to_none=True)
        loss = sum(model(list(images), list(targets)).values())
        if not loss.isfinite():
            raise ValueError("Non-finite SSD training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        if average is not None:
            average.update_parameters(model)
        total += loss.item() * len(batch)
    return total / len(loader.dataset)


def fit(model, split, checkpoint, history_path, *, epochs, lr, final_lr, extended, hashes):
    loader = batches(Scenes(split["train"], augment=True, zoom=extended),
                     shuffle=True, seed=42, batch_size=16)
    valid = Scenes(split["val"])
    average = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98), use_buffers=True)
               if extended else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=final_lr)
    best_map = -1.0
    history = []
    for epoch in range(epochs + 1):
        loss = train_epoch(model, loader, optimizer, average) if epoch else None
        candidate = average.module if extended else model
        scores, _ = evaluate(candidate, valid)
        history.append({"Epoche": epoch, "Verlust": loss, **scores})
        pd.DataFrame(history).to_csv(history_path, index=False)
        if scores["mAP"] > best_map:
            best_map = scores["mAP"]
            state = {"model": candidate.state_dict(), "classes": CLASSES, "size": SIZE,
                     "scales": SCALES, "epoch": epoch, "val_map": best_map, **hashes}
            temp = checkpoint.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(checkpoint)
        if epoch:
            schedule.step()
        print(f"Epoch {epoch:2d} | validation mAP {scores['mAP']:.2%}", flush=True)


def train(output=ROOT / "runs/kitti/ssd"):
    base, extra = read_splits()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "kitti-ssd-best.pt"
    final_checkpoint = output / "kitti-ssd-full-best.pt"
    data = ROOT / "data"
    hashes = {"split_sha256": hashlib.sha256((data / "kitti-cnn-split.csv").read_bytes()).hexdigest()}
    torch.set_num_threads(min(5, torch.get_num_threads()))
    torch.manual_seed(42)
    fit(build_detector(), base, checkpoint, output / "validation.csv",
        epochs=16, lr=0.0015, final_lr=0.0001, extended=False, hashes=hashes)

    model = load_detector(checkpoint)
    torch.manual_seed(42)
    full = {key: base[key] + extra[key] for key in ("train", "val")}
    hashes["extension_sha256"] = hashlib.sha256((data / "kitti-cnn-extension.csv").read_bytes()).hexdigest()
    fit(model, full, final_checkpoint, output / "validation-full.csv",
        epochs=20, lr=0.001, final_lr=0.00007, extended=True, hashes=hashes)
    return final_checkpoint


if __name__ == "__main__":
    print(train())
