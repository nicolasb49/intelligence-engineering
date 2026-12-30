"""Experiment D (week 5): bagging ensemble of YOLO models against one model on all training images.

    mlflow server --host 127.0.0.1 --port 5000        # own terminal
    python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml
    python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --final   # once at the end: test split

Steps (every run lands in the MLflow experiment of the config with the tags experiment=D and
bagging_group=<prefix>, so the MLflow UI can filter them):

1. baseline   <prefix>-baseline   all distinct training images, no sampling
2. members    <prefix>-bag1..K    each on a bootstrap sample: as many images as the training set,
                                  drawn with replacement (seed = member number); same architecture,
                                  start weights and hyperparameters as the baseline
3. ensemble   every member alone, the baseline and the fusion (NMS, optionally WBF) scored on the
              validation split by src.detector.ensemble, plus latency per image

Finished runs under runs/detector/<name> are reused and interrupted ones resumed, so an interrupted
experiment continues where it stopped. Another architecture is a matter of the config:
--set model.weights=models/yolo11n.pt model.name=yolo11n --prefix d-yolo11n trains a new group.
"""
import argparse
from . import config as cfg
from . import ensemble
from .train import RUNS
from .train import run as train


def plan(config, prefix, members):
    """(name, config) of the baseline and the members; only data.bootstrap, name and tags differ."""
    runs = []
    for i in range(members + 1):
        role = "baseline" if i == 0 else "member"
        name = f"{prefix}-baseline" if i == 0 else f"{prefix}-bag{i}"
        changes = {"name": name, "tags": {**(config.get("tags") or {}), "experiment": "D",
                                          "bagging_group": prefix, "role": role}}
        if i:
            changes["data"] = {"bootstrap": {"seed": i}}
        runs.append((name, cfg.merge(config, changes)))
    return runs


def trained(name):
    """Finished: train.run writes the validation report only after the last epoch."""
    return (RUNS / name / "evaluation/evaluation_val.json").exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--prefix", default="d", help="name prefix of the runs of this group (default d)")
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--fusion", nargs="+", choices=ensemble.FUSIONS, default=["nms"])
    parser.add_argument("--final", action="store_true", help="also score everything once on the test split")
    parser.add_argument("--only-train", action="store_true", help="train, but do not score the ensemble")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values for all runs")
    args = parser.parse_args()
    config = cfg.load(args.config, args.set)
    if config["data"].get("bootstrap"):
        parser.error("the base config must not sample; the members get their bootstrap seeds here")

    runs = plan(config, args.prefix, args.members)
    for name, run_config in runs:
        folder = RUNS / name
        if trained(name):
            print(f"{name}: trained already, reused ({cfg.relative(folder)})")
            continue
        if folder.exists() and (folder / "weights/last.pt").exists():
            print(f"{name}: interrupted earlier, resuming")
            train(cfg.load(folder / "config.yaml"), resume=folder)
        else:
            print(f"{name}: training")
            train(run_config)
    if args.only_train:
        return
    folders = [RUNS / name for name, _ in runs]
    tagged = cfg.merge(config, {"tags": {**(config.get("tags") or {}), "experiment": "D", "bagging_group": args.prefix}})
    for split in ("val", "test") if args.final else ("val",):
        ensemble.run(tagged, folders[1:], folders[0], split, args.fusion, run_name=args.prefix,
                     log_singles=split == "test")


if __name__ == "__main__":
    main()
