"""Make a trained checkpoint the main model used by src.detector.infer.

    python -m src.detector.select --run runs/detector/<name> --version 1.0-provisional

Copies best.pt to models/adas-detector.pt (ignored by Git) and writes models/adas-detector.json
(tracked): checksum, MLflow run, dataset version, thresholds and measured metrics. The checksum
makes sure that everybody uses the checkpoint the card describes.
"""
import argparse
import json
import shutil

import mlflow

from . import config as cfg
from .infer import CARD, md5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder written by src.detector.train")
    parser.add_argument("--version", required=True)
    parser.add_argument("--conf", type=float, help="confidence threshold (default: evaluate.conf of the run)")
    args = parser.parse_args()
    folder = cfg.resolve(args.run)
    config, state = cfg.load(folder / "config.yaml"), json.loads((folder / "mlflow_run.json").read_text())
    if config["purpose"] != "candidate":
        parser.error(f"{args.run} was trained with purpose={config['purpose']!r}, not as a candidate")
    source, target = folder / "weights/best.pt", cfg.ROOT / "models/adas-detector.pt"
    conf = args.conf if args.conf is not None else config["evaluate"]["conf"]
    results, checksum = {}, md5(source)
    for split in ("val", "test"):
        path = folder / f"evaluation/evaluation_{split}.json"
        if path.exists():
            report = json.loads(path.read_text())
            expected = {"weights_md5": checksum, "imgsz": config["train"]["imgsz"], "nms_iou": config["evaluate"]["iou"],
                        "config": config["name"], "split": split, "split_md5": md5(cfg.resolve(config["data"]["split"]))}
            wrong = [k for k, v in expected.items() if report.get(k) != v]
            if wrong or report["operating_point"]["conf"] != conf:
                raise SystemExit(f"{cfg.relative(path)} does not describe this checkpoint with these settings "
                                 f"({', '.join(wrong) or 'conf'}): repeat src.detector.evaluate --run {args.run}")
            results[split] = {"images": report["images"], "objects": report["objects"],
                              **{k: round(report["metrics"][k], 4) for k in
                                 ("mAP50", "mAP50-95", "mAP50_core", "mAP50-95_core")},
                              **{k: round(report["operating_point"][k], 4) for k in ("precision", "recall")}}
    if "val" not in results:
        raise SystemExit(f"No validation result: run src.detector.evaluate --run {args.run}")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment(mlflow.get_run(state["run_id"]).info.experiment_id).name
    shutil.copyfile(source, target)
    card = {"version": args.version, "weights": cfg.relative(target), "md5": checksum,
            "architecture": config["model"]["name"], "classes": config["data"]["classes"],
            "imgsz": config["train"]["imgsz"], "conf": conf,
            "iou": config["evaluate"]["iou"], "config": config["name"], "mlflow_run_id": state["run_id"],
            "mlflow_experiment": experiment, "dataset_version": state["dataset_version"],
            "results": results}
    CARD.write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
