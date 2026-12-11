"""Compare MLflow runs in a table that is read directly from the tracking server.

    python -m src.compare_mlflow A-baseline B-autolabels
"""
import argparse

import mlflow
import pandas as pd

from .train_mlflow import EXPERIMENT, TRACKING_URI

COLUMNS = {"metrics.precision": "Precision", "metrics.recall": "Recall", "metrics.mAP50": "mAP50",
           "metrics.mAP50-95": "mAP50-95", "metrics.train_time_s": "Trainingszeit (s)",
           "params.n_train_images": "Trainingsbilder", "params.n_val_images": "Validierungsbilder",
           "params.epochs": "Epochen", "params.seed": "Seed",
           "params.dataset_version": "Datensatzversion", "run_id": "Run-ID"}


def comparison(run_names, tracking_uri=TRACKING_URI, experiment=EXPERIMENT):
    """Newest finished run per name, one row each."""
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=[experiment], filter_string="attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"])
    rows = []
    for name in run_names:
        match = runs[runs["tags.mlflow.runName"] == name]
        if match.empty:
            raise ValueError(f"No finished run named {name!r} in {experiment}")
        rows.append(match.iloc[0][list(COLUMNS)].rename(COLUMNS).rename(name))
    return pd.DataFrame(rows).rename_axis("Run")


def markdown(table):
    formats = {"Precision": "{:.4f}", "Recall": "{:.4f}", "mAP50": "{:.4f}", "mAP50-95": "{:.4f}",
               "Trainingszeit (s)": "{:.0f}", "Datensatzversion": "`{}`", "Run-ID": "`{}`"}
    lines = ["| Run | " + " | ".join(table.columns) + " |", "| --- |" + " ---: |" * len(table.columns)]
    for name, row in table.iterrows():
        lines.append(f"| {name} | " + " | ".join(formats.get(c, "{}").format(row[c]) for c in table.columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("run_names", nargs="+")
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    parser.add_argument("--experiment", default=EXPERIMENT)
    args = parser.parse_args()
    print(markdown(comparison(args.run_names, args.tracking_uri, args.experiment)))
