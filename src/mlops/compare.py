"""Compare experiments straight from the MLflow server, the same way for every group.

    compare.table("w4-autolabel")                               # mean ± std over seeds per variant
    compare.table("w5-bagging", metrics=["test/mAP50", "latency_ms"], params=["model"])
    compare.plot("w4-autolabel", "test/mAP50")
    compare.per_class("w4-autolabel", split="test")

Runs are found by the tag `group`, one row per `variant`; several seeds of a variant are
averaged. Because evaluate logs the same metric names for every model (YOLO, torchvision,
your own network, ensembles), any runs of a group can be compared. The numbers always come from MLflow, so a table is right even when the variants
were trained on different days or by different people.
"""
import pandas as pd

from .config import active_experiment

DEFAULT_METRICS = ["test/precision", "test/recall", "test/mAP50", "test/mAP50-95", "val/mAP50",
                   "latency_ms", "train_time_s"]
DEFAULT_PARAMS = ["model", "n_train_images", "n_val_images", "n_test_images", "dataset_version"]

LABELS = {"precision": "Precision", "recall": "Recall", "mAP50": "mAP50", "mAP50-95": "mAP50-95",
          "latency_ms": "Latenz (ms/Bild)", "train_time_s": "Trainingszeit (s)"}


def runs(group, experiment=None, tracking_uri=None, variants=None, include_unfinished=False):
    """All runs of a group as a DataFrame (one row per run, MLflow column names)."""
    import mlflow
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    experiment = experiment or active_experiment()
    filters = [f"tags.`group` = '{group}'"]
    if not include_unfinished:
        filters.append("attributes.status = 'FINISHED'")
    frame = mlflow.search_runs(experiment_names=[experiment], filter_string=" and ".join(filters),
                               order_by=["attributes.start_time DESC"])
    if frame.empty:
        raise ValueError(f"No finished runs with tag group={group!r} in experiment {experiment!r}")
    if variants:
        frame = frame[frame["tags.variant"].isin(variants)]
    # A variant/seed that was run again with the same settings: keep only the newest run.
    if "tags.fingerprint" not in frame:
        frame["tags.fingerprint"] = ""
    frame = frame.drop_duplicates(["tags.variant", "tags.seed", "tags.fingerprint"], keep="first").copy()
    # Different models/settings under the same variant name get their own row instead of being
    # averaged as if they were seeds: "A-baseline (yolov8n, 3f2a1c)".
    frame["row"] = frame["tags.variant"]
    mixed = frame.groupby("tags.variant")["tags.fingerprint"].transform("nunique") > 1
    model = frame["tags.model"] if "tags.model" in frame else ""
    frame.loc[mixed, "row"] = (frame.loc[mixed, "tags.variant"] + " (" + model[mixed].astype(str) + ", "
                               + frame.loc[mixed, "tags.fingerprint"].str[:6] + ")")
    return frame


def table(group, metrics=None, params=None, variants=None, aggregate=True, experiment=None,
          order=None):
    """One row per variant. With aggregate=True the cells read 'mean ± std (n=seeds)'.
    aggregate=False returns the numeric means with a separate _std column for further use."""
    metrics = metrics or DEFAULT_METRICS
    params = DEFAULT_PARAMS if params is None else params
    frame = runs(group, experiment, variants=variants)
    rows = []
    for variant, part in frame.groupby("row", sort=False):
        row = {"Variante": variant, "Seeds": len(part)}
        for metric in metrics:
            column = f"metrics.{metric}"
            values = part[column].dropna() if column in part else pd.Series(dtype=float)
            row[metric] = values.mean() if len(values) else float("nan")
            row[f"{metric}_std"] = values.std(ddof=1) if len(values) > 1 else 0.0
        for param in params:
            column = f"params.{param}"
            row[param] = part[column].iloc[0] if column in part else None
        rows.append(row)
    result = pd.DataFrame(rows).set_index("Variante").iloc[::-1]   # oldest variant first
    if order:
        result = result.reindex([v for v in order if v in result.index])
    if not aggregate:
        return result
    shown = result[["Seeds"]].copy()
    for metric in metrics:
        digits = 1 if "latency" in metric or "time" in metric else 3
        shown[metric] = [_format(m, s, n, digits) for m, s, n in
                         zip(result[metric], result[f"{metric}_std"], result["Seeds"])]
    for param in params:
        shown[param] = result[param]
    return shown


def _format(mean, std, n, digits):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if n > 1 else f"{mean:.{digits}f}"


def markdown(frame):
    """A DataFrame as a Markdown table (for README/docs), without extra dependencies."""
    header = [frame.index.name or ""] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for index, row in frame.iterrows():
        lines.append("| " + " | ".join([str(index)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def delta(group, baseline, metrics=None, experiment=None):
    """Difference of each variant's mean to a baseline variant (positive = better for mAP etc.)."""
    numeric = table(group, metrics, params=[], aggregate=False, experiment=experiment)
    metrics = metrics or DEFAULT_METRICS
    if baseline not in numeric.index:
        raise KeyError(f"{baseline!r} not in {list(numeric.index)}")
    return numeric[metrics] - numeric.loc[baseline, metrics]


def per_class(group, split="test", experiment=None):
    """AP50 per class and variant (mean over seeds)."""
    frame = runs(group, experiment)
    prefix = f"metrics.{split}/AP50_"
    columns = [c for c in frame.columns if c.startswith(prefix)]
    if not columns:
        raise ValueError(f"No per-class metrics {split}/AP50_<class> logged in group {group!r}")
    result = frame.groupby("row", sort=False)[columns].mean().dropna(how="all").iloc[::-1]
    result.columns = [c[len(prefix):] for c in columns]
    return result.rename_axis("Variante")


def plot(group, metric="test/mAP50", experiment=None, ax=None):
    """Bar chart of one metric per variant, error bars = std over seeds."""
    import matplotlib.pyplot as plt
    numeric = table(group, [metric], params=[], aggregate=False, experiment=experiment)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, 1.3 * len(numeric)), 3.5), layout="constrained")
    ax.bar(numeric.index, numeric[metric], yerr=numeric[f"{metric}_std"], capsize=4, color="#4C78A8")
    ax.set_ylabel(metric)
    ax.set_title(f"{group}: {metric}")
    ax.tick_params(axis="x", rotation=20)
    return ax


def curves(group, metric, experiment=None, ax=None):
    """Per-epoch curve of a metric (as logged with run.log_epoch, e.g. "epoch/loss") for every run."""
    import matplotlib.pyplot as plt
    from mlflow.tracking import MlflowClient
    client, frame = MlflowClient(), runs(group, experiment)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for _, row in frame.iterrows():
        history = client.get_metric_history(row["run_id"], metric)
        if history:
            ax.plot([h.step for h in history], [h.value for h in history], marker="o", markersize=3,
                    label=row["tags.mlflow.runName"])
    ax.set_xlabel("Epoche")
    ax.set_ylabel(metric)
    ax.legend(fontsize=7)
    return ax
