"""Create data/splits/daimler-main-split.csv, the train/val/test split of the main model.

- val: the 56 validation images of experiments A-C (daimler-ab-split.csv), unchanged.
- test: recordings from places that appear in no other recording: the yard filmed on 2023-09-13 from
  13:20 on, and the separate frame_* recording (all labelled by hand). Chosen by looking at the
  scenes, before any training of the main model.
- train: the rest.

A random split by time block is not enough here: most recordings show the same test track from the
same camera positions, on several days. The A-C models were trained on images that are test images
here, so they must not be scored on this test split.

    python -m src.detector.split
"""
import csv

from . import config as cfg

SOURCE = cfg.ROOT / "data/splits/daimler-ab-split.csv"
TARGET = cfg.ROOT / "data/splits/daimler-main-split.csv"
YARD = ("2023-09-13 13:20", "2023-09-13 13:30", "2023-09-13 13:40", "2023-09-13 13:50")


def split_of(row):
    if row["subset"] == "val":
        return "val"
    return "test" if row["time_block"] in YARD or row["time_block"].startswith("frame ") else "train"


def main():
    with SOURCE.open(newline="") as handle:
        rows = [{"key": f"data/raw/daimler/images/{row['filename']}", "group": row["time_block"],
                 "split": split_of(row)} for row in csv.DictReader(handle)]
    if TARGET.exists():
        with TARGET.open(newline="") as handle:
            if sorted(csv.DictReader(handle), key=lambda r: r["key"]) != sorted(rows, key=lambda r: r["key"]):
                raise SystemExit(f"{cfg.relative(TARGET)} exists with other content; use a new file name for a new split")
    with TARGET.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["key", "group", "split"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["split"], r["group"], r["key"])))
    print({s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")})


if __name__ == "__main__":
    main()
