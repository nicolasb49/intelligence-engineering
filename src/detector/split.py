"""Create data/splits/daimler-main-split.csv, the train/val/test split of the main model.

- val: the 56 validation images of experiments A-C (daimler-ab-split.csv), unchanged.
- test: the yard (screenshots of 2023-09-13 from 13:20 on) and all frame_* images (labelled by hand).
  Chosen by looking at the scenes, before any training of the main model. They have no near-duplicate
  in training. The price: all seven hand-labelled trucks are in test, none is left for training.
- train: the rest.

The driving sequences are unknown: the time in vlcsnap-<time> is when the screenshot was taken, so a
group is a block of ten minutes of taking screenshots. Neighbouring blocks can show one sequence.
This happens between train and val (similarity up to 0.997), which experiments A-C fixed before. The A-C models were trained on images that are test images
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
