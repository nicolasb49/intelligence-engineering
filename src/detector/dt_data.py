"""Daimler Truck datasets V2 and V3 (week 5): import the images and build the sequence-safe split.

    # 1. Unpack the archives into data/raw/dt-v2/images and data/raw/dt-v3/images (needs py7zr for .7z)
    python -m src.detector.dt_data import DT_Dataset_V2.7z DT_Dataset_V3.7z

    # 2. Labels: python -m src.detector.autolabel label --root data/raw/dt-v2 (and dt-v3)

    # 3. Split (already in Git as data/splits/dt-v2v3-split.csv; rebuilding must give the same file)
    python -m src.detector.dt_data split

What the file names tell (checked on all 4,094 images):

- DT V2 (2,964 images) holds 988 frames, each exported three times by Roboflow with different
  augmentation (tilt, shear, brightness): `<frame>_png.rf.<hash>.jpg`. The three copies of a frame
  must stay in one split. The frames are screenshots (`vlcsnap-<date>-<time>`) or video frames
  (`frame_<n>`) from the same test drives as DT V1: 673 V2 images have a nearly identical V1 image.
  The time in `vlcsnap` is when the screenshot was taken, not when the scene was recorded, so
  screenshots of one day can show the same drive. A group is therefore one recording day
  (5 days), and all `frame_*` images (one video) form one more group.
- DT V3 (1,130 images) is one continuous drive of truck L963V1480 on 27 June 2025, recorded in
  chunks of about 136 s (`<truck>_<date>_<chunk start>_0.<camera>_<frame>.png`), each moment seen
  by six cameras (MF4/MF42 x LeftFront, LeftRear, LFrontNear). Neighbouring chunks continue the
  same road, so a group is a run of chunks without a gap; a gap of more than one missing chunk
  (> 200 s) starts a new group (10 groups).

The split keeps every group in one subset, stays within 3 % of 70/15/15, puts both datasets into
validation and test with at least 40 trucks and 40 cyclists each, and among those plans takes the one
with the fewest validation and test images that have a nearly identical training image: different
drives can repeat the same manoeuvre on the same test track, which grouping by drive cannot catch.
"""
import argparse
import csv
import itertools
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from . import config as cfg

ROOTS = {"dt-v2": cfg.ROOT / "data/raw/dt-v2", "dt-v3": cfg.ROOT / "data/raw/dt-v3"}
SPLIT = cfg.ROOT / "data/splits/dt-v2v3-split.csv"
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
V2_NAME = re.compile(r"^(?P<frame>.+)_(png|jpg|jpeg)\.rf\.[0-9a-f]+\.jpg$")
V2_DAY = re.compile(r"^vlcsnap-(\d{4}-\d\d-\d\d)-")
V3_NAME = re.compile(r"^(?P<truck>\w+?)_(?P<date>\d{8})_(?P<chunk>\d{6})_\d+\.(?P<camera>\w+?)_(?P<frame>\d+)\.png$")
V3_GAP_S = 200
MIN_RARE = 40      # trucks and cyclists each, in validation and in test
SIMILAR = 0.95     # thumbnail correlation of a near-identical image, as in audit.py
CLASSES = ["Car", "truck", "bus", "pedestrian", "cyclist", "motorcycle"]


def import_archives(archives):
    """Copy the images of DT_Dataset_V2 / V3 (a .7z file or an unpacked folder) into data/raw/dt-v*/images."""
    for archive in map(Path, archives):
        version = re.search(r"V(\d)", archive.name)
        target = ROOTS.get(f"dt-v{version.group(1)}") if version else None
        if target is None:
            raise SystemExit(f"{archive.name}: expected DT_Dataset_V2 or DT_Dataset_V3")
        images = target / "images"
        if images.exists() and any(images.iterdir()):
            raise SystemExit(f"{cfg.relative(images)} is not empty")
        images.mkdir(parents=True, exist_ok=True)
        if archive.is_dir():
            files = [p for p in archive.rglob("*") if p.suffix.lower() in (".jpg", ".png")]
            for path in files:
                shutil.copy2(path, images / path.name)
        else:
            import py7zr  # pip install py7zr

            with py7zr.SevenZipFile(archive) as z:
                names = [n for n in z.getnames() if n.lower().endswith((".jpg", ".png"))]
                z.extract(path=target / ".unpack", targets=names)
            for name in names:
                shutil.move(target / ".unpack" / name, images / Path(name).name)
            shutil.rmtree(target / ".unpack")
            files = names
        print(f"{archive.name}: {len(files)} images -> {cfg.relative(images)}")


def group_of(path):
    """Driving-sequence group of an image, see the module docstring."""
    if path.parent.parent.name == "dt-v2":
        frame = V2_NAME.match(path.name)["frame"]
        day = V2_DAY.match(frame)
        return f"dt-v2/{day.group(1)}" if day else "dt-v2/frames"
    raise ValueError(f"group_of handles DT V2 only: {path}")


def v3_groups(paths):
    """Chunks of the V3 drive merged into runs without a gap of more than V3_GAP_S seconds."""
    chunks = sorted({V3_NAME.match(p.name)["chunk"] for p in paths})
    run_of, start, previous = {}, None, None
    for chunk in chunks:
        time = datetime.strptime(chunk, "%H%M%S")
        if previous is None or (time - previous).total_seconds() > V3_GAP_S:
            start = chunk
        run_of[chunk], previous = start, time
    return {p: f"dt-v3/run-{run_of[V3_NAME.match(p.name)['chunk']]}" for p in paths}


def labelled_objects(path):
    label = path.parent.parent / "labels" / f"{path.stem}.txt"
    if not label.exists():
        return Counter()
    return Counter(CLASSES[int(line.split()[0])] for line in label.read_text().splitlines() if line.strip())


def plans(names):
    """All assignments of the groups to (train, val, test) that use every split, as an index array."""
    import numpy as np

    grid = np.array(list(itertools.product(range(3), repeat=len(names))), dtype=np.int8).reshape(-1, len(names))
    return grid[np.all([(grid == s).any(1) for s in range(3)], axis=0)]


def near_duplicates(paths, group, threshold=SIMILAR):
    """Boolean matrix image x group: the image has a nearly identical image (thumbnail correlation
    above threshold, as in audit.py) in that other group."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    from .audit import inspect

    with ThreadPoolExecutor(4) as pool:
        thumbs = np.stack([found[2] for found in pool.map(inspect, paths)])
    names = sorted(set(group.values()))
    of = np.array([names.index(group[p]) for p in paths])
    similar = thumbs @ thumbs.T > threshold
    near = np.stack([similar[:, of == g].any(1) for g in range(len(names))], 1)
    near[np.arange(len(paths)), of] = False
    return names, of, near


def choose(groups, objects, total, near=None):
    """Assign groups to splits.

    1. within 3 % of TARGET, every split holds both datasets;
    2. at least MIN_RARE trucks and MIN_RARE cyclists in validation and in test (if possible);
    3. as few validation and test images as possible with a nearly identical training image;
    4. then more trucks and cyclists, then closer to the target.
    `near` is (group names, group index per image, image x group matrix) from near_duplicates.
    """
    import numpy as np

    splits = ("train", "val", "test")
    want = np.array([TARGET[s] * total for s in splits])
    parts = []
    for prefix in ("dt-v2", "dt-v3"):
        names = sorted(g for g in groups if g.startswith(prefix))
        grid = plans(names)
        size = np.stack([(grid == s) @ np.array([groups[g] for g in names]) for s in range(3)], 1)
        rare = np.stack([(grid == s) @ np.array([objects[g][c] for g in names]) for s in (1, 2)
                         for c in ("truck", "cyclist")], 1)
        parts.append((names, grid, size, rare))
    (n2, g2, size2, rare2), (n3, g3, size3, rare3) = parts
    candidates = []
    for i in range(len(g2)):
        deviation = np.abs(size2[i] + size3 - want).sum(1) / total
        for j in np.flatnonzero(deviation <= 0.03):
            candidates.append((int((rare2[i] + rare3[j]).min()), int((rare2[i] + rare3[j]).sum()), float(deviation[j]), i, j))
    if not candidates:
        raise SystemExit("No assignment within 3 % of the target")
    enough = [c for c in candidates if c[0] >= MIN_RARE] or candidates
    order = n2 + n3

    def duplicates(candidate):
        if near is None:
            return 0
        names, of, matrix = near
        split_of = np.empty(len(names), int)
        split_of[[names.index(g) for g in order]] = np.concatenate([g2[candidate[3]], g3[candidate[4]]])
        evaluation = split_of[of] > 0
        return int(matrix[evaluation][:, split_of == 0].any(1).sum())

    best = min(enough, key=lambda c: (duplicates(c), -c[0], -c[1], c[2]))
    _, _, _, i, j = best
    return {**{g: splits[s] for g, s in zip(n2, g2[i])}, **{g: splits[s] for g, s in zip(n3, g3[j])}}


def build_split(out=SPLIT):
    paths = {name: sorted(p for p in (root / "images").glob("*") if p.suffix.lower() in (".jpg", ".png"))
             for name, root in ROOTS.items()}
    if not all(paths.values()):
        raise SystemExit("Images missing: python -m src.detector.dt_data import ... or dvc pull data/raw/dt-v2.dvc data/raw/dt-v3.dvc")
    group = {p: group_of(p) for p in paths["dt-v2"]} | v3_groups(paths["dt-v3"])
    sizes, objects = Counter(group.values()), defaultdict(Counter)
    for p, g in group.items():
        objects[g] += labelled_objects(p)
    plan = choose(sizes, objects, len(group), near_duplicates(list(group), group))
    rows = sorted(({"key": cfg.relative(p), "group": g, "split": plan[g]} for p, g in group.items()),
                  key=lambda r: (r["split"], r["group"], r["key"]))
    out = cfg.resolve(out)
    if out.exists():
        with out.open(newline="") as handle:
            if sorted(csv.DictReader(handle), key=lambda r: r["key"]) != sorted(rows, key=lambda r: r["key"]):
                raise SystemExit(f"{cfg.relative(out)} exists with other content; use a new file name for a new split")
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["key", "group", "split"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = defaultdict(lambda: {"images": 0, "groups": [], "objects": Counter()})
    for g, s in sorted(plan.items()):
        summary[s]["images"] += sizes[g]
        summary[s]["groups"].append(f"{g} ({sizes[g]})")
        summary[s]["objects"] += objects[g]
    for s in ("train", "val", "test"):
        print(f"{s}: {summary[s]['images']} images ({summary[s]['images'] / len(group):.1%}), "
              f"objects {dict(summary[s]['objects'])}\n    {', '.join(summary[s]['groups'])}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("import").add_argument("archives", nargs="+", help="DT_Dataset_V2(.7z) DT_Dataset_V3(.7z)")
    sub.add_parser("split").add_argument("--out", default=SPLIT)
    args = parser.parse_args()
    if args.command == "import":
        import_archives(args.archives)
    else:
        build_split(args.out)


if __name__ == "__main__":
    main()
