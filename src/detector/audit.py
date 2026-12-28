"""Check every dataset the main model uses and write docs/detector/dataset_audit.{json,md}.

Covers readable files, exact duplicates, label problems, class distribution and how similar the
evaluation images are to training images (same measure as section 8 of the Daimler notebook).

    python -m src.detector.audit --config configs/detector/<name>.yaml
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import config as cfg
from .data import LOADERS, SPLITS, assign, build, clip, load_source, read_manifest, sources
from .evaluate import size_of

OUTPUT = cfg.ROOT / "docs/detector"
SIMILAR = 0.95
TINY = 3        # pixels: shorter box side below which a label cannot describe a visible object
FULL_FRAME = 0.7  # share of the image area above which a label is suspicious


def inspect(path):
    """(md5, size, thumbnail) of an image, or None if it cannot be decoded."""
    try:
        with Image.open(path) as image:
            image.load()
            small = np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32).ravel()
            size = image.size
    except OSError:
        return None
    small = small - small.mean()
    return hashlib.md5(path.read_bytes()).hexdigest(), size, small / max(np.linalg.norm(small), 1e-6)


def audit_source(spec, images):
    raw, items = LOADERS[spec["type"]](spec), load_source(spec)
    objects, annotated, problems = Counter(), 0, []
    for item in items:
        size = images[item.key][1] if images[item.key] else None
        for box in item.boxes:
            objects[box[0]] += 1
            kept = clip(box)
            if kept is None:
                problems.append([item.path.name, box[0], "no area inside the image"])
            elif size:
                w, h = (kept[3] - kept[1]) * size[0], (kept[4] - kept[2]) * size[1]
                if min(w, h) < TINY:
                    problems.append([item.path.name, box[0], f"tiny box {w:.1f}x{h:.1f} px"])
                elif w * h > FULL_FRAME * size[0] * size[1]:
                    problems.append([item.path.name, box[0], f"box covers {w * h / size[0] / size[1]:.0%} of the image"])
        annotated += bool(item.boxes)
    hashes = Counter(images[i.key][0] for i in items if images[i.key])
    return {
        "annotation": spec["annotation"], "images": len(items), "unreadable": sum(images[i.key] is None for i in items),
        "exact_duplicates": sum(n - 1 for n in hashes.values()),
        "image_sizes": {f"{w}x{h}": n for (w, h), n in
                        Counter(images[i.key][1] for i in items if images[i.key]).most_common()},
        "images_with_objects": annotated, "images_without_objects": len(items) - annotated,
        "objects": dict(objects.most_common()),
        "labels_not_used": sum(len(i.boxes) for i in raw) - sum(len(i.boxes) for i in items),
        "suspicious_labels": problems, "excluded_boxes": spec.get("exclude_boxes", []),
    }


def similarity(parts, images):
    """For val and test: how many images have a nearly identical training image."""
    parts = {split: [i for i in items if images[i.key]] for split, items in parts.items()}  # readable ones
    train = np.stack([images[i.key][2] for i in parts["train"]])
    result = {}
    for split in ("val", "test"):
        if parts[split]:
            best = (np.stack([images[i.key][2] for i in parts[split]]) @ train.T).max(1)
            result[split] = {"images": len(best), "median": round(float(np.median(best)), 3),
                             "max": round(float(best.max()), 3), f"above_{SIMILAR}": int((best > SIMILAR).sum()),
                             "above_0.9": int((best > 0.9).sum())}
    return result


def audit(config):
    data = config["data"]
    parts = {split: list({i.key: i for i in items}.values()) for split, items in assign(data).items()}
    everything = {i.key: i for items in parts.values() for i in items}
    with ThreadPoolExecutor() as pool:
        images = dict(zip(everything, pool.map(lambda i: inspect(i.path), everything.values())))
    _, info = build(data)
    manifest = read_manifest(data["split"])
    groups = {split: {manifest[i.key]["group"] if i.key in manifest else (i.source, i.group) for i in items}
              for split, items in parts.items()}
    owners = defaultdict(set)
    for split, items in parts.items():
        for item in items:
            if images[item.key]:
                owners[images[item.key][0]].add(split)
    sizes = defaultdict(lambda: defaultdict(Counter))
    for split, items in parts.items():
        for item in items:
            if images[item.key]:
                w, h = images[item.key][1]
                for name, x1, y1, x2, y2 in filter(None, map(clip, item.boxes)):
                    sizes[split][name][size_of((x1 * w, y1 * h, x2 * w, y2 * h))] += 1
    return {
        "config": config["name"], "dataset_version": info["dataset_version"], "dvc_md5": info["dvc_md5"],
        "sources": {spec["name"]: audit_source(spec, images) for spec in sources(data)},
        "splits": {s: {**info["splits"][s], "groups": len(groups[s]),
                       "object_sizes": {c: dict(v) for c, v in sizes[s].items()}} for s in SPLITS if s in info["splits"]},
        "identical_images_across_splits": sum(len(s) > 1 for s in owners.values()),
        "similarity_to_training": similarity(parts, images),
    }


def markdown(report):
    classes = list(next(iter(report["splits"].values()))["unique_objects"])
    lines = [f"Dataset version `{report['dataset_version']}`, created by `python -m src.detector.audit`.", "",
             "| Source | Annotation | Images | Unreadable | Duplicates | Without objects | Suspicious labels | Excluded |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, s in report["sources"].items():
        lines.append(f"| {name} | {s['annotation']} | {s['images']} | {s['unreadable']} | {s['exact_duplicates']} | "
                     f"{s['images_without_objects']} | {len(s['suspicious_labels'])} | {len(s['excluded_boxes'])} |")
    lines += ["", "Every image counted once, also if training repeats it within an epoch:", "",
              "| Split | Images | Groups | " + " | ".join(classes) + " |", "| --- |" + " ---: |" * (len(classes) + 2)]
    for split, s in report["splits"].items():
        lines.append(f"| {split} | {s['unique_images']} | {s['groups']} | "
                     + " | ".join(str(s["unique_objects"][c]) for c in classes) + " |")
    lines += ["", f"Identical images in more than one split: {report['identical_images_across_splits']}.", "",
              f"| Evaluation split | Images | Similar training image (> {SIMILAR}) | > 0.9 | Median similarity |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for split, s in report["similarity_to_training"].items():
        lines.append(f"| {split} | {s['images']} | {s[f'above_{SIMILAR}']} | {s['above_0.9']} | {s['median']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    report = audit(cfg.load(args.config))
    output = cfg.resolve(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (output / "dataset_audit.md").write_text("# Dataset audit\n\n" + markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
