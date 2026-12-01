"""Detect road objects in one image with the KITTI-trained SSD."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from .kitti import CLASSES, ROOT
from .kitti_cnn import image_tensor, load_detector


@torch.inference_mode()
def detect(model, image, threshold):
    size = model.transform.fixed_size
    prediction = model([image_tensor(image, size)])[0]
    scale = torch.tensor([image.width / size[0], image.height / size[1]] * 2)
    keep = prediction["scores"] >= threshold
    return [
        {"label": CLASSES[label - 1], "score": score, "xyxy": box}
        for label, score, box in zip(
            prediction["labels"][keep].tolist(),
            prediction["scores"][keep].tolist(),
            (prediction["boxes"][keep] * scale).tolist(),
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/kitti-ssd-resolution.pt")
    parser.add_argument("--threshold", type=float, help="override the checkpoint display threshold")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/kitti/ssd/predictions")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not args.checkpoint.is_file():
        parser.error("Missing checkpoint. Run 'dvc pull models/kitti-ssd-resolution.pt.dvc' or set --checkpoint.")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    model = load_detector(args.checkpoint)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    threshold = model.display_threshold if args.threshold is None else args.threshold
    objects = detect(model, image, threshold)
    draw = ImageDraw.Draw(image)
    for obj in objects:
        box = obj["xyxy"]
        draw.rectangle(box, outline="orange", width=2)
        draw.text((box[0], max(0, box[1] - 12)), f"{obj['label']} {obj['score']:.2f}",
                  fill="white", stroke_width=1, stroke_fill="black")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / f"{args.image.stem}.json"
    photo = args.output_dir / f"{args.image.stem}-annotated.jpg"
    image.save(photo)
    report.write_text(json.dumps({"image": args.image.name, "size": list(image.size),
                                  "threshold": threshold, "objects": objects}, indent=2) + "\n")
    print(f"{len(objects)} detections\n{report}\n{photo}")


if __name__ == "__main__":
    main()
