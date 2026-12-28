"""Checks for src/detector that need no dataset and no GPU: python -m unittest discover tests"""
import csv
import io
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.detector import config as cfg
from src.detector import data, evaluate, infer

CLASSES = ["Car", "pedestrian"]
WEIGHTS = cfg.ROOT / "models/yolov8n-coco.pt"


def record(pred, true, key="a"):
    """pred: (class, score, box); true: (class, box)."""
    pred = sorted(pred, key=lambda p: -p[1])
    r = {"key": key, "pred_cls": np.array([p[0] for p in pred], int), "conf": np.array([p[1] for p in pred], np.float32),
         "pred_boxes": np.array([p[2] for p in pred], np.float32).reshape(-1, 4),
         "true_cls": np.array([t[0] for t in true], int),
         "true_boxes": np.array([t[1] for t in true], np.float32).reshape(-1, 4)}
    r["tp"] = evaluate.match(r["pred_boxes"], r["pred_cls"], r["true_boxes"], r["true_cls"], evaluate.IOU_THRESHOLDS) >= 0
    return r


class Evaluation(unittest.TestCase):
    def test_one_reference_is_matched_once(self):
        box = (0, 0, 10, 10)
        point, errors = evaluate.operating_point([record([(0, .9, box), (0, .8, box), (1, .7, box)], [(0, box)])], CLASSES, .25)
        self.assertEqual((point["tp"], point["fp"], point["fn"]), (1, 2, 0))
        self.assertEqual(errors[0]["false_positives"], [1, 2])

    def test_threshold_and_missed_objects(self):
        box = (0, 0, 10, 10)
        point, _ = evaluate.operating_point([record([(0, .2, box)], [(0, box)])], CLASSES, .25)
        self.assertEqual((point["tp"], point["fp"], point["fn"]), (0, 0, 1))
        self.assertEqual(point["recall_by_size"]["small"], {"found": 0, "total": 1})

    def test_average_precision_agrees_with_torchmetrics(self):
        from torchmetrics.detection import MeanAveragePrecision

        rng, records, metric = np.random.default_rng(0), [], MeanAveragePrecision()
        for n in range(60):
            corner = rng.uniform(0, 200, (4, 2))
            boxes = np.hstack([corner, corner + rng.uniform(15, 90, (4, 2))])
            labels = rng.integers(0, 2, 4)
            guesses = boxes + rng.normal(0, 4, boxes.shape)
            guess_labels = np.where(rng.random(4) < .85, labels, 1 - labels)
            records.append(record(list(zip(guess_labels, rng.random(4), guesses)), list(zip(labels, boxes)), str(n)))
            r = records[-1]
            metric.update([{"boxes": torch.tensor(r["pred_boxes"]), "scores": torch.tensor(r["conf"]), "labels": torch.tensor(r["pred_cls"])}],
                          [{"boxes": torch.tensor(r["true_boxes"]), "labels": torch.tensor(r["true_cls"])}])
        ours, reference = evaluate.average_precision(records, CLASSES, ["Car"]), metric.compute()
        self.assertAlmostEqual(ours["mAP50"], float(reference["map_50"]), delta=.015)
        self.assertAlmostEqual(ours["mAP50-95"], float(reference["map"]), delta=.015)
        self.assertAlmostEqual(ours["mAP50_core"], ours["mAP50_Car"])


    def test_class_names_of_coco_and_kitti_models_are_mapped(self):
        classes = cfg.load("configs/detector/base.yaml")["data"]["classes"]
        kitti = evaluate.class_index({0: "Car", 1: "Truck", 2: "Cyclist", 3: "Pedestrian"}, classes)
        self.assertEqual([classes[i] for i in kitti.values()], ["Car", "truck", "cyclist", "pedestrian"])
        coco = evaluate.class_index({0: "person", 1: "bicycle", 2: "car", 7: "truck", 16: "dog"}, classes)
        self.assertEqual([classes[i] for i in coco.values()], ["pedestrian", "cyclist", "Car", "truck"])
        self.assertEqual(evaluate.class_index(dict(enumerate(classes)), classes), dict(enumerate(range(6))))

    def test_split_without_core_classes_has_no_interval(self):
        box = (0, 0, 10, 10)
        report = evaluate.intervals([record([(1, .9, box)], [(1, box)])], {"a": "drive1"}, CLASSES, ["Car"])
        self.assertEqual(report, {"groups": 1, "samples": 0})

    def test_weights_trained_on_the_split_are_refused(self):
        run = cfg.ROOT / "runs/detector/history-b-yolov8n"
        if not run.exists():
            self.skipTest("needs the comparison run")
        items = data.assign(cfg.load("configs/detector/base.yaml")["data"])
        evaluate.refuse_seen_images(run / "weights/best.pt", items["val"], "val")
        with self.assertRaisesRegex(ValueError, "trained on 46 images"):
            evaluate.refuse_seen_images(run / "weights/best.pt", items["test"], "test")


class Data(unittest.TestCase):
    def manifest(self, rows):
        path = Path(tempfile.mkdtemp()) / "split.csv"
        path.write_text("key,group,split\n" + "\n".join(rows))
        return path

    def test_group_in_two_splits_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than one split"):
            data.read_manifest(self.manifest(["a.jpg,drive1,train", "b.jpg,drive1,test"]))

    def test_main_split_keeps_the_validation_images_of_experiments_abc(self):
        main = data.read_manifest("data/splits/daimler-main-split.csv")
        with (cfg.ROOT / "data/splits/daimler-ab-split.csv").open() as handle:
            established = {r["filename"] for r in csv.DictReader(handle) if r["subset"] == "val"}
        self.assertEqual({Path(k).name for k, r in main.items() if r["split"] == "val"}, established)
        self.assertEqual(Counter(r["split"] for r in main.values()), {"train": 197, "val": 56, "test": 46})

    def test_boxes_are_clipped_and_empty_ones_dropped(self):
        self.assertEqual(data.clip(("Car", -.1, .2, .5, 1.3)), ("Car", 0, .2, .5, 1))
        self.assertIsNone(data.clip(("Car", 1.1, .2, 1.3, .5)))

    def test_pseudo_labels_never_reach_evaluation(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "images").mkdir(), (folder / "labels").mkdir()
        Image.new("RGB", (32, 32)).save(folder / "images/a.png")
        (folder / "labels/a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        source = {"type": "yolo_folder", "annotation": "pseudo", "images": str(folder / "images"),
                  "labels": str(folder / "labels"), "names": ["Car"]}
        key = cfg.relative(folder / "images/a.png")
        setting = {"split": self.manifest([f"{key},drive1,val"]), "sources": {"dt": source}}
        with self.assertRaisesRegex(ValueError, "pseudo-labels"):
            data.assign(setting)
        setting["split"] = self.manifest([f"{key},drive1,train"])
        self.assertEqual(len(data.assign(setting)["train"]), 1)
        for text, message in (("-1 0.5 0.5 0.2 0.2", "class 0-0"), ("0 nan 0.5 0.2 0.2", "not finite"), ("0 0.5 0.5", "expected")):
            (folder / "labels/a.txt").write_text(text)
            with self.assertRaisesRegex(ValueError, message):
                data.assign(setting)
        with self.assertRaisesRegex(ValueError, "annotation must be"):  # a typo must not slip past the pseudo check
            data.assign({**setting, "sources": {"dt": {**source, "annotation": "psuedo"}}})
        with self.assertRaisesRegex(ValueError, "repeat"):
            data.assign({**setting, "sources": {"dt": {**source, "repeat": 0}}})
        (folder / "labels/a.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "without a label file"):
            data.assign(setting)

    def test_build_separates_equal_names_and_notices_changed_images(self):
        folder = Path(tempfile.mkdtemp())
        for drive in ("drive1", "drive2"):
            for kind in ("images", "labels"):
                (folder / kind / drive).mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(folder / f"images/{drive}/123.png")
            (folder / f"labels/{drive}/123.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        rows = [f"{cfg.relative(folder / f'images/{d}/123.png')},{d},train" for d in ("drive1", "drive2")]
        setting = {"name": "t", "classes": ["Car"], "split": str(self.manifest(rows)), "sources": {"dt": {
            "type": "yolo_folder", "annotation": "manual", "images": str(folder / "images"),
            "labels": str(folder / "labels"), "names": ["Car"], "repeat": 2}}}
        with patch.object(data, "OUT", folder / "out"):
            path, info = data.build(setting)
            self.assertEqual(len(list((path.parent / "images/train").iterdir())), 4)
            train = info["splits"]["train"]
            self.assertEqual((train["objects"]["Car"], train["unique_objects"]["Car"]), (4, 2))
            self.assertEqual(data.build(setting)[1], info)
            label = next((path.parent / "labels/train").iterdir())
            content = label.read_text()
            label.unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                data.build(setting)
            label.write_text(content)
            Image.new("RGB", (32, 32), "red").save(folder / "images/drive1/123.png")
            self.assertNotEqual(data.build(setting)[1]["dataset_version"], info["dataset_version"])

    def test_exclusion_must_match_the_label(self):
        base = cfg.load("configs/detector/base.yaml")["data"]
        spec = next(s for s in data.sources(base) if s["name"] == "daimler_corrected")
        full = sum(len(i.boxes) for i in data.LOADERS[spec["type"]](spec))
        self.assertEqual(sum(len(i.boxes) for i in data.load_source(spec)), full - len(spec["exclude_boxes"]))
        wrong = {**spec, "exclude_boxes": [{**spec["exclude_boxes"][0], "class": "bus"}]}
        with self.assertRaisesRegex(ValueError, "exclude_boxes"):
            data.load_source(wrong)


class Config(unittest.TestCase):
    def test_training_cannot_validate_on_the_test_split(self):
        from src.detector import train

        for override in ("train.split=test", "train.data=x.yaml", "train.cfg=x.yaml"):
            with self.assertRaisesRegex(ValueError, "not allowed"):
                train.run(cfg.load("configs/detector/base.yaml", [override]))

    def test_overrides_and_base(self):
        config = cfg.load("configs/detector/daimler-kitti-joint.yaml", ["train.epochs=5", "model.weights=x.pt"])
        self.assertEqual((config["train"]["epochs"], config["train"]["imgsz"], config["model"]["weights"]), (5, 640, "x.pt"))
        self.assertEqual(config["data"]["sources"]["daimler_manual"]["repeat"], 8)


class Images(unittest.TestCase):
    def test_unusable_input_is_a_value_error(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(buffer, "JPEG")
        broken = [b"", b"no image", buffer.getvalue()[:200], np.zeros((4, 4, 3)), np.zeros((0, 4, 3), np.uint8),
                  np.zeros((4, 4), np.uint8)]
        for source in broken:
            with self.assertRaises(ValueError):
                infer.load_image(source)
        with patch.object(infer, "MAX_PIXELS", 100), self.assertRaisesRegex(ValueError, "not supported"):
            infer.load_image(buffer.getvalue())
        self.assertEqual(infer.load_image(buffer.getvalue()).size, (64, 64))


@unittest.skipUnless(WEIGHTS.exists(), "models/yolov8n-coco.pt is missing")
class Inference(unittest.TestCase):
    def test_same_result_for_every_input_type(self):
        detector = infer.ObjectDetector(WEIGHTS, conf=.01, device="cpu")
        rng = np.random.default_rng(0)
        image = Image.fromarray(rng.integers(0, 255, (120, 200, 3), dtype=np.uint8))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        path = Path(tempfile.mkdtemp()) / "a.png"
        path.write_bytes(buffer.getvalue())
        results = [detector.predict(s)["detections"] for s in (image, np.asarray(image), buffer.getvalue(), path)]
        self.assertTrue(all(r == results[0] for r in results))
        full = detector.predict(image)
        self.assertEqual(full["image"], {"width": 200, "height": 120})
        self.assertEqual([detector.class_names[i] for i in (0, 1, 2, 7)], ["pedestrian", "cyclist", "Car", "truck"])
        self.assertEqual(detector.predict(image, conf=.999)["detections"], [])
        for found in full["detections"]:
            self.assertEqual(set(found), {"class_id", "class_name", "confidence", "box"})
            self.assertEqual(found["class_name"], detector.class_names[found["class_id"]])

    def test_checkpoint_must_match_the_card(self):
        card = Path(tempfile.mkdtemp()) / "card.json"
        card.write_text('{"weights": "models/yolov8n-coco.pt", "md5": "0", "version": "x"}')
        with patch.object(infer, "CARD", card), self.assertRaisesRegex(ValueError, "not the checkpoint"):
            infer.ObjectDetector()


if __name__ == "__main__":
    unittest.main()
