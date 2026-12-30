"""Checks for experiment D (bagging) and the DT V2/V3 tooling that need no dataset and no GPU.

    python -m unittest discover tests
"""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.detector import autolabel, bagging, data, dt_data, ensemble
from src.detector import config as cfg
from src.detector import evaluate


def folder_source(n_images, annotation="manual"):
    folder = Path(tempfile.mkdtemp())
    (folder / "images").mkdir(), (folder / "labels").mkdir()
    keys = []
    for i in range(n_images):
        Image.new("RGB", (32, 32)).save(folder / f"images/{i:03d}.png")
        (folder / f"labels/{i:03d}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        keys.append(cfg.relative(folder / f"images/{i:03d}.png"))
    spec = {"type": "yolo_folder", "annotation": annotation, "images": str(folder / "images"),
            "labels": str(folder / "labels"), "names": ["Car"]}
    return folder, spec, keys


def manifest(rows):
    path = Path(tempfile.mkdtemp()) / "split.csv"
    path.write_text("key,group,split\n" + "\n".join(rows))
    return str(path)


class Bootstrap(unittest.TestCase):
    def setUp(self):
        self.folder, self.spec, keys = folder_source(30)
        rows = [f"{k},g{i},{'train' if i < 20 else 'val' if i < 25 else 'test'}" for i, k in enumerate(keys)]
        self.setting = {"name": "t", "classes": ["Car"], "split": manifest(rows), "sources": {"dt": self.spec}}

    def test_sample_has_the_size_of_the_training_set_and_repeats_images(self):
        parts = data.assign({**self.setting, "bootstrap": {"seed": 1}})
        keys = [i.key for i in parts["train"]]
        self.assertEqual(len(keys), 20)
        self.assertLess(len(set(keys)), 20)                  # drawn with replacement
        self.assertLessEqual(set(keys), {i.key for i in data.assign(self.setting)["train"]})

    def test_validation_and_test_are_never_sampled(self):
        plain, sampled = data.assign(self.setting), data.assign({**self.setting, "bootstrap": {"seed": 2}})
        for split in ("val", "test"):
            self.assertEqual([i.key for i in plain[split]], [i.key for i in sampled[split]])

    def test_seed_decides_the_sample(self):
        draw = lambda seed: [i.key for i in data.assign({**self.setting, "bootstrap": {"seed": seed}})["train"]]
        self.assertEqual(draw(1), draw(1))
        self.assertNotEqual(draw(1), draw(2))

    def test_invalid_settings(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            data.assign({**self.setting, "bootstrap": {"size": 5}})
        repeated = {**self.setting, "sources": {"dt": {**self.spec, "repeat": 2}}, "bootstrap": {"seed": 1}}
        with self.assertRaisesRegex(ValueError, "repeat"):
            data.assign(repeated)

    def test_built_dataset_holds_every_drawn_copy(self):
        from unittest.mock import patch

        with patch.object(data, "OUT", self.folder / "out"):
            path, info = data.build({**self.setting, "bootstrap": {"seed": 3}})
            plain = data.build(self.setting)[1]
        self.assertEqual(len(list((path.parent / "images/train").iterdir())), 20)
        self.assertEqual(info["bootstrap"]["drawn"], 20)
        self.assertEqual(info["bootstrap"]["distinct"], info["splits"]["train"]["unique_images"])
        self.assertNotEqual(info["dataset_version"], plain["dataset_version"])

    def test_pseudo_labels_in_evaluation_need_a_reason(self):
        _, spec, keys = folder_source(2, "pseudo")
        setting = {"split": manifest([f"{keys[0]},a,train", f"{keys[1]},b,val"]), "sources": {"dt": spec}}
        with self.assertRaisesRegex(ValueError, "pseudo-labels"):
            data.assign(setting)
        with self.assertRaisesRegex(ValueError, "reason"):
            data.assign({**setting, "pseudo_eval": {"allowed": True}})
        self.assertEqual(len(data.assign({**setting, "pseudo_eval": {"allowed": True, "reason": "test"}})["val"]), 1)


class BaggingPlan(unittest.TestCase):
    def test_members_differ_only_in_sample_name_and_role(self):
        config = cfg.load("configs/detector/dt-v2v3.yaml")
        runs = bagging.plan(config, "d", 3)
        self.assertEqual([name for name, _ in runs], ["d-baseline", "d-bag1", "d-bag2", "d-bag3"])
        self.assertNotIn("bootstrap", runs[0][1]["data"])
        self.assertEqual([c["data"]["bootstrap"]["seed"] for _, c in runs[1:]], [1, 2, 3])
        strip = lambda c: {k: v for k, v in c.items() if k not in ("name", "tags", "data")}
        self.assertTrue(all(strip(c) == strip(runs[0][1]) for _, c in runs))
        self.assertTrue(all({k: v for k, v in c["data"].items() if k != "bootstrap"} == runs[0][1]["data"]
                            for _, c in runs))
        self.assertEqual([c["tags"]["role"] for _, c in runs], ["baseline", "member", "member", "member"])


def record(pred, true=((0, (0, 0, 10, 10)),)):
    pred = sorted(pred, key=lambda p: -p[1])
    r = {"key": "a", "ms": 5.0,
         "pred_cls": np.array([p[0] for p in pred], int), "conf": np.array([p[1] for p in pred], np.float32),
         "pred_boxes": np.array([p[2] for p in pred], np.float32).reshape(-1, 4),
         "true_cls": np.array([t[0] for t in true], int), "true_boxes": np.array([t[1] for t in true], np.float32).reshape(-1, 4)}
    r["tp"] = evaluate.match(r["pred_boxes"], r["pred_cls"], r["true_boxes"], r["true_cls"], evaluate.IOU_THRESHOLDS) >= 0
    return r


class Fusion(unittest.TestCase):
    def test_nms_keeps_the_strongest_box_per_cluster_and_class(self):
        a = record([(0, .9, (0, 0, 10, 10))])
        b = record([(0, .6, (1, 1, 11, 11)), (1, .8, (0, 0, 10, 10)), (0, .5, (50, 50, 60, 60))])
        fused = ensemble.fuse_nms([a, b], iou=.5)
        self.assertEqual(sorted(zip(fused["pred_cls"].tolist(), np.round(fused["conf"].astype(float), 2).tolist())),
                         [(0, .5), (0, .9), (1, .8)])
        self.assertEqual(fused["conf"].tolist(), sorted(fused["conf"].tolist(), reverse=True))
        self.assertTrue(fused["tp"][0, 0])  # the 0.9 box matches the reference

    def test_nms_of_empty_members(self):
        fused = ensemble.fuse_nms([record([]), record([])], iou=.5)
        self.assertEqual(len(fused["pred_boxes"]), 0)

    def test_wbf_averages_overlapping_boxes(self):
        try:
            import ensemble_boxes  # noqa: F401
        except ImportError:
            self.skipTest("ensemble-boxes is optional")
        a, b = record([(0, .8, (0, 0, 10, 10))]), record([(0, .8, (1, 1, 11, 11))])  # IoU 0.68
        fused = ensemble.fuse_wbf([a, b], iou=.5, size=(100, 100))
        self.assertEqual(len(fused["pred_boxes"]), 1)
        np.testing.assert_allclose(fused["pred_boxes"][0], (.5, .5, 10.5, 10.5), atol=1e-4)

    def test_comparison_table_has_the_deliverable_columns(self):
        report = {"model": "m", "images": 1, "metrics": {"mAP50": .5, "mAP50-95": .3},
                  "operating_point": {"precision": .9, "recall": .8}, "interval_95": {}, "latency_ms": {"median": 12.0}}
        table = ensemble.comparison({"baseline": report}, "val", "cpu")
        for column in ("Precision", "Recall", "mAP50", "mAP50-95", "Latency ms/image"):
            self.assertIn(column, table)


class Autolabel(unittest.TestCase):
    def test_riders_are_merged_and_parked_bicycles_dropped(self):
        detections = [("person", .9, (10, 0, 20, 30)), ("bicycle", .7, (5, 15, 25, 35)),   # cyclist
                      ("bicycle", .8, (100, 100, 120, 120)),                                 # parked
                      ("person", .6, (200, 0, 210, 30)),                                     # pedestrian
                      ("motorcycle", .5, (300, 10, 330, 40)), ("car", .9, (0, 50, 40, 80)),
                      ("dog", .9, (0, 0, 5, 5))]
        boxes = autolabel.to_project(detections)
        self.assertEqual(Counter(b[0] for b in boxes), {"cyclist": 1, "pedestrian": 1, "motorcycle": 1, "Car": 1})
        cyclist = next(b for b in boxes if b[0] == "cyclist")
        self.assertEqual(cyclist[2], (5, 0, 25, 35))
        self.assertEqual(cyclist[1], .7)

    def test_yolo_lines_clip_to_the_image(self):
        line = autolabel.yolo_lines([("truck", .9, (-10, 0, 50, 100))], (100, 100))
        self.assertEqual(line, "1 0.250000 0.500000 0.500000 1.000000\n")


class Review(unittest.TestCase):
    def test_reviewed_images_count_as_corrected(self):
        folder, spec, keys = folder_source(3, "pseudo")
        (folder / "reviewed.txt").write_text("001.png\n")
        items = data.yolo_folder({**spec, "name": "dt", "reviewed": str(folder / "reviewed.txt")})
        self.assertEqual([i.annotation for i in items], ["pseudo", "corrected", "pseudo"])

    def test_label_studio_export_is_written_back(self):
        import json

        root = Path(tempfile.mkdtemp())
        (root / "images").mkdir(), (root / "labels").mkdir()
        Image.new("RGB", (320, 320)).save(root / "images/a.png")
        (root / "labels/a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        result = {"type": "rectanglelabels", "original_width": 320, "original_height": 320,
                  "value": {"x": 10, "y": 20, "width": 30, "height": 40, "rectanglelabels": ["van"]}}
        export = root / "export.json"
        export.write_text(json.dumps([{"data": {"filename": "a.png"}, "annotations": [{"result": [result]}]},
                                      {"data": {"filename": "a.png"}, "annotations": [{"was_cancelled": True}]}]))
        self.assertEqual(autolabel.import_review(export, roots=[root]), {cfg.relative(root): 1})
        self.assertEqual((root / "labels/a.txt").read_text(), "0 0.250000 0.400000 0.300000 0.400000\n")  # van -> Car
        self.assertEqual((root / "reviewed.txt").read_text(), "a.png\n")


class CopyTransfer(unittest.TestCase):
    def test_boxes_follow_the_registered_copy(self):
        import cv2

        rng = np.random.default_rng(0)
        base = cv2.GaussianBlur(rng.uniform(0, 255, (320, 320)).astype(np.uint8), (0, 0), 3)
        base[100:140, 100:140] = 255
        shifted = cv2.warpAffine(base, np.float32([[1, 0, 20], [0, 1, 10]]), (320, 320), borderMode=cv2.BORDER_REFLECT)
        folder = Path(tempfile.mkdtemp())
        cv2.imwrite(str(folder / "a.png"), base), cv2.imwrite(str(folder / "b.png"), shifted)
        matrix, value = autolabel.register(folder / "a.png", folder / "b.png")
        self.assertGreater(value, .95)
        (box,) = autolabel.warp_boxes([("Car", 1.0, (100, 100, 140, 140))], matrix, (320, 320))
        np.testing.assert_allclose(box[2], (120, 110, 160, 150), atol=1)

    def test_unaligned_copies_go_to_the_todo_list(self):
        import json
        from unittest.mock import patch

        root = Path(tempfile.mkdtemp())
        (root / "images").mkdir(), (root / "labels").mkdir()
        names = ["frame_1_png.rf.aa.jpg", "frame_1_png.rf.bb.jpg"]
        for n in names:
            Image.new("RGB", (320, 320)).save(root / "images" / n)
            (root / "labels" / n.replace(".jpg", ".txt")).write_text("")
        export = root / "export.json"
        export.write_text(json.dumps([{"data": {"filename": names[0]}, "annotations": [{"result": []}]}]))
        with patch.object(autolabel, "register", return_value=(None, 0.2)):
            autolabel.import_review(export, roots=[root])
        self.assertEqual((root / "review-todo.txt").read_text(), f"{names[1]}\n")
        self.assertEqual(autolabel.studio(root, out=root / "todo.json", todo=True), 1)
        export.write_text(json.dumps([{"data": {"filename": names[1]}, "annotations": [{"result": []}]}]))
        autolabel.import_review(export, roots=[root], transfer=False)
        self.assertFalse((root / "review-todo.txt").exists())

    def test_copies_are_grouped_by_frame(self):
        names = ["frame_1_png.rf.aa.jpg", "frame_1_png.rf.bb.jpg", "frame_2_png.rf.cc.jpg", "x.png"]
        groups = autolabel.copies_of([Path(n) for n in names])
        self.assertEqual({k: len(v) for k, v in groups.items()}, {"frame_1": 2, "frame_2": 1, "x": 1})


class Groups(unittest.TestCase):
    def test_copies_of_a_frame_share_the_day_group(self):
        names = ["vlcsnap-2023-09-12-09h03m02s111_png.rf.aaa.jpg", "vlcsnap-2023-09-12-09h03m02s111_png.rf.bbb.jpg",
                 "frame_12_png.rf.ccc.jpg"]
        groups = [dt_data.group_of(Path("data/raw/dt-v2/images") / n) for n in names]
        self.assertEqual(groups, ["dt-v2/2023-09-12", "dt-v2/2023-09-12", "dt-v2/frames"])

    def test_v3_chunks_without_gap_form_one_run(self):
        names = ["L1_20250627_070010_0.MF4LeftFront_7.png", "L1_20250627_070226_0.MF42LeftRear_35.png",
                 "L1_20250627_070913_0.MF4LeftFront_92.png"]  # 136 s, then 407 s gap
        groups = dt_data.v3_groups([Path(n) for n in names])
        self.assertEqual(list(groups.values()), ["dt-v3/run-070010", "dt-v3/run-070010", "dt-v3/run-070913"])

    def test_committed_split_keeps_groups_together(self):
        path = cfg.ROOT / "data/splits/dt-v2v3-split.csv"
        if not path.exists():
            self.skipTest("split not built yet")
        rows = data.read_manifest(path)  # raises if a group is in two splits
        size = Counter(r["split"] for r in rows.values())
        self.assertEqual(sum(size.values()), 4094)
        for split, share in dt_data.TARGET.items():
            self.assertAlmostEqual(size[split] / 4094, share, delta=.03)
        frames = Counter()
        for key, r in rows.items():
            match = dt_data.V2_NAME.match(Path(key).name)
            if match:
                frames[(match["frame"], r["split"])] += 1
        self.assertTrue(all(n == 3 for n in frames.values()))  # all three copies in one split


if __name__ == "__main__":
    unittest.main()
