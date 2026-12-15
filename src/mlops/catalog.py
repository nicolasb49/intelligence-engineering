"""The project's data sources. A new dataset is one register(...) line here.

Name a source after what it contains, not after the experiment that uses it: the same source
can feed several experiments. Paths are relative to the project root.
"""
from .sources import autolabel, kitti, label_studio, register, yolo_folder  # noqa: F401

DAIMLER_IMAGES = "data/raw/daimler/images"
DAIMLER_RENAME = {"van": "Car"}  # vans and cars form one class (see src/daimler.py)

# Daimler truck mirror-camera images (week 3/4)
register("daimler_manual", label_studio, export="data/daimler/manual-50.json",
         images=DAIMLER_IMAGES, group="time_block", rename=DAIMLER_RENAME)
register("daimler_corrected", label_studio, export="data/daimler/corrected-249.json",
         images=DAIMLER_IMAGES, group="time_block", rename=DAIMLER_RENAME)
# The uncorrected YOLO proposals for the same 249 images, e.g. to measure what the correction is worth
register("daimler_prelabels", label_studio, export="data/daimler/prelabels-249.json",
         images=DAIMLER_IMAGES, group="time_block", rename=DAIMLER_RENAME, use="predictions")

# KITTI reference labels (weeks 2-4), group = drive
register("kitti_reference", kitti)

# New datasets follow the same pattern, for example the DT datasets of week 5 (no labels yet):
# register("dt_v2", autolabel, images="data/raw/dt-v2/images", teacher="models/daimler-yolov8m.pt",
#          conf=0.25, group="re:^(.*?)_frame", rename=DAIMLER_RENAME)
# Once they are corrected in Label Studio:
# register("dt_v2_corrected", label_studio, export="data/dt-v2/corrected.json",
#          images="data/raw/dt-v2/images", group="re:^(.*?)_frame", rename=DAIMLER_RENAME)
# Or when they arrive as a YOLO dataset:
# register("dt_v3", yolo_folder, images="data/raw/dt-v3/images", names="data/raw/dt-v3/data.yaml",
#          group="folder")
