"""Compatibility entry point for the KITTI YOLO trainer."""
from .training.yolo import export_subset, train

if __name__ == "__main__":
    print(train())
