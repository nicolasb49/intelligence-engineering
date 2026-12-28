# Dataset audit

Dataset version `daimler-kitti-c0f5857cf2`, created by `python -m src.detector.audit`.

| Source | Annotation | Images | Unreadable | Duplicates | Without objects | Suspicious labels | Excluded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| daimler_manual | manual | 50 | 0 | 0 | 0 | 0 | 0 |
| daimler_corrected | corrected | 249 | 0 | 0 | 0 | 2 | 4 |
| kitti | reference | 3886 | 0 | 0 | 0 | 3 | 0 |

Every image counted once, also if training repeats it within an epoch:

| Split | Images | Recordings | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 4083 | 86 | 13068 | 671 | 0 | 3365 | 1373 | 6 |
| val | 56 | 6 | 32 | 7 | 2 | 39 | 17 | 7 |
| test | 46 | 13 | 104 | 7 | 0 | 35 | 4 | 0 |

Identical images in more than one split: 0.

| Evaluation split | Images | Similar training image (> 0.95) | > 0.9 | Median similarity |
| --- | ---: | ---: | ---: | ---: |
| val | 56 | 30 | 39 | 0.951 |
| test | 46 | 0 | 0 | 0.636 |
