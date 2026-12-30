# Dataset audit

Dataset version `dt-v2v3-9b1b4b204b`, created by `python -m src.detector.audit`.

| Source | Annotation | Images | Unreadable | Duplicates | Without objects | Suspicious labels | Excluded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dt_v2 | pseudo | 2964 | 0 | 1 | 369 | 8 | 0 |
| dt_v3 | pseudo | 1130 | 0 | 15 | 493 | 28 | 0 |

Every image counted once, also if training repeats it within an epoch:

| Split | Images | Groups | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2810 | 8 | 1888 | 133 | 45 | 951 | 977 | 4 |
| val | 615 | 4 | 952 | 129 | 35 | 78 | 51 | 43 |
| test | 669 | 4 | 744 | 80 | 66 | 153 | 44 | 6 |

Identical images in more than one split: 0.

| Evaluation split | Images | Similar training image (> 0.95) | > 0.9 | Median similarity |
| --- | ---: | ---: | ---: | ---: |
| val | 615 | 0 | 23 | 0.681 |
| test | 669 | 2 | 74 | 0.794 |
