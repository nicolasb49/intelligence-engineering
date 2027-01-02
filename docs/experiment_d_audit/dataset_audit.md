# Dataset audit

Dataset version `dt-v2v3-d4c7574e65`, created by `python -m src.detector.audit`.

| Source | Annotation | Images | Unreadable | Duplicates | Without objects | Suspicious labels | Excluded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dt_v2 | pseudo | 2964 | 0 | 1 | 0 | 15 | 0 |
| dt_v3 | pseudo | 1130 | 0 | 15 | 349 | 26 | 0 |

Every image counted once, also if training repeats it within an epoch:

| Split | Images | Groups | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2810 | 8 | 2540 | 116 | 7 | 1235 | 932 | 3 |
| val | 615 | 4 | 1179 | 267 | 42 | 169 | 47 | 192 |
| test | 669 | 4 | 771 | 120 | 12 | 268 | 48 | 7 |

Identical images in more than one split: 0.

| Evaluation split | Images | Similar training image (> 0.95) | > 0.9 | Median similarity |
| --- | ---: | ---: | ---: | ---: |
| val | 615 | 0 | 23 | 0.681 |
| test | 669 | 2 | 74 | 0.794 |
