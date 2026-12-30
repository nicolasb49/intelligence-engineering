# Dataset audit

Dataset version `dt-v2v3-b60aa10317`, created by `python -m src.detector.audit`.

| Source | Annotation | Images | Unreadable | Duplicates | Without objects | Suspicious labels | Excluded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dt_v2 | pseudo | 2964 | 0 | 1 | 159 | 19 | 0 |
| dt_v3 | pseudo | 1130 | 0 | 15 | 449 | 12 | 0 |

Every image counted once, also if training repeats it within an epoch:

| Split | Images | Groups | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2810 | 8 | 1888 | 133 | 45 | 951 | 977 | 4 |
| val | 615 | 4 | 1179 | 267 | 42 | 169 | 47 | 192 |
| test | 669 | 4 | 771 | 120 | 12 | 268 | 48 | 7 |

Identical images in more than one split: 0.

| Evaluation split | Images | Similar training image (> 0.95) | > 0.9 | Median similarity |
| --- | ---: | ---: | ---: | ---: |
| val | 615 | 0 | 23 | 0.681 |
| test | 669 | 2 | 74 | 0.794 |
