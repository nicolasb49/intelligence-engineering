# MLflow-Vergleich · YOLOv8n mit und ohne Auto-Labels

Die Experimente laufen im Notebook [ml-flow.ipynb](../ml-flow.ipynb) und werden im MLflow-Experiment `adas-objekterkennung` getrackt (Server: `mlflow server --port 5000`, UI: http://127.0.0.1:5000).

## Aufbau

- **A · Baseline:** 3.886 KITTI-Trainingsbilder mit Referenzlabels.
- **B · mit Auto-Labels:** dieselben Bilder plus 133 Zusatzbilder aus Trainingsfahrten mit unkorrigierten YOLO-Auto-Labels (Score ≥ 0,50, 195 Boxen). Erzeugt hat sie das Modell aus Lauf A.
- **Für beide gleich:** dieselben 512 Validierungsbilder und Labels (per SHA-256 geprüft). Kein Auto-Label stammt aus einer Validierungs- oder Holdout-Fahrt. Einstellungen wie in der Vorwoche: YOLOv8n ab COCO, 5 Epochen, imgsz 640, rect, batch 16, freeze 10, AdamW, lr0 0,001, Seed 42, dazu `plots=True`. Trainiert auf einem Apple M1 mit MPS.
- **Annahme:** Die in Label Studio korrigierten Labels liegen noch nicht vor. B zeigt deshalb den Ablauf mit unkorrigierten Auto-Labels.

## Ergebnis (aus MLflow gelesen mit `python -m src.compare_mlflow A-baseline B-autolabels`)

| Run | Precision | Recall | mAP50 | mAP50-95 | Trainingszeit (s) | Trainingsbilder | Validierungsbilder | Epochen | Seed | Datensatzversion | Run-ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A-baseline | 0.5990 | 0.5636 | 0.5547 | 0.3303 | 642 | 3886 | 512 | 5 | 42 | `A-kitti-ref_raw-d56edd9d_splits-188509a4` | `7bd7f84a08a04df3bae436a66a9bc878` |
| B-autolabels | 0.6706 | 0.5582 | 0.5895 | 0.3629 | 650 | 4019 | 512 | 5 | 42 | `B-kitti-ref+auto133_raw-d56edd9d_auto-8feb48ca` | `da3781aa0bf34f878abe89e0272dc700` |

| mAP50 pro Klasse | A | B | B − A | Objekte in Validierung | Auto-Label-Boxen in B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Car | 0,820 | 0,820 | −0,001 | 2.961 | 60 |
| Truck | 0,607 | 0,737 | +0,130 | 67 | 0 |
| Cyclist | 0,228 | 0,260 | +0,033 | 55 | 6 |
| Pedestrian | 0,563 | 0,541 | −0,022 | 246 | 129 |

## Haben die Auto-Labels geholfen?

Nominal ja: mAP50 steigt von 0,555 auf 0,590 (+0,035), mAP50-95 von 0,330 auf 0,363, Precision von 0,599 auf 0,671. Der Recall bleibt praktisch gleich (0,564 → 0,558). Die Trainingszeit ist fast identisch (642 s gegenüber 650 s).

**Belastbar ist der Unterschied nicht.**

- Pro Variante gibt es **nur einen Lauf mit einem Seed**. Innerhalb eines Laufs schwankt mAP50 von Epoche zu Epoche um 2,5 bis 4,9 Punkte, also ungefähr so viel wie der Abstand zwischen A und B.
- Der größte Gewinn kommt bei **Truck**, obwohl die Auto-Labels **keinen** Truck enthalten. Bei Pedestrian, der Klasse mit den meisten neuen Labels, sinkt der Wert. Der Effekt lässt sich also kaum auf die Auto-Labels zurückführen.
- `best.pt` wurde auf denselben Validierungsbildern ausgewählt, auf denen gemessen wird. Das gilt für beide Varianten gleich, macht die Werte aber etwas zu optimistisch.

Für eine belastbare Aussage braucht es mindestens 3 Seeds pro Variante (Mittelwert ± Standardabweichung), einen Endvergleich auf den 1.701 Holdout-Bildern und die korrigierten Labels aus Label Studio.
