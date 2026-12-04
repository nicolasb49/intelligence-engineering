# KITTI · CNN/SSD und YOLOv8n für ADAS

Im [CNN-Notebook](results/kitti_cnn_ssd.ipynb) stehen der Aufbau des SSD, die Trainingsschleife, die Auswahl der Gewichte und die Inferenz in ausführbaren Zellen. Der Standardlauf lädt den veröffentlichten SSD und zeichnet seine Vorhersagen für ein KITTI-Bild. Die eingebetteten Ergebnisse des Modellvergleichs lassen sich auch ohne Daten oder Kernel lesen.

## Notebook ausführen

Im Projektstamm mit Python 3.13 ausführen.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dvc pull data/raw/kitti.dvc models/kitti-ssd-resolution.pt.dvc
jupyter lab results/kitti_cnn_ssd.ipynb
```

Der vollständige Vergleich und das erneute Training lassen sich unabhängig voneinander in der ersten Codezelle einschalten.

- **`EVALUATE_HOLDOUT`** berechnet die AP des SSD, seines Vorgängers und von YOLOv8n auf 1.701 Bildern. Für die beiden finalen Modelle misst das Notebook zusätzlich die CPU-Laufzeit und erzeugt annotierte Beispielbilder. Vorher `dvc pull models/kitti-ssd-pyramid.pt.dvc models/kitti-yolov8n-full.pt.dvc` ausführen.
- **`TRAIN_SSD`** trainiert alle SSD-Stufen aus den Rohdaten. Jede Stufe verwendet den im selben Lauf gewählten Vorgänger. Checkpoints, Validierungsverläufe und neue Messungen liegen unter `runs/kitti/adas/`.
- **`RESOLUTION_STUDY`** vergleicht drei Kombinationen von Auflösung und Ankergröße auf der Validierung. Dafür wird zusätzlich `models/kitti-ssd-pyramid.pt.dvc` benötigt.
- Das [Faster-R-CNN-Notebook](nick.ipynb) aus `main` verwendet seinen eigenen Split mit 768 Trainingsbildern. Beide Notebooks nutzen denselben [KITTI-Datenlader](src/kitti.py) und dieselben [Auswertungsfunktionen](src/evaluation.py). Das [YOLO-Modul](src/yolo.py) enthält den Vergleichsdetektor und sein optionales Training (`python -m src.yolo`).

## Welche DVC-Artefakte werden gebraucht?

| DVC-Ziel | Verwendung |
| --- | --- |
| `data/raw/kitti.dvc` | Straßenbilder und Annotationen für beide Notebooks |
| `data/task1/kitti.dvc` | Wiederhergestellter Stand mit 7.000 Bild-Label-Paaren für Aufgabe 1 |
| `models/kitti-ssd-resolution.pt.dvc` | Finaler SSD mit 960 × 288 Pixeln und kalibrierter Zwei-Ansichten-Inferenz |
| `models/kitti-ssd-pyramid.pt.dvc` | Veröffentlichter Vorgänger mit 640 × 192 Pixeln für den SSD-Vergleich |
| `models/kitti-yolov8n-full.pt.dvc` | Auf KITTI trainiertes YOLOv8n für den Holdout-Vergleich |
| `models/yolov8n-coco.pt.dvc` | COCO-Startgewichte für erneutes YOLO-Training |

`dvc pull` lädt alle sechs Ziele. DVC erwartet den konfigurierten Remote `storage` im Nachbarordner `../intelligence-engineering-dvc-storage`. Mit `dvc status` prüft man den Arbeitsstand, mit `dvc status -c` den Abgleich von Cache und Remote. Die [Split-Manifeste](data/splits/) sind mit Git versioniert.
