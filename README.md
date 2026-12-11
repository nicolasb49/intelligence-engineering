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

## Experimente mit MLflow vergleichen

Zwei YOLOv8n-Läufe werden im MLflow-Experiment `adas-objekterkennung` getrackt. Lauf A trainiert mit den KITTI-Referenzlabels. Lauf B nimmt zusätzlich Bilder mit automatisch erzeugten YOLO-Labels (Score ≥ 0,50) dazu. Beide Läufe nutzen dieselben 512 Validierungsbilder und die Einstellungen von `train_comparison` in [src/yolo.py](src/yolo.py). Die Ergebnisse stehen in [docs/mlflow_vergleich.md](docs/mlflow_vergleich.md). Eine ausführliche Erklärung von Vorgehen, Code und Interpretation steht in [docs/mlflow_paper.pdf](docs/mlflow_paper.pdf).

Das Notebook [ml-flow.ipynb](ml-flow.ipynb) führt alle Schritte nacheinander aus und erklärt sie: Datensätze bauen, Fairness prüfen, beide Läufe trainieren und den Vergleich aus MLflow lesen. Dafür muss der MLflow-Server laufen. Dieselben Schritte gehen auch im Terminal:

```bash
source .venv/bin/activate
mlflow server --port 5000          # eigenes Terminal, UI: http://127.0.0.1:5000

python -m src.mlflow_data A        # Datensatz A unter data/mlflow-datasets/A
python -m src.train_mlflow --run-name A-baseline --data data/mlflow-datasets/A/data.yaml --epochs 5
python -m src.mlflow_data B --teacher runs/mlflow/A-baseline/weights/best.pt
python -m src.train_mlflow --run-name B-autolabels --data data/mlflow-datasets/B/data.yaml --epochs 5
python -m src.compare_mlflow A-baseline B-autolabels   # Markdown-Tabelle aus MLflow
```

- **Port 5000 unter macOS:** Auf `*:5000` lauscht auch der AirPlay-Empfänger. `http://localhost:5000` landet deshalb oft bei AirPlay (HTTP 403). Nutze `http://127.0.0.1:5000` oder schalte den AirPlay-Empfänger in den Systemeinstellungen aus.
- **Startgewichte:** `models/yolov8n-coco.pt` stammt aus `dvc pull models/yolov8n-coco.pt.dvc`. Es ist byte-identisch mit dem offiziellen `yolov8n.pt` von Ultralytics (md5 `95a24496…`).
- **Was pro Lauf geloggt wird:**
  - Parameter: Anzahl Trainings- und Validierungsbilder, Epochen, Datensatzversion, Modellvariante, Seed sowie alle Trainingseinstellungen
  - Metriken: Precision, Recall, mAP50, mAP50-95, mAP50 pro Klasse, Trainingszeit und Kurven pro Epoche
  - Artefakte: `results.png`, Confusion Matrix, PR-Kurve, `best.pt`, `data.yaml`, `dataset_info.json`
- **Datensatzversion:** Sie setzt sich zusammen aus dem DVC-Hash von `data/raw/kitti.dvc`, dem Hash der Split-Manifeste und bei B einem Hash der Auto-Labels.
- Das Skript schaltet die eingebaute MLflow-Anbindung von Ultralytics ab (`yolo settings mlflow=False`), damit kein zweiter Run entsteht. Die Einstellung bleibt danach in den Ultralytics-Einstellungen gesetzt.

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
