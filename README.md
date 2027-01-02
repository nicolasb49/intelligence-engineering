# Objekterkennung für die Lkw-MirrorCam (ADAS)

Im [CNN-Notebook](results/kitti_cnn_ssd.ipynb) stehen der Aufbau des SSD, die Trainingsschleife, die Auswahl der Gewichte und die Inferenz in ausführbaren Zellen. Die eingebetteten Ergebnisse des Modellvergleichs lassen sich auch ohne Daten oder Kernel lesen.

## Setup & DVC-Zugriff im Team (Google Drive)

Im Projektstamm mit Python 3.13 ausführen.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Anschließend einmalig die privat geteilten Google-OAuth-Zugangsdaten des GCP-Projekts lokal hinterlegen (sie landen ausschließlich in `.dvc/config.local` und sind über `.gitignore` und `.dvc/.gitignore` vor Git-Commits geschützt — siehe [.dvc/config.local.example](.dvc/config.local.example)):

```bash
dvc remote modify --local gdrive gdrive_client_id "<CLIENT_ID>"
dvc remote modify --local gdrive gdrive_client_secret "<CLIENT_SECRET>"
```

Danach den KITTI-Datensatz laden und das Notebook starten:

```bash
dvc pull data/raw/kitti.dvc
jupyter lab results/kitti_cnn_ssd.ipynb
```

Voraussetzungen pro Teammitglied für `dvc pull`:
1. Das verwendete Google-Konto hat Lese-/Schreibrechte auf dem Drive-Ordner des Remotes `gdrive`.
2. Solange die OAuth-App in der Google Cloud Console im Testmodus läuft, ist das jeweilige Google-Konto dort als **Testnutzer** eingetragen (Refresh-Tokens laufen im Testmodus nach 7 Tagen ab, danach öffnet `dvc pull` den Login erneut).
3. `gdrive_client_id` und `gdrive_client_secret` werden nur privat geteilt und **niemals** in Git eingecheckt.

## Was liegt in DVC?

| DVC-Ziel | Inhalt |
| --- | --- |
| `data/raw/kitti.dvc` | Vollständiger KITTI-Datensatz (`training/image_2` mit 7.481 Bildern, `training/label_2` mit 7.481 Annotationen und `testing/image_2` mit 7.518 Bildern, ca. 12,57 GB) |
| `data/raw/daimler.dvc` | Daimler-Datensatz mit 299 Bildern (320 × 320), Labels unter [data/daimler](data/daimler) |
| `data/raw/dt-v2.dvc` | DT V2: 2.964 Bilder (988 Frames, je drei Roboflow-Augmentierungen) mit Lehrer-Labels im YOLO-Format, siehe [Experiment D](docs/experiment_d.md) |
| `data/raw/dt-v3.dvc` | DT V3: 1.130 Bilder einer Fahrt mit sechs Kameras, Lehrer-Labels im YOLO-Format |

`dvc pull` lädt alle Datensätze vom Standard-Remote `gdrive` (Google Drive). Mit `dvc status` prüft man den lokalen Stand, mit `dvc status -c` den Abgleich mit dem Remote. Die [Split-Manifeste](data/splits/) sind mit Git versioniert.

## Notebooks & Training

- **[results/kitti_cnn_ssd.ipynb](results/kitti_cnn_ssd.ipynb)** bündelt die gesamte Auswertung und Geschichte (Daten-Splits, Top-down-SSD, YOLOv8n-Vergleich und Self-Training) mit den Ergebnissen in den Cell Outputs. Die Checkpoints (`models/*.pt`) liegen nicht im Repository, ohne sie laufen nur die Zellen zu Daten und Splits. Über die Schalter am Notebook-Anfang (`TRAIN_SSD`, `TRAIN_YOLO`, `EXPORT_PSEUDO_LABELS`, `RETRAIN_STUDENT`, `RUN_FULL_EVALUATION`) lassen sich Trainings- und Komplettauswertungen bei Bedarf erneut anstoßen.
- **Gemeinsame Basismodule:** [src/kitti.py](src/kitti.py) und [src/evaluation.py](src/evaluation.py) stellen Datenlader, fahrtgetrennte Splits und Metriken bereit.
- **[results/daimler_prelabeling_experiments.ipynb](results/daimler_prelabeling_experiments.ipynb)** enthält die Arbeit auf dem Daimler-Datensatz (299 Bilder, Bilder per `dvc pull data/raw/daimler.dvc`): Pre-Labeling mit yolov8m, Korrektur in Label Studio, Zeitersparnis und Retraining (Woche 3) sowie die Experimente A (50 Handlabels), B (+ 193 korrigierte Auto-Labels) und C (wie B, stärkere Augmentation) mit MLflow (Woche 4).
- **[Experiment D](docs/experiment_d.md) (Woche 5):** DT V2 und V3 importieren, nach Fahrsequenzen aufteilen (70/15/15), mit einem auf V1 nachtrainierten Lehrer labeln, Bagging mit drei YOLOv8n gegen eine Baseline, Zusammenführen per NMS/WBF, alles in MLflow (`experiment-d-bagging`).
- **Hauptmodell für die MirrorCam:** [docs/detector](docs/detector/README.md) beschreibt Training, Auswertung und Einbindung des YOLOv8n-Detektors aus [src/detector](src/detector).
- **Aufgabenstellungen:** [docs/anforderungen.md](docs/anforderungen.md) zeigt, was erfüllt ist, was fehlt und wer zuständig ist.
- **[automl.ipynb](automl.ipynb)** sucht mit Optuna nach besseren Werten für Lernrate, Batchgröße und Helligkeitsänderung und vergleicht das Ergebnis mit einer Baseline (Experiment E, Woche 5).
- **Team-Notebook:** [nick.ipynb](nick.ipynb) enthält das Faster-R-CNN-Experiment auf dem eigenen Split (`data/splits/kitti-faster-rcnn-split.csv`) und nutzt dieselben Basismodule aus `src/`.

## Anwendung

Über eine Webseite lädt man ein Bild der MirrorCam hoch und bekommt es mit den erkannten Objekten zurück. Dahinter stecken drei Teile:

- **Backend** ([app/backend.py](app/backend.py), FastAPI): nimmt das Bild an, lässt das [Hauptmodell](docs/detector/README.md) darüber laufen und antwortet mit JSON.
- **Frontend** ([app/frontend.py](app/frontend.py), Streamlit): zeigt Original, Bild mit Boxen, Klassen, Konfidenz und Inferenzzeit. Das Modell läuft nur im Backend.
- **Monitoring** ([app/monitoring.py](app/monitoring.py), [Dashboard](app/pages/Monitoring.py)): Das Backend speichert jede Anfrage in einer SQLite-Datei. Die zweite Seite der Webseite zeigt daraus die Zahl der Bilder, mittlere Inferenzzeit, mittlere Konfidenz, erkannte Klassen und fehlgeschlagene Anfragen.

Vor dem ersten Start muss `models/adas-detector.pt` vorhanden sein. Die Datei liegt nicht im Repository, man bekommt sie im Team. Beim Start vergleicht das Backend ihre Prüfsumme mit [models/adas-detector.json](models/adas-detector.json).

**Lokal** braucht es zwei Terminals im Projektstamm, jeweils mit aktivierter venv:

```bash
uvicorn app.backend:app --port 8000
```

```bash
streamlit run app/frontend.py
```

**Mit Docker** startet beides zusammen. Der erste Build dauert ein paar Minuten:

```bash
docker compose up --build
```

Die Webseite liegt danach unter `http://localhost:8501`, die API-Dokumentation unter `http://localhost:8000/docs`. Im Container rechnet das Modell auf der CPU und ist deshalb langsamer als lokal auf einer GPU. `docker compose down` beendet beides, die Monitoring-Daten bleiben erhalten.

Die API lässt sich auch ohne Webseite benutzen:

```bash
curl -F "file=@bild.jpg" "http://localhost:8000/predict?conf=0.4"
```

Die Antwort sieht so aus, hier auf ein Objekt gekürzt:

```json
{
  "model": "1.0-provisional",
  "image": {"width": 320, "height": 320},
  "inference_ms": 23.25,
  "detections": [
    {"class_id": 0, "class_name": "Car", "confidence": 0.8767,
     "box": {"x1": 85.58, "y1": 44.57, "x2": 156.32, "y2": 96.71}}
  ],
  "api_ms": 28.54
}
```

Die Boxen sind in Pixeln des hochgeladenen Bildes angegeben. `conf` ist optional, ohne Angabe gilt 0,25.

| Variable | Wofür | Standard |
| --- | --- | --- |
| `ADAS_MODEL_WEIGHTS` | anderes Modell laden | Modell aus `models/adas-detector.json` |
| `ADAS_API_URL` | Adresse des Backends für das Frontend | `http://127.0.0.1:8000` |
| `ADAS_MONITORING_DB` | Datei für die Monitoring-Daten | `runs/monitoring/requests.db` |

Die Tests laufen mit `python -m unittest discover tests`.

## Experimente mit MLflow vergleichen

Zwei YOLOv8n-Läufe werden im MLflow-Experiment `adas-objekterkennung` getrackt. Lauf A trainiert mit den KITTI-Referenzlabels. Lauf B nimmt zusätzlich Bilder mit automatisch erzeugten YOLO-Labels (Score ≥ 0,50) dazu. Beide Läufe nutzen dieselben 512 Validierungsbilder und die YOLOv8n-Einstellungen des Vergleichs aus der Vorwoche (früher `train_comparison` in `src/yolo.py`, jetzt im [CNN-Notebook](results/kitti_cnn_ssd.ipynb)). Die Ergebnisse stehen in [docs/mlflow_vergleich.md](docs/mlflow_vergleich.md). Eine ausführliche Erklärung von Vorgehen, Code und Interpretation steht in [docs/mlflow_paper.pdf](docs/mlflow_paper.pdf).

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
- **Startgewichte:** `models/yolov8n-coco.pt` liegt nicht mehr in DVC. Es ist byte-identisch mit dem offiziellen `yolov8n.pt` von Ultralytics (md5 `95a24496…`) und lässt sich so anlegen: `python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && mv yolov8n.pt models/yolov8n-coco.pt`.
- **Was pro Lauf geloggt wird:**
  - Parameter: Anzahl Trainings- und Validierungsbilder, Epochen, Datensatzversion, Modellvariante, Seed sowie alle Trainingseinstellungen
  - Metriken: Precision, Recall, mAP50, mAP50-95, mAP50 pro Klasse, Trainingszeit und Kurven pro Epoche
  - Artefakte: `results.png`, Confusion Matrix, PR-Kurve, `best.pt`, `data.yaml`, `dataset_info.json`
- **Datensatzversion:** Sie setzt sich zusammen aus dem DVC-Hash von `data/raw/kitti.dvc`, dem Hash der Split-Manifeste und bei B einem Hash der Auto-Labels.
- Das Skript schaltet die eingebaute MLflow-Anbindung von Ultralytics ab (`yolo settings mlflow=False`), damit kein zweiter Run entsteht. Die Einstellung bleibt danach in den Ultralytics-Einstellungen gesetzt.

### Daimler · Experimente A, B und C

Dieselbe Frage auf dem Daimler-Datensatz, in den Abschnitten 7 und 8 von [results/daimler_prelabeling_experiments.ipynb](results/daimler_prelabeling_experiments.ipynb). Die Läufe `A_baseline` (50 von Hand gelabelte Bilder) und `B_auto_labeled` (dieselben 50 + 193 in Label Studio korrigierte Auto-Labels) sowie `C_augmentation` (Daten wie B, stärkere Drehung, Helligkeit und Skalierung; `AUGMENTATION_C`) liegen im MLflow-Experiment `daimler-experimente`. Alle nutzen dieselben 56 Validierungsbilder und die Retraining-Einstellungen aus Woche 3 (yolov8m, 30 Epochen; `RETRAIN_SETTINGS` in [src/daimler.py](src/daimler.py)). Der Split steht in [data/splits/daimler-ab-split.csv](data/splits/daimler-ab-split.csv). Vergleichstabelle, Lernkurven, Confusion Matrices, Leakage-Prüfung und Einschätzung sind im Notebook eingebettet.
