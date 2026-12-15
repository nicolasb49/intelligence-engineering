# KITTI · CNN/SSD und YOLOv8n für ADAS

Im [CNN-Notebook](results/kitti_cnn_ssd.ipynb) stehen der Aufbau des SSD, die Trainingsschleife, die Auswahl der Gewichte und die Inferenz in ausführbaren Zellen. Die eingebetteten Ergebnisse des Modellvergleichs lassen sich auch ohne Daten oder Kernel lesen.

## Setup & DVC-Zugriff im Team (Google Drive)

Im Projektstamm mit Python 3.13 ausführen.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Anschließend einmalig die privat geteilten Google-OAuth-Zugangsdaten des GCP-Projekts lokal hinterlegen (sie landen ausschließlich in [.dvc/config.local](.dvc/config.local) und sind über `.gitignore` und `.dvc/.gitignore` vor Git-Commits geschützt — siehe [.dvc/config.local.example](.dvc/config.local.example)):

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

`dvc pull` lädt genau diesen KITTI-Datensatz vom Standard-Remote `gdrive` (Google Drive). Mit `dvc status` prüft man den lokalen Stand, mit `dvc status -c` den Abgleich mit dem Remote. Die [Split-Manifeste](data/splits/) sind mit Git versioniert.

## Notebooks & Training

- **[results/kitti_cnn_ssd.ipynb](results/kitti_cnn_ssd.ipynb)** bündelt die gesamte Auswertung und Geschichte (Daten-Splits, Top-down-SSD, YOLOv8n-Vergleich und Self-Training) inklusive aller Modell-Checkpoints (`models/*.pt`) und Ergebnisse direkt in den Cell Outputs. Über die Schalter am Notebook-Anfang (`TRAIN_SSD`, `TRAIN_YOLO`, `EXPORT_PSEUDO_LABELS`, `RETRAIN_STUDENT`, `RUN_FULL_EVALUATION`) lassen sich Trainings- und Komplettauswertungen bei Bedarf erneut anstoßen.
- **Gemeinsame Basismodule:** [src/kitti.py](src/kitti.py) und [src/evaluation.py](src/evaluation.py) stellen Datenlader, fahrtgetrennte Splits und Metriken bereit.
- **Team-Notebook:** [nick.ipynb](nick.ipynb) enthält das Faster-R-CNN-Experiment auf dem eigenen Split (`data/splits/kitti-faster-rcnn-split.csv`) und nutzt dieselben Basismodule aus `src/`.

## MLflow-Workflow für alle Experimente (`src/mlops`)

Neue Experimente laufen in [experiments.ipynb](experiments.ipynb) nach immer demselben Ablauf, **unabhängig vom Modell** (YOLO, torchvision, selbst geschriebene Netze, einfache Regeln). `src/mlops/` legt fest, wie Daten, Tracking, Evaluation und Vergleich ablaufen; Modell und Training baut ihr selbst.

```python
from src.mlops import config, datasets, tracking, evaluate, compare

config.connect()                                   # MLflow-Server: mlflow server --port 5000
BASE = config.base(group="w4-autolabel", classes="daimler", split="data/splits/daimler.csv", seeds=[42, 43])
EXP  = config.extend(BASE, name="B-autolabels", sources=["daimler_manual", "daimler_corrected"])
data = datasets.build(EXP)                         # Leakage-Prüfung, dataset_version

for seed in EXP["seeds"]:
    with tracking.start(EXP, data, seed=seed, model="mein-modell", params=HP) as run:
        ...                                        # eigenes Modell + Training, run.log_epoch(epoch, loss=...)
        run.log_model(model)
        evaluate.detection(detector, data, run=run)   # detector: bild -> (boxes, scores, labels)

compare.table("w4-autolabel")                      # alle Varianten, Mittelwert ± Std über Seeds
```

| Modul | Aufgabe |
| --- | --- |
| `config.py` | Basis-Konfiguration einer Gruppe, `extend` für Abweichungen, Verbindung zu MLflow |
| `sources.py` | einheitliche Datenquellen (`label_studio`, `yolo_folder`, `autolabel`, `kitti`) und Gruppierung für leakage-freie Splits |
| `catalog.py` | **alle Datensätze des Projekts**: ein neuer Datensatz ist eine `register(...)`-Zeile |
| `datasets.py` | Split-Manifeste (`make_split`, `extend_split`), Datensatz bauen, Bootstrap; Ausgabe als `data.torch()`, `data.to_yolo()` oder Bild + Boxen |
| `tracking.py` | modellunabhängige MLflow-Runs: einheitliche Tags/Params, `log_epoch`, `log_model`, `timer`, Wiederverwendung über `find` |
| `evaluate.py` | dieselben Metriken für jedes Modell und jedes Ensemble (NMS/WBF): mAP50, mAP50-95, Precision, Recall, AP pro Klasse, Latenz |
| `compare.py` | Vergleichstabellen, Diagramme, AP pro Klasse, Abstand zur Baseline, Lernkurven, direkt aus MLflow |
| `adapters/yolo.py`, `adapters/torchvision.py` | optionale Helfer: Training/Logging für ein selbst konfiguriertes YOLO-Modell, Detektor-Wrapper, DataLoader |

**Neuer Datensatz:** in `src/mlops/catalog.py` registrieren, z. B. ungelabelte Bilder mit Auto-Labels:

```python
register("dt_v2", autolabel, images="data/raw/dt-v2/images", teacher="models/daimler-yolov8m.pt",
         conf=0.25, group="re:^(.*?)_frame", rename={"van": "Car"})
```

`group` bestimmt, welche Bilder zusammengehören (Zeitblock, Fahrt, Sequenz) und deshalb nie auf train/val/test verteilt werden. Neue Bilder kommen mit `datasets.extend_split` in ein bestehendes Split-Manifest, ohne dass sich val/test der bisherigen Experimente ändern.

**Jeder Run** trägt die Tags `group`, `experiment`, `variant`, `seed`, `model`, `dataset_version`, `eval_digest`, `fingerprint`, `git_commit`, `git_dirty`. `compare` sucht Runs über `group` und fasst die Seeds einer Variante zusammen. Die bisherigen Skripte (`src/mlflow_data.py`, `src/train_mlflow.py`, `src/compare_mlflow.py`) und `ml-flow.ipynb` bleiben für den KITTI-Testlauf unverändert.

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
