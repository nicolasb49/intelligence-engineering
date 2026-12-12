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

- **`TRAIN_SSD`** in [results/kitti_cnn_ssd.ipynb](results/kitti_cnn_ssd.ipynb) trainiert alle SSD-Stufen direkt aus `data/raw/kitti`. Checkpoints (`*.pt`, gitignoriert), Validierungsverläufe und Messungen landen unter `runs/kitti/adas/` bzw. lokal unter `models/`.
- **`EVALUATE_HOLDOUT`** und **`RESOLUTION_STUDY`** werten die trainierten Modelle auf Validierung bzw. 1.701 Holdout-Bildern aus (benötigen lokale Checkpoints aus einem Trainingslauf).
- Das [Faster-R-CNN-Notebook](nick.ipynb) aus `main` verwendet denselben [KITTI-Datenlader](src/kitti.py), dieselben [Auswertungsfunktionen](src/evaluation.py) und seinen eigenen Split mit 768 Trainingsbildern.
- Das [YOLO-Modul](src/yolo.py) enthält den Vergleichsdetektor und das Training (`python -m src.yolo`).
