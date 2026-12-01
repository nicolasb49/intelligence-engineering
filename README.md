# KITTI · Datenversionierung und ADAS-Objekterkennung

**[Finales Notebook für Aufgabe 1 und 2](notebooks/kitti_adas_aufgaben_1_und_2.ipynb)**

Das Notebook führt vom wiederhergestellten KITTI-Datenstand über zwei SSD-Iterationen zur Modellentscheidung. Auf denselben 1.701 Holdout-Bildern erreicht der Top-down-SSD 11,50 % mAP und YOLOv8n 29,16 %. YOLOv8n ist der Kandidat für die Erprobung auf der Zielhardware.

## Wo liegt welche Aufgabe?

| Aufgabe | Inhalt im Notebook | Zugehörige Dateien |
| --- | --- | --- |
| 1 · Datenversionierung | v1 → v2 → v1, Änderung der Bildauswahl, DVC-Hashes und Nachweis aus einem frischen Klon | [DVC-Zeiger des Übungsdatensatzes](data/task1/kitti.dvc) · [Drei Nachweise](results/01-datenversionierung/) |
| 2 · SSD verbessern | Literatur, Fehleranalyse, klassenabhängige Bildauswahl, Top-down-Verbindungen, Epochenwahl und Kontrolle ohne die neuen Verbindungen | [Trainingskurven](results/02-objekterkennung/training/) · [Messwerte der SSD-Iteration](results/02-objekterkennung/ssd-iteration/) |
| 2 · Modelle vergleichen | Top-down-SSD gegen YOLOv8n, AP je Klasse, Größe, Batchlatenzen, Durchsatz, Bildbeispiele und ADAS-Entscheidung | [Finaler Modellvergleich](results/02-objekterkennung/modellvergleich/) · [Benchmark](src/compare_kitti.py) |

## Welche Artefakte werden gebraucht?

| Zweck | Benötigte Artefakte |
| --- | --- |
| Abgabe lesen oder Notebook ausführen | Das Notebook und die versionierten Ergebnisse unter `results/`. Die Tabellen und die Grafik lesen lokale CSV-/JSON-Dateien. Die Screenshots belegen Aufgabe 1. |
| Finalen Benchmark neu messen | [KITTI-Rohdaten](data/raw/kitti.dvc), [Split-Manifeste](data/splits/), [Top-down-SSD](models/kitti-ssd-pyramid.pt.dvc) und [YOLOv8n für KITTI](models/kitti-yolov8n-full.pt.dvc). Einzelmessungen und Detektionsboxen machen die veröffentlichten Tabellen und Bildbeispiele nachprüfbar. |
| Entwicklung reproduzieren | Der [SSD-Basisstand](models/kitti-ssd.pt.dvc) startet die erste Verfeinerung. Deren [ausgewählter Checkpoint](models/kitti-ssd-refined.pt.dvc) startet die Top-down-Iteration und dient als Referenz. Die [COCO-Gewichte](models/yolov8n-coco.pt.dvc) initialisieren das YOLO-Training. |
| Früheren Funktionstest ausführen | Der [40-Bilder-YOLO-Checkpoint](models/kitti-yolov8n.pt.dvc) und sein [Split](data/splits/kitti-smoke-split.json) gehören zu `src.detect_road_objects` und dem kurzen YOLO-Trainingslauf. |
| Eigene Läufe bearbeiten | `runs/kitti/` enthält lokale Trainingsstände, Vorhersagen und Logs. Die Abgabe lässt sich ohne diese Arbeitskopien lesen. `.dvc/cache/` und der DVC-Remote dienen der Daten- und Modellwiederherstellung. |

Die beiden bisherigen Aufgabenberichte sind im Notebook zusammengeführt. Der frühere Vergleich mit dem klassenabhängig trainierten SSD und die historischen Notebook-Ausgaben sind über den [Projektstand vor der Umstellung](https://github.com/nicolasb49/intelligence-engineering/tree/78327d2) abrufbar.

## Projekt einrichten

Aus dem Repository-Stamm, mit Python 3.13 unter macOS oder Linux:

```bash
git switch nicolas
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/kitti_adas_aufgaben_1_und_2.ipynb
```

DVC verwendet den Remote `storage` im Ordner `intelligence-engineering-dvc-storage` neben dem Repository. Auf einem anderen Rechner wird Zugriff auf einen befüllten Speicher benötigt. Ein abweichender Pfad lässt sich mit `dvc remote modify --local storage url /pfad/zum/speicher` konfigurieren.

## Messungen und Training wiederholen

Für die Übung zur Versionierung genügt `dvc pull data/task1/kitti.dvc`. Für den finalen Modellvergleich genügen die Rohdaten und die beiden ausgewählten Checkpoints.

```bash
dvc pull data/raw/kitti.dvc models/kitti-ssd-pyramid.pt.dvc models/kitti-yolov8n-full.pt.dvc
python -m src.compare_kitti
python -m src.predict_kitti_ssd data/raw/kitti/training/image_2/005069.png
```

Der Benchmark schreibt nach `runs/kitti/final-comparison/`. Die Einzelbild-Inferenz erzeugt ein markiertes Bild und eine JSON-Datei unter `runs/kitti/ssd/predictions/`. Mit `--checkpoint` lässt sich ein eigener SSD prüfen.

Die folgenden Befehle starten die historischen SSD-Phasen, die beiden Verfeinerungen und das volle YOLO-Training. Jede Verfeinerung startet vom zugehörigen veröffentlichten Checkpoint in `models/`. Zum erneuten Messen der SSD-Iteration dient `python -m src.evaluate_ssd_iteration`.

```bash
dvc pull
python -m src.training.ssd
python -m src.training.refine_ssd
python -m src.training.pyramid_ssd
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.training.yolo --comparison --device mps
```

Auf einem Rechner ohne Apple-GPU lässt sich für YOLO `--device cpu` verwenden. Der Benchmark akzeptiert mit `--ssd` und `--yolo` eigene Checkpoints. Die Trainingslogik liegt unter [src/training/](src/training/).
