# Intelligence Engineering

In diesem Uni-Projekt vergleichen wir zwei 2D-Objektdetektoren auf KITTI-Straßenszenen. Git enthält Code, die feste Bildauswahl und DVC-Zeiger. DVC verwaltet den vollständigen Rohdatensatz und den KITTI-Modellstand für die Kommandozeile.

## Aktuelle SSD-Iteration

Das [Notebook](notebooks/kitti_objekterkennung.ipynb) beginnt mit zwei Forschungsarbeiten, der Fehleranalyse des bisherigen SSD und dem Vergleich mit dem neuen Modell. Drei Top-down-Verbindungen ergänzen die feineren Merkmalskarten des CNN um Kontext. Für das Weitertraining kommen 135 Bilder aus 33 zusätzlichen Fahrten hinzu. Die Zuordnung stammt aus `mapping/train_mapping.txt` und der 1-basierten Permutation in `mapping/train_rand.txt`. [KITTI-Devkit](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip) · [Zusätzliche Trainingsbilder](data/kitti-ssd-additional-train.csv)

Nach der Einrichtung lässt sich die Auswertung mit den veröffentlichten Gewichten ausführen. Für einen eigenen Trainingslauf den neu erzeugten Checkpoint angeben.

```bash
python -m src.evaluate_ssd_iteration
python -m src.training.pyramid_ssd
python -m src.evaluate_ssd_iteration --checkpoint runs/kitti/ssd-pyramid/best.pt
```

Auf denselben 1.701 Holdout-Bildern steigt die mAP von 10,72 % auf 11,50 %. Bei Score 0,25 findet der neue SSD fünf von 284 schmalen Personen und keinen von 66 schmalen Radfahrenden. Die Auswertung schreibt Werte für beide SSD-Modelle unter `runs/kitti/ssd-pyramid-evaluation/`. Das Notebook liest die [veröffentlichten Messwerte](docs/ssd-pyramid/evaluation.json) und den [Verlauf der Validierung](docs/ssd-pyramid/validation.csv).

## Aufgabe 2 · SSD und YOLOv8n im ADAS-Vergleich

Der [Versuchsbericht mit Modellentscheidung](docs/task2/vergleich.md) vergleicht den weitertrainierten SSD mit YOLOv8n auf 1.701 Bildern aus 24 zurückgehaltenen Fahrten. Beide verwenden dieselben KITTI-Trainings- und Validierungsfahrten. Der Bericht enthält Modellgrößen, Einzelbild- und Batchlatenzen, Durchsatz, AP je Klasse sowie vier Bildbeispiele.

Nach der Einrichtung lässt sich die Auswertung mit den veröffentlichten Gewichten wiederholen.

```bash
python -m src.compare_kitti
```

Die neuen Messwerte und markierten Bilder stehen unter `runs/kitti/comparison/`. Die [protokollierten Messwerte](docs/task2/metrics.json) und [einzelnen Laufzeiten](docs/task2/timings.csv) gehören zum veröffentlichten Lauf.

## Projekt einrichten

Die folgenden Befehle laufen unter macOS oder Linux mit Python 3.13.

```bash
git clone https://github.com/nicolasb49/intelligence-engineering.git
cd intelligence-engineering
git switch nicolas
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dvc pull
dvc status
```

Der voreingestellte DVC-Remote `storage` liegt im Ordner `intelligence-engineering-dvc-storage` neben dem Repository. Für einen neuen Klon auf einem anderen Rechner brauchst du Zugriff auf eine befüllte Kopie dieses Speichers. Wenn er bei dir unter einem anderen Pfad eingebunden ist, setze vor `dvc pull` die lokale Konfiguration mit `dvc remote modify --local storage url /pfad/zum/speicher`. Um ausschließlich die Rohdaten abzurufen, verwende `dvc pull data/raw/kitti.dvc`.

## Datenbestand

Die Lieferung enthielt die Bildordner in `data/data_object_image_2` und die Labels separat in `data/training/label_2`. Unter `data/raw/kitti/` liegen sie jetzt in der KITTI-Ordnerstruktur. Der Datenstand umfasst 12,57 GB.

| Ordner unter `data/raw/kitti/` | Inhalt |
| --- | --- |
| `training/image_2/` | 7.481 PNG-Straßenbilder der linken Farbkamera |
| `training/label_2/` | 7.481 gleichnamige Textdateien mit insgesamt 51.865 Annotationszeilen |
| `testing/image_2/` | 7.518 Testbilder ohne mitgelieferte Labels |

Jede Annotationszeile enthält die Kategorie, Trunkierung, Verdeckung, Beobachtungswinkel, vier 2D-Boxkoordinaten in Pixeln sowie 3D-Abmessungen, Position und Rotation. Im Bestand kommen Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc und DontCare vor. Die Experimente verwenden die 2D-Boxen für **Car, Truck, Cyclist und Pedestrian**. DontCare-Flächen zählen im Training nicht als positive Ziele. Das CNN berücksichtigt sie bei der Auswertung als Ignorierbereiche.

## Projektstruktur

| Pfad | Inhalt |
| --- | --- |
| [notebooks/kitti_objekterkennung.ipynb](notebooks/kitti_objekterkennung.ipynb) | Ergebnisse des ADAS-Vergleichs und frühere SSD- und YOLO-Funktionsversuche |
| [src/training/](src/training/) | Trainingsläufe für SSD und YOLOv8n |
| [src/](src/) | KITTI-Datenzugriff, SSD-Modell, Metriken und Inferenz |
| [data/](data/) | Feste Bildauswahl und DVC-Zeiger auf die KITTI-Rohdaten |
| [models/](models/) | DVC-Zeiger auf die veröffentlichten Gewichte und Validierungskurven des zugehörigen SSD-Laufs |
| `runs/kitti/` | Lokale Checkpoints, Messreihen und Vorhersagen |

## Notebook ausführen

Das Notebook öffnet mit der neuen SSD-Iteration und zeigt anschließend den früheren ADAS-Vergleich. Darunter lassen sich die früheren Versuche mit dem ursprünglichen SSD und dem kleinen YOLO-Funktionstest nach `dvc pull` wiederholen.

```bash
python -m jupyterlab notebooks/kitti_objekterkennung.ipynb
```

## Vergleichsmodelle trainieren

```bash
python -m src.training.refine_ssd
python -m src.training.yolo --comparison --device mps
```

Der SSD startet vom DVC-Checkpoint `models/kitti-ssd.pt`, YOLOv8n vom COCO-Checkpoint `models/yolov8n-coco.pt`. Auf einem Rechner ohne Apple-GPU lässt sich `--device cpu` verwenden. Der [Versuchsbericht](docs/task2/vergleich.md) beschreibt die Auswahl der Gewichte und die Auswertung eines eigenen Trainingslaufs.

## Frühere Trainingsläufe wiederholen

Die folgenden Befehle starten die Läufe einzeln aus dem Projektordner.

```bash
python -m src.training.ssd
python -m src.training.yolo
```

Der SSD trainiert zunächst auf 1.536, dann auf 3.886 Bildern. Jede Phase speichert den Stand mit der höchsten Validierungs-mAP. Der endgültige Checkpoint liegt unter `runs/kitti/ssd/kitti-ssd-full-best.pt`, die beiden Messreihen unter `validation.csv` und `validation-full.csv` im selben Ordner. YOLOv8n trainiert für den Funktionstest drei Epochen auf 40 Bildern. Sein Checkpoint liegt unter `runs/kitti/yolo*/weights/last.pt`.

### SSD auf einem eigenen Bild ausführen

```bash
dvc pull models/kitti-ssd-pyramid.pt.dvc
python -m src.predict_kitti_ssd data/raw/kitti/training/image_2/005069.png
```

Ersetze den Beispielpfad durch dein eigenes Bild. Unter `runs/kitti/ssd/predictions/` entstehen ein markiertes Bild und eine JSON-Datei mit Klasse, Score und Boxkoordinaten im Originalbild. Die Anzeigeschwelle lässt sich mit `--threshold` ändern (Standard 0,25). Für den eigenen Top-down-Trainingslauf gib `--checkpoint runs/kitti/ssd-pyramid/best.pt` an.

### YOLO-Funktionstest ausführen

Mit dem in DVC gespeicherten YOLO-Checkpoint kannst du die Inferenz direkt ausführen. Die drei Varianten verarbeiten das erste Validierungsbild, ein eigenes Bild oder die 50 Bilder der festen Auswahl.

```bash
python -m src.detect_road_objects
python -m src.detect_road_objects --image /pfad/zum/bild.png
python -m src.detect_road_objects --all
```

Die Ergebnisse stehen unter `runs/kitti/task2/`. Für ein Einzelbild entstehen ein annotiertes Bild und ein JSON-Bericht, für die gesamte Auswahl ein gemeinsamer Bericht. Nach dem kurzen Training können bei der Konfidenzschwelle 0,25 alle Vorhersagen herausfallen.

Der [Nachweis zur KITTI-Versionierung mit DVC](docs/task1/dvc-datensatz.md) dokumentiert v1, v2 und die geprüfte Wiederherstellung mit Screenshots.

## Datenstand aktualisieren

Ändere die Rohdaten unter `data/raw/kitti/` und prüfe bei einer neuen Auswahl auch die Bild-IDs in der Split-Datei. Versioniere anschließend die Daten und übertrage sie vor dem Git-Commit in den DVC-Speicher.

```bash
dvc add data/raw/kitti
dvc push data/raw/kitti.dvc
dvc status -c data/raw/kitti.dvc
git add data/raw/kitti.dvc data/kitti-smoke-split.json
```

Für einen neuen YOLO-Modellstand liefert `python -m src.training.yolo` den Pfad zum letzten Checkpoint. Kopiere diesen nach `models/kitti-yolov8n.pt`, führe `dvc add models/kitti-yolov8n.pt` und `dvc push models/kitti-yolov8n.pt.dvc` aus und committe den geänderten Modellzeiger in Git.
