# Intelligence Engineering

In diesem Uni-Projekt vergleichen wir zwei 2D-Objektdetektoren auf KITTI-Straßenszenen. Git enthält Code, die feste Bildauswahl und DVC-Zeiger. DVC verwaltet den vollständigen Rohdatensatz und den KITTI-Modellstand für die Kommandozeile.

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
| [notebooks/kitti_objekterkennung.ipynb](notebooks/kitti_objekterkennung.ipynb) | Gemeinsame Auswertung für SSD und YOLOv8n mit Modellwahl, Bildbeispiel und CPU-Laufzeiten |
| [src/training/](src/training/) | Trainingsläufe für SSD und YOLOv8n |
| [src/](src/) | KITTI-Datenzugriff, SSD-Modell, Metriken und Inferenz |
| [data/](data/) | Feste Bildauswahl und DVC-Zeiger auf die KITTI-Rohdaten |
| [models/](models/) | DVC-Zeiger auf die veröffentlichten Gewichte und Validierungskurven des zugehörigen SSD-Laufs |
| `runs/kitti/` | Lokale Checkpoints, Messreihen und Vorhersagen |

## Notebook ausführen

Nach `dvc pull` nutzt das Notebook beide gespeicherten Modelle. Es berechnet die SSD-Testmetriken, zeigt die Vorhersagen beider Detektoren auf demselben Bild und misst ihre CPU-Laufzeiten.

```bash
python -m jupyterlab notebooks/kitti_objekterkennung.ipynb
```

## Training wiederholen

Die folgenden Befehle starten die Läufe einzeln aus dem Projektordner.

```bash
python -m src.training.ssd
python -m src.training.yolo
```

Der SSD trainiert zunächst auf 1.536, dann auf 3.886 Bildern. Jede Phase speichert den Stand mit der höchsten Validierungs-mAP. Der endgültige Checkpoint liegt unter `runs/kitti/ssd/kitti-ssd-full-best.pt`, die beiden Messreihen unter `validation.csv` und `validation-full.csv` im selben Ordner. YOLOv8n trainiert für den Funktionstest drei Epochen auf 40 Bildern. Sein Checkpoint liegt unter `runs/kitti/yolo*/weights/last.pt`.

### SSD auf einem eigenen Bild ausführen

```bash
dvc pull models/kitti-ssd.pt.dvc
python -m src.predict_kitti_ssd data/raw/kitti/training/image_2/005069.png
```

Ersetze den Beispielpfad durch dein eigenes Bild. Unter `runs/kitti/ssd/predictions/` entstehen ein markiertes Bild und eine JSON-Datei mit Klasse, Score und Boxkoordinaten im Originalbild. Die Anzeigeschwelle lässt sich mit `--threshold` ändern (Standard 0,25). Für einen eigenen Trainingslauf gib `--checkpoint runs/kitti/ssd/kitti-ssd-full-best.pt` an.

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
