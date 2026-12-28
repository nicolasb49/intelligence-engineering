# Hauptmodell: Objekterkennung für die MirrorCam

Code: [src/detector](../../src/detector), Konfigurationen: [configs/detector](../../configs/detector), Daten-Audit: [dataset_audit.md](dataset_audit.md).

<!-- RESULTS -->

## Verfahren

**Entscheidung: YOLOv8n mit Fine-Tuning, kein Teacher-Student-Training.** Das Modell soll in der MirrorCam schnell laufen, und es gibt nur 197 gelabelte Daimler-Trainingsbilder. Das kleinste YOLOv8 startet mit COCO-Gewichten und wird auf unsere sechs Klassen weitertrainiert. YOLOv8m aus Jonas' Experiment B kam auf denselben Daten zu ähnlichen Werten wie unser YOLOv8n (Ultralytics-Validierung der letzten Epoche: mAP50 0,572 und 0,567, je ein Lauf). Das beweist keine Gleichwertigkeit, liefert aber auch keinen Lehrer, der nachweislich besser ist.

| Begriff | Bedeutung | Hier verwendet? |
| --- | --- | --- |
| Transfer Learning | Gewichte aus einer anderen Aufgabe als Startpunkt | ja, COCO |
| Fine-Tuning | diese Gewichte mit eigenen Labels weitertrainieren | ja, alle Schichten |
| Pseudo-Labeling | ein Modell erzeugt Labels für ungelabelte Bilder | nein. Die 249 Labels stammen aus Pre-Labeling, wurden aber von Menschen korrigiert |
| Self-Training | ein Modell lernt aus seinen eigenen Pseudo-Labels | nein, siehe KITTI-Versuch im CNN-Notebook |
| Knowledge Distillation | ein kleines Modell lernt zusätzlich die Ausgaben oder Merkmale eines größeren | nein |

**Wann sich Distillation lohnt:** sobald es viele ungelabelte Fahrszenen gibt (DT V2 oder V3) und ein größeres Modell auf ungesehenen Szenen klar vorn liegt. Dieser Lehrer darf die Testbilder nicht gesehen haben. Die Gewichte aus den Experimenten A bis C scheiden deshalb aus. Übernehmen würden wir den Schüler, wenn er über drei Seeds mindestens 2 Prozentpunkte mAP50-95 der Kernklassen gewinnt, bei Fußgängern und Radfahrern nichts verliert und gleich schnell bleibt.

**Daten:** Trainiert wird mit 197 Daimler-Bildern und, je nach Kandidat, zusätzlich mit 3.886 KITTI-Bildern aus den Trainingsfahrten. Die 56 Validierungsbilder sind dieselben wie in den Experimenten A bis C. Neu ist ein Testset aus 46 Bildern, das vorher im Training von B und C lag: die Hofaufnahmen vom 13.09.2023 ab 13:20 Uhr und alle `frame_*`-Bilder. Aufnahmen liegen immer ganz in einem Split. Vier falsche Boxen sind über die Konfiguration ausgeschlossen (drei im Training, eine im Test), die gemeinsame Label-Datei bleibt unverändert.

**Auswahlregel** (festgelegt, bevor alle Läufe fertig waren und bevor das Testset benutzt wurde):

1. Es gewinnt das Rezept mit der höchsten mittleren mAP50-95 auf der Validierung über drei Seeds. Der Vorsprung muss auch auf den Validierungsbildern ohne fast gleiches Trainingsbild bestehen, und die Kernklassen (Car, pedestrian, cyclist) dürfen nicht schlechter werden als die Streuung der Seeds.
2. Ausgeliefert wird der Seed mit der höchsten mAP50-95 auf der Validierung.
3. Die Schwelle bleibt bei Confidence 0,25.
4. Erst danach wird das Testset einmal ausgewertet. Das Ergebnis ändert die Auswahl nicht mehr.

**Messung:** [evaluate.py](../../src/detector/evaluate.py) bewertet alle Modelle gleich. Die Werte liegen etwas unter denen der eingebauten Ultralytics-Validierung, weil diese mehrere Klassen pro Box zulässt und Bilder anders auffüllt. MLflow enthält beide (`val/...` und `ultralytics/...`). `val/precision` und `val/recall` gelten am Punkt mit dem besten F1, `val/op_...` bei der Schwelle der Anwendung.

## Befehle

Alle Befehle laufen im Projektstamm mit aktivierter Umgebung (`source .venv/bin/activate`).

**1. Umgebung einrichten**

```bash
python3.13 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p models
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && mv yolov8n.pt models/yolov8n-coco.pt
```

Nur `daimler-kitti-init.yaml` braucht zusätzlich `models/kitti-yolov8n-full.pt` aus dem CNN-Notebook.

**2. Daten holen** (Google-Zugang siehe [README](../../README.md); nach sieben Tagen ist ein neuer Login nötig)

```bash
dvc pull data/raw/daimler.dvc data/raw/kitti.dvc
```

**3. Daten prüfen:** Dateien, Duplikate, auffällige Labels, Klassen und Ähnlichkeit zwischen Training und Auswertung

```bash
dvc status
python -m src.detector.audit --config configs/detector/daimler-kitti-joint.yaml
python -m unittest discover tests
```

**4. Trainieren** (MLflow-Server in einem eigenen Terminal)

```bash
mlflow server --host 127.0.0.1 --port 5000
python -m src.detector.train --config configs/detector/<name>.yaml
python -m src.detector.train --config configs/detector/<name>.yaml --set name=test train.epochs=3 purpose=smoke
```

Mit `--set` lässt sich jeder Wert der Konfiguration überschreiben: Architektur und Startgewichte (`model.*`), Datensatz (`data.*`), alle Ultralytics-Argumente (`train.*`), Gerät (`device`), Laufname (`name`, zugleich Ordner unter `runs/detector/`) und MLflow-Experiment (`mlflow.experiment`). Ohne `device` gilt CUDA vor Apple MPS vor CPU.

**5. Abgebrochenes Training fortsetzen** (derselbe MLflow-Run läuft weiter; `train_time_s` zählt dann nur den letzten Abschnitt)

```bash
python -m src.detector.train --resume runs/detector/<name>
```

**6. Checkpoint auswerten und Kandidaten vergleichen**

```bash
python -m src.detector.evaluate --run runs/detector/<name>
python -m src.detector.evaluate --config configs/detector/<name>.yaml --weights anderes-modell.pt
python -m src.detector.compare runs/detector/<name> runs/detector/<name>-s43 runs/detector/<name>-s44
```

Mit `--split test --final --run-id <MLflow-Run>` wird das Testset ausgewertet. Das ist nur für das fertig ausgewählte Modell gedacht, sonst ist das Testset verbraucht. Läufe, die mit Testbildern trainiert wurden, lehnt das Skript ab. Bei fremden Gewichten ohne Laufordner, etwa aus den Experimenten A bis C, kann es das nicht erkennen.

**7. Inferenz**

```bash
python -m src.detector.infer bild.jpg --conf 0.3 --save ergebnis.jpg
```

**8. MLflow ansehen:** http://127.0.0.1:5000, Experiment `adas-hauptmodell`.

**9. Mit neuen Daten trainieren:** Zum Beispiel für DT V2 von Jan eine Konfiguration anlegen, die nur die neue Quelle ergänzt:

```yaml
base: daimler-kitti-joint.yaml
name: daimler-dtv2
data:
  name: daimler-dtv2
  split: data/splits/<neues-manifest>.csv      # Spalten key,group,split; group = Fahrsequenz
  sources:
    dt_v2:
      type: yolo_folder                        # images/ und labels/ im YOLO-Format
      annotation: corrected                    # pseudo, solange niemand die Labels geprüft hat
      images: data/raw/dt-v2/images
      labels: data/raw/dt-v2/labels
      names: [Car, truck, bus, pedestrian, cyclist, motorcycle]   # Reihenfolge in den Label-Dateien
      dvc: data/raw/dt-v2.dvc
```

Das neue Manifest enthält alle bisherigen Zeilen unverändert und dazu die neuen Bilder. Der Bau bricht ab, wenn eine Sequenz in zwei Splits liegt, Pseudo-Labels in Validierung oder Test landen oder ein Bild keine Label-Datei hat. Bilder ohne Objekte brauchen eine leere Label-Datei. `group` muss wirklich die Fahrt sein, sonst sieht das Modell fast gleiche Bilder in Training und Auswertung. Das Manifestformat ist dasselbe wie in Nicks `src/mlops`.

**10. Modell austauschen**

```bash
python -m src.detector.select --run runs/detector/<name> --version 1.1
```

Das braucht den laufenden MLflow-Server und eine Auswertung aus Schritt 6. Es kopiert den Checkpoint nach `models/adas-detector.pt` und schreibt die Modellkarte [models/adas-detector.json](../../models/adas-detector.json) mit Prüfsumme, MLflow-Run, Datensatzversion, Schwellen und Messwerten.

## Einbindung in Backend, Frontend und AutoML

```python
from src.detector.infer import ObjectDetector

detector = ObjectDetector()                     # einmal beim Start laden
result = detector.predict(await file.read())    # Bytes, Pfad, PIL-Bild oder RGB-Array
```

```json
{"model": "1.0", "image": {"width": 320, "height": 320}, "inference_ms": 14.2,
 "detections": [{"class_id": 0, "class_name": "Car", "confidence": 0.91,
                 "box": {"x1": 12.0, "y1": 40.5, "x2": 88.1, "y2": 97.3}}]}
```

- `predict` blockiert. In einem `async`-Endpunkt daher `await run_in_threadpool(detector.predict, data)` verwenden. Gleichzeitige Aufrufe sind sicher, laufen aber nacheinander.
- Unlesbare Dateien und falsche Arrays lösen `ValueError` aus, das Backend antwortet darauf am besten mit Status 400. Erlaubt sind JPEG, PNG, WebP und BMP bis 50 Megapixel. Die Dateigröße des Uploads muss das Backend begrenzen.
- Boxen sind Pixel des Eingabebilds. `conf` und `iou` gelten pro Aufruf (`predict(bild, conf=0.4)`) oder für alle (`ObjectDetector(conf=0.4)`).
- Ein anderes Modell wählt `ObjectDetector(weights=...)` oder die Umgebungsvariable `ADAS_MODEL_WEIGHTS`. Jeder Ultralytics-Detektor funktioniert.
- Klassen und Reihenfolge: `Car` (mit Transportern), `truck`, `bus`, `pedestrian`, `cyclist` (Person samt Rad), `motorcycle`.
- AutoML kann `src.detector.train.run(config)` aufrufen. Die Funktion gibt Run-ID, Ordner und Validierungsbericht zurück.
