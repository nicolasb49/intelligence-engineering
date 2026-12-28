# Hauptmodell: Objekterkennung für die MirrorCam

Code: [src/detector](../../src/detector), Konfigurationen: [configs/detector](../../configs/detector), Daten-Audit: [dataset_audit.md](dataset_audit.md).

<!-- RESULTS -->

## Befehle

Alle Befehle laufen im Projektstamm mit aktivierter Umgebung (`source .venv/bin/activate`).

**1. Umgebung einrichten**

```bash
python3.13 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && mv yolov8n.pt models/yolov8n-coco.pt
```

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

**6. Checkpoint auswerten**

```bash
python -m src.detector.evaluate --config configs/detector/<name>.yaml --weights runs/detector/<name>/weights/best.pt
```

`--split test --final` wertet das Testset aus. Das ist nur für das fertig ausgewählte Modell gedacht, sonst ist das Testset verbraucht.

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

Das neue Manifest enthält alle bisherigen Zeilen unverändert und dazu die neuen Bilder. Der Bau bricht ab, wenn eine Sequenz in zwei Splits liegt, Pseudo-Labels in Validierung oder Test landen oder ein Bild keine Label-Datei hat. Bilder ohne Objekte brauchen eine leere Label-Datei. Das Manifestformat ist dasselbe wie in Nicks `src/mlops`.

**10. Modell austauschen**

```bash
python -m src.detector.select --run runs/detector/<name> --version 1.1
```

Das kopiert den Checkpoint nach `models/adas-detector.pt` und schreibt die Modellkarte [models/adas-detector.json](../../models/adas-detector.json) mit Prüfsumme, MLflow-Run, Datensatzversion, Schwellen und Messwerten.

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

- Boxen sind Pixel des Eingabebilds. `conf` und `iou` gelten pro Aufruf (`predict(bild, conf=0.4)`) oder für alle (`ObjectDetector(conf=0.4)`).
- Ein anderes Modell wählt `ObjectDetector(weights=...)` oder die Umgebungsvariable `ADAS_MODEL_WEIGHTS`. Jeder Ultralytics-Detektor funktioniert.
- Klassen und Reihenfolge: `Car` (mit Transportern), `truck`, `bus`, `pedestrian`, `cyclist` (Person samt Rad), `motorcycle`.
- AutoML kann `src.detector.train.run(config)` aufrufen. Die Funktion gibt Run-ID, Ordner und Validierungsbericht zurück.
