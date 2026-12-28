# Hauptmodell: Objekterkennung für die MirrorCam

Code: [src/detector](../../src/detector), Konfigurationen: [configs/detector](../../configs/detector), Daten-Audit: [dataset_audit.md](dataset_audit.md), Abgleich mit den Aufgabenstellungen: [anforderungen.md](../anforderungen.md).

## Kurzfassung

Das Hauptmodell ist ein **YOLOv8n**, feingetunt auf Daimler- und KITTI-Bildern. Version `1.0-provisional` ist ein **vorläufiger Kandidat**. Autos und Fußgänger erkennt es brauchbar. **Lkw, eine Pflichtklasse der Aufgabe, erkennt es nicht zuverlässig** (0 von 7 im Test), Busse gar nicht. Als Warnsystem ist es nicht geeignet.

| | Validierung (56 Bilder) | Test (46 Bilder) |
| --- | ---: | ---: |
| mAP50-95 | 0,401 | 0,237 |
| mAP50 | 0,545 | 0,443 |
| mAP50-95 Kernklassen (Car, pedestrian, cyclist) | 0,627 | 0,315 |
| Precision bei Confidence 0,25 | 0,90 | 0,85 |
| Recall bei Confidence 0,25 | 0,67 | 0,63 |

Die mAP-Werte der beiden Spalten sind nicht direkt vergleichbar: Die Validierung enthält sechs Klassen, der Test vier (kein Bus, kein Motorrad). Ein Bild dauert auf einem Apple M3 Pro 10 ms (GPU) oder 32 ms (CPU), ohne Dekodieren.

## Verfahren

**Architektur:** YOLOv8n mit COCO-Gewichten, alle Schichten weitertrainiert. Das Modell muss im Fahrzeug schnell laufen, und es gibt nur 197 gelabelte Daimler-Trainingsbilder. Im [KITTI-Vergleich](../../results/kitti_cnn_ssd.ipynb) war YOLOv8n doppelt so gut wie das eigene CNN/SSD (29,2 statt 14,1 % mAP) und doppelt so schnell. Das SSD bleibt als selbst gebaute Vergleichsbasis im Projekt. Dass YOLOv8n besser ist als andere YOLO-Größen, haben wir nicht gezeigt.

**Begriffe.** Die Vorlesung nennt den Ablauf „vortrainiertes YOLO labelt Bilder, Menschen korrigieren, danach neu trainieren“ *Self-Training* (Folien 40 bis 43). Die Fachliteratur trennt genauer:

| Begriff | Bedeutung | Im Projekt |
| --- | --- | --- |
| Transfer Learning, Fine-Tuning | vortrainierte Gewichte mit eigenen Labels weitertrainieren | ja, Hauptmodell |
| Self-Training im Sinn der Vorlesung | Modellvorschläge korrigieren und damit trainieren | ja: YOLOv8m schlug Labels für 249 Daimler-Bilder vor, 165 davon trainieren das Hauptmodell |
| Self-Training mit Pseudo-Labels | ein Modell (Lehrer) erzeugt Labels, die ungeprüft ins Training eines Schülers gehen | nur auf KITTI mit 131 Bildern, siehe CNN-Notebook. Im Hauptmodell nicht |
| Knowledge Distillation | ein kleines Modell lernt die Ausgaben oder Merkmale eines größeren | nein, von keiner Aufgabe verlangt |

Distillation würden wir erst mit vielen ungelabelten Fahrszenen testen und mit einem Lehrer, der auf unabhängig gelabelten Bildern besser ist. Die Modelle aus den Experimenten A bis C scheiden als Lehrer aus, wenn das jetzige Testset gelten soll, denn B und C wurden mit diesen Bildern trainiert.

**Klassen:** `Car` (mit Transportern), `truck`, `bus`, `pedestrian`, `cyclist`, `motorcycle`. Die Aufgabe nennt „bicycle“. Wir labeln Person und Rad zusammen als `cyclist`. **Abgestellte Fahrräder sind nicht gelabelt**, wie das Modell auf sie reagiert, ist nicht gemessen. Ob das genügt, müssen wir mit dem Dozenten klären.

**Daten**

| | Bilder | Herkunft |
| --- | ---: | --- |
| Training | 197 Daimler (je Epoche achtmal), 3.886 KITTI | 32 von Hand gelabelt, 165 korrigierte Vorschläge, KITTI-Referenz |
| Validierung | 56 Daimler | korrigierte Vorschläge, dieselben Bilder wie in A bis C |
| Test | 46 Daimler | 18 von Hand gelabelt, 28 korrigierte Vorschläge |

- **Fahrsequenzen sind unbekannt.** Die Zeit in `vlcsnap-<Zeit>` ist der Moment des Screenshots, nicht der Aufnahme. Der Split hält nur Blöcke von zehn Minuten Screenshot-Zeit zusammen. Zwischen Training und Validierung liegt deshalb wahrscheinlich dieselbe Sequenz: 30 von 56 Validierungsbildern haben ein fast gleiches Trainingsbild (Ähnlichkeit bis 0,997).
- **Testset:** die Hofbilder (Screenshots vom 13.09.2023 ab 13:20 Uhr) und alle `frame_*`-Bilder. Kein Testbild hat ein fast gleiches Trainingsbild (höchstens 0,801), einige zeigen aber dasselbe Testgelände. Der Preis: **Alle sieben handgelabelten Lkw liegen im Test**, im Daimler-Training ist kein einziger.
- Vier falsche Boxen sind über die Konfiguration ausgeschlossen, die gemeinsame Label-Datei bleibt unverändert.

**Auswahlregel** (festgelegt, bevor alle Läufe fertig waren und bevor das Testset benutzt wurde):

1. Es gewinnt das Rezept mit der höchsten mittleren mAP50-95 auf der Validierung über drei Seeds. Der Vorsprung muss auch auf den Validierungsbildern ohne fast gleiches Trainingsbild bestehen, und die Kernklassen dürfen nicht schlechter werden als die Streuung der Seeds.
2. Ausgeliefert wird der Seed mit der höchsten mAP50-95 auf der Validierung.
3. Die Schwelle bleibt bei Confidence 0,25.
4. Erst danach wird das Testset einmal ausgewertet. Das Ergebnis ändert die Auswahl nicht mehr.

**Messung:** [evaluate.py](../../src/detector/evaluate.py) bewertet alle Modelle gleich. Die eingebaute Ultralytics-Validierung liefert meist etwas höhere Werte, weil sie mehrere Klassen pro Box zulässt und Bilder anders auffüllt. Die Reihenfolge der vier Rezepte ist in beiden gleich. MLflow enthält beide (`val/...` und `ultralytics/...`). `val/precision` und `val/recall` gelten am Punkt mit dem besten F1, `val/op_...` bei der Schwelle der Anwendung.

## Ergebnisse

### Auswahl auf der Validierung

Mittelwert und Standardabweichung über die Seeds 42, 43 und 44. „Unähnlich“ sind die 26 Bilder mit einer Ähnlichkeit von höchstens 0,95.

| Rezept | mAP50-95 | Kernklassen | unähnliche Bilder | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `daimler-week3-recipe` (30 Epochen, Backbone eingefroren) | 0,326 ± 0,020 | 0,609 ± 0,008 | 0,272 ± 0,023 | 0,80 | 0,70 |
| `daimler-finetune` (alle Schichten) | 0,334 ± 0,011 | 0,595 ± 0,019 | 0,289 ± 0,012 | 0,82 | 0,63 |
| `daimler-kitti-init` (Start mit KITTI-Gewichten) | 0,348 ± 0,012 | 0,615 ± 0,009 | 0,295 ± 0,019 | 0,85 | 0,66 |
| **`daimler-kitti-joint`** (KITTI und Daimler zusammen) | **0,377 ± 0,025** | 0,621 ± 0,010 | **0,329 ± 0,019** | 0,87 | 0,68 |

- Nach der Regel gewinnt `daimler-kitti-joint`, ausgeliefert wird Seed 42. **Überlegen ist das Rezept damit nicht bewiesen:** Der Abstand zum zweiten ist etwa so groß wie die Streuung der Seeds und kommt nur von `truck`. Ohne `truck` und `bus` liegt `daimler-kitti-init` leicht vorn (0,522 statt 0,502).
- **Der Vergleich zeigt nicht, dass KITTI hilft.** Das Rezept unterscheidet sich auch in Batchgröße, Wiederholung und Trainingsdauer (rund 1.800 statt 320 Gewichtsupdates).
- Bildgröße 320 statt 640 war mit 0,275 klar schlechter (ein Seed).

### Vergleich mit Modellen ohne unser Training

Gefundene Objekte in der Validierung, Confidence 0,25, richtige Klasse. Die Labels entstanden aus Vorschlägen von YOLOv8m, deshalb steht ihre Herkunft dabei.

| Herkunft der Box | Boxen | YOLOv8n, COCO | YOLOv8m, COCO | **Hauptmodell** |
| --- | ---: | ---: | ---: | ---: |
| neu gezeichnet, weil YOLOv8m nichts Passendes vorschlug | 50 | 3 | 0 | **34** |
| Vorschlag, Box geändert | 26 | 4 | 14 | **20** |
| Vorschlag, nur Klasse geändert | 5 | 0 | 0 | **5** |
| Vorschlag unverändert | 23 | 8 | **22** | 11 |
| **alle** | 104 | 15 | 36 | **70** |

- **Das Fine-Tuning wirkt deutlich**, und das Modell ahmt YOLOv8m nicht nur nach: Es findet 34 der 50 Objekte, die YOLOv8m beim Vorlabeln übersehen hatte. Ein Leistungsvergleich mit YOLOv8m ist die Tabelle nur eingeschränkt, denn die erste Zeile benachteiligt es und die letzte bevorzugt es. Radfahrer sind für COCO-Modelle außerdem schwerer, weil COCO nur das Rad ohne Person kennt.
- **Bei Lkw ist das Hauptmodell auf der Validierung schlechter als das Startmodell** (1 statt 3 von 7). Alle Lkw-Treffer der COCO-Modelle liegen aber auf unveränderten Vorschlägen, die drei neu gezeichneten Lkw findet kein Modell. Ob das Training die Klasse verschlechtert hat, lässt sich mit sieben Lkw nicht entscheiden.

### Einmalige Auswertung auf dem Testset

Ausgewertet nach der Auswahl. Die beiden Vergleichsmodelle dienen nur der Einordnung.

| Modell | mAP50-95 | Kernklassen | gefunden (von 150) | Fehlalarme |
| --- | ---: | ---: | ---: | ---: |
| **Hauptmodell** | 0,237 | 0,315 | 94 | 16 |
| `daimler-week3-recipe`, bester Seed (44) | 0,236 | 0,315 | 94 | 32 |
| YOLOv8n, COCO | 0,176 | 0,232 | 36 | 13 |

- **Den mAP-Vorsprung aus der Validierung bestätigt der Test nicht.** Das Hauptmodell findet gleich viele Objekte wie das einfachere Woche-3-Rezept, macht aber halb so viele Fehlalarme. Weniger Fehlalarme sind das Ziel der Kameraerkennung (Projektfolie 4).
- **Pro Klasse gefunden:** Auto 68 von 104, Fußgänger 25 von 35, Radfahrer 1 von 4, **Lkw 0 von 7**. Auch die beiden Vergleichsmodelle finden keinen Lkw.
- Auf den 28 Hofbildern findet das Modell 80 von 121 Objekten, auf den 18 `frame_*`-Bildern nur 14 von 29 (je 8 Fehlalarme).
- Übersehen werden Lkw, Personen am Bildrand und kleine, dicht stehende Autos, in einem Fall auch ein Fußgänger mit Warnweste direkt vor der Kamera.

### Grenzen

- **Kleine, ausgewählte Auswertung.** Der Test hat 46 Bilder und vier Radfahrer. Das Bootstrap-Intervall der Kernklassen (0,25 bis 0,39) setzt unabhängige Bildgruppen voraus, die wir nicht belegen können. Aussagen über neue Strecken sind nicht möglich.
- **Seltene Klassen:** Im Daimler-Training gibt es 0 Lkw, 0 Busse und 6 Motorräder.
- **Keine leeren Bilder:** Wie oft das Modell auf leerer Straße Fehlalarm gibt, wissen wir nicht. Nacht, Regen und Schmutz fehlen ebenfalls.
- **Labels:** Die Validierung enthält bekannte Fehler, die für den Vergleich mit A bis C stehen blieben.
- **Nachvollziehbarkeit:** Acht der 13 Vergleichsläufe, darunter das Hauptmodell, liefen mit uncommitteten Änderungen (`git_dirty=true`). Konfiguration, Datensatzversion und Prüfsummen sind gespeichert, der genaue Code dieser Läufe nicht. Der Run des Hauptmodells (`14a60e46762744a3a92e48e8762fe774`) liegt im MLflow-Experiment `Default` statt `adas-hauptmodell`.

### Nächstes Training

Neu trainieren, sobald DT V2 oder V3 mit bekannten Fahrsequenzen und geprüften Labels vorliegt (Befehl 9). Vorher festlegen und nicht mehr ändern:

- Validierung und Test aus ganzen, neuen Fahrsequenzen, mit Lkw, Radfahrern und leeren Szenen, gelabelt ohne Modellvorschläge
- Mindest-Recall je Pflichtklasse bei fester Schwelle, erlaubter Verlust bei den Kernklassen und Latenzgrenze
- für die Frage, ob KITTI hilft: Vergleichsläufe mit gleich vielen Gewichtsupdates

Das jetzige Testset ist benutzt und darf keine weitere Auswahl steuern.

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

Mit `--set` lassen sich Werte der Konfiguration überschreiben: Architektur und Startgewichte (`model.*`), Datensatz (`data.*`), Ultralytics-Argumente (`train.*`, außer `split`, `data` und `cfg`), Gerät (`device`), Laufname (`name`, zugleich Ordner unter `runs/detector/`) und MLflow-Experiment (`mlflow.experiment`). Ohne `device` gilt CUDA vor Apple MPS vor CPU.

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

Für das nächste Hauptmodell braucht es einen **neuen Benchmark**: Validierung und Test bestehen nur aus neuen Fahrsequenzen. Die bisherigen 299 Bilder kommen entweder alle ins Training oder bleiben weg, das alte Testset wählt kein Modell mehr aus. Die Datei `daimler-main-split.csv` bleibt unverändert für den Vergleich mit den bisherigen Läufen. Das Manifest muss jedes Bild der verwendeten Quellen enthalten. Der Bau bricht ab, wenn eine Sequenz in zwei Splits liegt, Pseudo-Labels in Validierung oder Test landen oder ein Bild keine Label-Datei hat. Bilder ohne Objekte brauchen eine leere Label-Datei. `group` muss wirklich die Fahrsequenz sein, sonst sieht das Modell fast gleiche Bilder in Training und Auswertung. Das Manifestformat ist dasselbe wie in Nicks `src/mlops`.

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
{"model": "1.0-provisional", "image": {"width": 320, "height": 320}, "inference_ms": 14.2,
 "detections": [{"class_id": 0, "class_name": "Car", "confidence": 0.91,
                 "box": {"x1": 12.0, "y1": 40.5, "x2": 88.1, "y2": 97.3}}]}
```

- `predict` blockiert. In einem `async`-Endpunkt daher `await run_in_threadpool(detector.predict, data)` verwenden. Gleichzeitige Aufrufe sind sicher, laufen aber nacheinander.
- Unlesbare Dateien und falsche Arrays lösen `ValueError` aus, das Backend antwortet darauf am besten mit Status 400. Erlaubt sind JPEG, PNG, WebP und BMP bis 50 Megapixel. Die Dateigröße des Uploads muss das Backend begrenzen.
- Boxen sind Pixel des Eingabebilds. `conf` und `iou` gelten pro Aufruf (`predict(bild, conf=0.4)`) oder für alle (`ObjectDetector(conf=0.4)`).
- Ein anderes Modell wählt `ObjectDetector(weights=...)` oder die Umgebungsvariable `ADAS_MODEL_WEIGHTS`. Jeder Ultralytics-Detektor funktioniert.
- Bitte `class_name` verwenden, nicht `class_id`: Die Projektklassen heißen bei jedem Checkpoint gleich (auch COCO und KITTI), die Nummern unterscheiden sich. COCO-Modelle melden zusätzlich fremde Klassen.
- `models/adas-detector.pt` liegt nicht im Repository. Die Datei muss man sich im Team geben lassen, die Prüfsumme in der Modellkarte stellt sicher, dass es die richtige ist.
- AutoML kann `src.detector.train.run(config)` aufrufen. Die Funktion gibt Run-ID, Ordner und Validierungsbericht zurück.
