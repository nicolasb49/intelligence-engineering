# Nachvollziehbare Trainingsexperimente mit MLflow

**Fragestellung:** Wird YOLOv8n auf KITTI besser, wenn zu den manuell annotierten Trainingsbildern Bilder mit automatisch erzeugten Labels dazukommen? Und wie trackt man zwei solche Läufe so, dass der Vergleich fair ist?

Kurs Intelligence Engineering, DHBW · ADAS-Objekterkennung auf KITTI · Dezember 2026

---

## Zusammenfassung

Zwei YOLOv8n-Läufe wurden mit MLflow getrackt:

- **A** trainiert auf 3.886 KITTI-Bildern mit Referenzlabels.
- **B** nutzt zusätzlich 133 Bilder mit unkorrigierten Auto-Labels.

Einstellungen und Validierungsbilder sind identisch, das wird per Hash geprüft. B liegt nominal vorne (mAP50 0,555 → 0,590). Belastbar ist das aber nicht: Es gibt nur einen Lauf pro Variante, die Schwankung zwischen den Epochen ist ähnlich groß wie der Effekt, und der größte Gewinn kommt bei Lkw, obwohl die Auto-Labels keinen Lkw enthalten. Der Mehrwert liegt in der Pipeline: Jeder Lauf ist mit Datenstand, Einstellungen und Ergebnis reproduzierbar dokumentiert.

---

## 1 · Aufgabe

Die Aufgabe bestand aus fünf Teilen:

1. MLflow einrichten: Server auf Port 5000, Experiment `adas-objekterkennung`.
2. Ein wiederverwendbares Trainingsskript mit den Parametern Run-Name, `data.yaml`, Epochen und Datensatzversion schreiben.
3. Experiment A mit dem manuell gelabelten Datensatz und den Einstellungen der Vorwoche trainieren.
4. Experiment B mit zusätzlich korrigierten Auto-Labels, sonst identisch, trainieren.
5. Beide auf denselben Validierungsbildern auswerten, ohne Auto-Labels in der Validierung.

Pro Run werden Precision, Recall, mAP50, mAP50-95, Trainingszeit, Bildanzahlen, Epochen, Datensatzversion, Modellvariante und Seed geloggt, dazu `results.png`, die Confusion Matrix und `best.pt`.

---

## 2 · Grundlagen

### 2.1 MLflow in vier Begriffen

| Begriff | Bedeutung | In diesem Projekt |
| --- | --- | --- |
| **Tracking-Server** | Ein Prozess, der alle Läufe speichert und eine Web-UI anbietet | `mlflow server --port 5000`. Die Daten liegen in `mlflow.db` (SQLite), die Dateien in `mlartifacts/` |
| **Experiment** | Ordner für zusammengehörige Läufe | `adas-objekterkennung` |
| **Run** | Ein einzelner Trainingslauf | `A-baseline`, `B-autolabels` |
| **Params / Metrics / Artifacts** | Eingaben (fest) / Messwerte (Zahlen, auch pro Schritt) / Dateien | Seed, Epochen, Datensatzversion / mAP50, Loss pro Epoche / `results.png`, `best.pt` |

Alles, was innerhalb von `with mlflow.start_run(...)` geloggt wird, gehört zu einem Run. In der UI oder per `mlflow.search_runs` lässt sich später nachsehen, *womit* ein Ergebnis zustande kam.

### 2.2 Metriken

- **Precision** ist der Anteil der ausgegebenen Boxen, die richtig sind. Sie misst Fehlalarme.
- **Recall** ist der Anteil der echten Objekte, die gefunden werden. Er misst übersehene Objekte.
- **mAP50** ist die Fläche unter der Precision-Recall-Kurve, gemittelt über die Klassen. Ein Treffer zählt ab einer Überlappung (IoU) von 0,5.
- **mAP50-95** mittelt zusätzlich über strengere IoU-Schwellen bis 0,95 und bewertet damit auch, wie genau die Boxen sitzen.

Ultralytics misst Precision und Recall bei dem Konfidenz-Schwellwert, an dem der F1-Wert am höchsten ist. Dieser Schwellwert kann sich zwischen Läufen verschieben. **mAP hängt von keinem Schwellwert ab und ist daher die bessere Vergleichsgröße.**

### 2.3 Auto-Labels und Datensatzversion

Bei Auto-Labels sagt ein trainiertes Modell (der „Lehrer“) Boxen auf neuen Bildern vorher. Vorhersagen ab Konfidenz 0,50 werden als Labels übernommen. Ohne menschliche Korrektur gibt der Lehrer dabei seine Fehler an das neue Modell weiter.

Die Rohdaten sind mit DVC versioniert, die Splits als CSV mit Git. Aus beiden Hashes entsteht die Datensatzversion, die jeder Run als Parameter erhält.

---

## 3 · Ausgangslage im Repository

| Thema | Befund | Folge |
| --- | --- | --- |
| Framework | Ultralytics 8.4.216, YOLOv8n | Training über `YOLO(...).train(...)` |
| Einstellungen der Vorwoche | `train_comparison()` in `src/yolo.py`: COCO-Start, 5 Epochen, imgsz 640, `rect=True`, batch 16, freeze 10, AdamW, lr0 0,001, warmup 0,5, seed 42, `amp=False`, `workers=0`, **`plots=False`** | Für A und B übernommen. Nur `plots=True` gesetzt, sonst gäbe es weder `results.png` noch eine Confusion Matrix. Das Training selbst ändert sich dadurch nicht. |
| `data.yaml` | Gibt es nicht als Datei. Sie wurde jedes Mal in einem temporären Ordner erzeugt. | Eigene, dauerhafte Datensätze unter `data/mlflow-datasets/A` und `…/B` |
| Splits | 3.886 Train / 512 Val / 1.701 Holdout. Keine Fahrt kommt in zwei Splits vor. | Übernommen |
| „Manuell gelabelter“ Datensatz | Ein vom Team gelabelter KITTI-Satz ist nicht im Repo. Laut Notebook „unbelegt“. | Die **KITTI-Referenzlabels** (von Menschen annotiert) gelten als manuell gelabelt |
| Korrigierte Auto-Labels | Kein Label-Studio-Export vorhanden. Das Auto-Label-ZIP aus Woche 4 liegt nur im DVC-Remote, und der fehlt lokal. | B verwendet **unkorrigierte** Auto-Labels, neu erzeugt vom Modell aus A |
| Startgewichte | `models/yolov8n-coco.pt` fehlte lokal | Das offizielle `yolov8n.pt` heruntergeladen. Es ist **byte-identisch** mit dem DVC-Stand (MD5 `95a24496…`). |
| Rohdaten | `data/raw/kitti/...` sind Symlinks auf die externe SSD | Die SSD muss angeschlossen sein |
| Port 5000 | Unter macOS lauscht der AirPlay-Empfänger ebenfalls auf Port 5000. `localhost:5000` liefert dann HTTP 403 von „AirTunes“. | Tracking-URI `http://127.0.0.1:5000` |
| Hardware | Apple M1, 8 GB RAM, MPS verfügbar | Training auf `mps` |

---

## 4 · Versuchsaufbau

### 4.1 Die beiden Datensätze

| | A · Baseline | B · mit Auto-Labels |
| --- | --- | --- |
| Trainingsbilder | 3.886 mit KITTI-Referenzlabels | dieselben 3.886 + **133** Zusatzbilder mit Auto-Labels = 4.019 |
| Auto-Label-Boxen | 0 | 195 (129 Pedestrian, 60 Car, 6 Cyclist, 0 Truck) |
| Validierung | 512 Bilder, Referenzlabels | **dieselben** 512 Bilder und Labels |
| Datensatzversion | `A-kitti-ref_raw-d56edd9d_splits-188509a4` | `B-kitti-ref+auto133_raw-d56edd9d_auto-8feb48ca` |

Die Zusatzbilder stammen aus 135 Bildern aus Trainingsfahrten. Das Modell aus A hat sie gelabelt. Übernommen wurden nur Bilder mit mindestens einer Box, so wie in Woche 4.

### 4.2 Fairness

Damit sich nur die Trainingsdaten unterscheiden, prüft das Notebook vor dem Training von B fünf Bedingungen. Ist eine verletzt, bricht es ab.

| Prüfung | Ergebnis |
| --- | --- |
| Validierungsbilder in A und B identisch | erfüllt |
| Validierungslabels in A und B identisch (SHA-256 über alle Labeldateien) | erfüllt |
| Kein Auto-Label-Bild liegt in Validierung oder Holdout | erfüllt |
| Kein Auto-Label-Bild stammt aus einer Fahrt, die in Validierung oder Holdout vorkommt | erfüllt |
| Training B = Training A + Auto-Label-Bilder (sonst nichts) | erfüllt |

Die Prüfung über ganze Fahrten ist nötig, weil aufeinanderfolgende Frames einer Fahrt fast gleich aussehen. Anders als in Woche 4 starten A und B beide von den COCO-Gewichten. Dort hatte B auf dem fertigen A-Modell weitertrainiert.

Ganz gleich sind die Läufe trotzdem nicht. B hat rund 3 % mehr Trainingsschritte. MPS rechnet einige Operationen nicht deterministisch. Und die Auto-Labels hängen vom jeweiligen A-Lauf ab.

---

## 5 · Implementierung

```
ml-flow.ipynb            Notebook: führt alles nacheinander aus und erklärt es
src/mlflow_data.py       baut die Datensätze A und B (data.yaml, Labels, dataset_info.json)
src/train_mlflow.py      trainiert ein Modell und loggt alles in MLflow
src/compare_mlflow.py    liest die Runs aus MLflow und baut die Vergleichstabelle
docs/mlflow_vergleich.md Ergebnistabelle
```

### 5.1 Datensätze bauen (`src/mlflow_data.py`)

```
data/mlflow-datasets/A/
├── data.yaml              # path, train, val, names
├── dataset_info.json      # Version, Anzahlen, Hashes
├── images/train/*.png     # Symlinks auf data/raw/kitti/training/image_2
├── images/val/*.png
├── labels/train/*.txt     # eine Zeile pro Box: klasse cx cy w h (normiert 0–1)
└── labels/val/*.txt
```

Die Bilder werden nur verlinkt, nicht kopiert. Die KITTI-Labels in Pixelecken werden ins YOLO-Format umgerechnet, also Mittelpunkt und Größe relativ zum Bild:

```python
cx, cy = (left + right) / (2 * width), (top + bottom) / (2 * height)
w, h = (right - left) / width, (bottom - top) / height
rows.append(f"{CLASSES.index(name)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")
```

`build_a()` schreibt die Referenzlabels und die Datensatzversion. Sie besteht aus dem DVC-Hash der Rohdaten und einem Hash der Split-Dateien:

```python
"dataset_version": f"A-kitti-ref_raw-{raw[:8]}_splits-{splits_sha[:8]}"
```

`build_b(teacher)` prüft zuerst, dass kein Kandidat in Validierung oder Holdout liegt. Danach legt es dieselben Trainings- und Validierungsdaten wie A an und vergleicht den Hash der Validierungslabels. Zum Schluss lässt es den Lehrer jedes Zusatzbild labeln:

```python
result = model.predict(image_path(image_id), imgsz=640, conf=0.50, iou=0.50, max_det=100)[0]
rows = [f"{int(c)} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
        for c, (x, y, w, h) in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist())]
```

### 5.2 Training und Tracking (`src/train_mlflow.py`)

Notebook und Kommandozeile rufen dieselbe Funktion `train_and_log()` auf:

```python
settings.update({"mlflow": False})      # Ultralytics' eigene MLflow-Anbindung aus
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("adas-objekterkennung")
```

Die eingebaute MLflow-Anbindung von Ultralytics ist abgeschaltet, sonst würde ein zweiter Run entstehen. Dasselbe Dictionary mit den Einstellungen geht an das Training *und* an `log_params`. Was in MLflow steht, entspricht damit garantiert dem, was trainiert wurde:

```python
train_settings = dict(epochs=epochs, imgsz=640, rect=True, batch=16, freeze=10,
                      optimizer="AdamW", lr0=0.001, warmup_epochs=0.5, workers=0, seed=seed,
                      deterministic=True, amp=False, plots=True, fraction=fraction)
```

```python
with mlflow.start_run(run_name=run_name) as run:
    mlflow.set_tags({"git_commit": ..., "dataset_variant": ..., "dataset_description": ...})
    mlflow.log_params({"n_train_images": ..., "n_val_images": ..., "dataset_version": ...,
                       "model_variant": "yolov8n", "start_weights_md5": ..., "device": ...,
                       **train_settings})
    mlflow.log_artifact(data.yaml, "dataset"); mlflow.log_artifact(dataset_info.json, "dataset")
```

Ein Callback schickt nach jeder Epoche Loss und Validierungsmetriken an MLflow. Die Kurven wachsen dadurch schon während des Trainings:

```python
model.add_callback("on_fit_epoch_end", log_epoch)
```

```python
start = perf_counter()
model.train(data=..., device=..., project="runs/mlflow", name=run_name, **train_settings)
train_time = perf_counter() - start
```

Zum Schluss loggt die Funktion die Endmetriken von `best.pt`, darunter mAP50 pro Klasse, sowie Plots, Confusion Matrix und Gewichte. Ultralytics wählt `best.pt` nach dem höchsten mAP50-95.

### 5.3 Vergleich und Notebook

`src/compare_mlflow.py` liest die abgeschlossenen Runs per `mlflow.search_runs` direkt vom Server. Die Vergleichstabelle zeigt damit genau das, was in MLflow gespeichert ist.

| Abschnitt | Was passiert |
| --- | --- |
| 1 · Verbindung | `YOLO_VERBOSE=False` schaltet die Fortschrittsbalken ab. Dann den Server über `/health` prüfen und das Experiment setzen. |
| 2 · Datensatz A | `build_a()`, Anzeige von `dataset_info.json` |
| 3 · Experiment A | `train_and_log("A-baseline", ...)`, eine Zeile pro Epoche |
| 4 · Datensatz B | `build_b(run_a["best"])`: das A-Modell labelt die Zusatzbilder |
| 5 · Fairness | die fünf Fairness-Prüfungen mit `assert` |
| 6 · Experiment B | `train_and_log("B-autolabels", ...)` |
| 7 · Vergleich | Tabelle aus MLflow, Differenz B − A, mAP50 pro Klasse, Plots als heruntergeladene MLflow-Artefakte |
| 8 · Auswertung | Interpretation |

---

## 6 · Anleitung

Vorher drei Dinge prüfen: Die SSD ist angeschlossen, `models/yolov8n-coco.pt` existiert, und Port 5000 wird über `127.0.0.1` angesprochen. Dann den Server in einem eigenen Terminal im Projektordner starten:

```bash
source .venv/bin/activate
mlflow server --port 5000
```

Die UI läuft unter http://127.0.0.1:5000. Danach `ml-flow.ipynb` mit dem Kernel `.venv` Zelle für Zelle ausführen. Ein Lauf dauert auf dem M1 etwa 11 Minuten. Alternativ geht alles über die Kommandozeile:

```bash
python -m src.mlflow_data A
python -m src.train_mlflow --run-name A-baseline --data data/mlflow-datasets/A/data.yaml --epochs 5
python -m src.mlflow_data B --teacher runs/mlflow/A-baseline/weights/best.pt
python -m src.train_mlflow --run-name B-autolabels --data data/mlflow-datasets/B/data.yaml --epochs 5
python -m src.compare_mlflow A-baseline B-autolabels
```

Für den Vergleich in der UI wählt man das Experiment, hakt beide Runs an und klickt auf **Compare**. Unterschiedliche Parameter wie `dataset_version` werden dort hervorgehoben. Im einzelnen Run stehen unter *Model metrics* die Kurven und unter *Artifacts* die Plots und `best.pt`.

Weitere Seeds gibt man mit `--seed` an. Für die korrigierten Labels aus Label Studio genügt ein neuer Datensatz mit eigener `dataset_version`, der Trainingscode bleibt gleich.

---

## 7 · Ergebnisse

### 7.1 Endmetriken (`best.pt`, 512 Validierungsbilder)

| Metrik | A · Baseline | B · mit Auto-Labels | B − A |
| --- | ---: | ---: | ---: |
| Precision | 0,599 | 0,671 | +0,072 |
| Recall | 0,564 | 0,558 | −0,005 |
| mAP50 | 0,555 | 0,590 | +0,035 |
| mAP50-95 | 0,330 | 0,363 | +0,033 |
| Trainingszeit | 642 s | 650 s | +7 s |
| Trainingsbilder | 3.886 | 4.019 | +133 |
| Validierungsbilder | 512 | 512 | |

### 7.2 mAP50 pro Klasse

| Klasse | A | B | B − A | Objekte in der Validierung | Auto-Label-Boxen in B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Car | 0,820 | 0,820 | −0,001 | 2.961 | 60 |
| Truck | 0,607 | 0,737 | +0,130 | 67 | 0 |
| Cyclist | 0,228 | 0,260 | +0,033 | 55 | 6 |
| Pedestrian | 0,563 | 0,541 | −0,022 | 246 | 129 |

### 7.3 Verlauf pro Epoche (Validierung, aus `results.csv`)

| Epoche | A mAP50 | A mAP50-95 | B mAP50 | B mAP50-95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,553 | 0,320 | 0,559 | 0,325 |
| 2 | 0,533 | 0,318 | 0,566 | 0,336 |
| 3 | 0,552 | 0,327 | 0,570 | 0,341 |
| 4 | **0,554** | **0,330** | 0,541 | 0,323 |
| 5 | 0,529 | 0,319 | **0,590** | **0,362** |

Fett markiert ist jeweils die Epoche von `best.pt`.

---

## 8 · Interpretation

B erreicht ein um 3,5 Punkte höheres mAP50 und 7 Punkte mehr Precision bei gleichem Recall. Die Trainingszeit ist praktisch gleich. Gegen einen echten Effekt sprechen vier Beobachtungen:

1. **Nur ein Lauf pro Variante.** Datensatzeffekt und Zufall lassen sich nicht trennen.
2. **Die Schwankung ist so groß wie der Effekt.** mAP50 schwankt zwischen den Epochen bei A um 2,5 Punkte und bei B um 4,9 Punkte. Nach Epoche 4 hätte B sogar unter A gelegen.
3. **Der Gewinn passt nicht zu den Daten.** Der größte Zuwachs liegt bei Truck (+0,13), obwohl die Auto-Labels keinen Lkw enthalten. Bei Pedestrian, wo die meisten neuen Labels hinzukamen, sinkt der Wert. Truck hat nur 67 Validierungsobjekte und schwankt entsprechend stark.
4. **`best.pt` wird auf denselben Daten ausgewählt und gemessen.** Das macht die Werte eher etwas zu optimistisch.

> **Ergebnis:** Aus diesem Versuch lässt sich nicht schließen, dass die Auto-Labels die Leistung verbessern.

Belastbar wird der Vergleich mit 3–5 Seeds pro Variante (Mittelwert ± Standardabweichung), einem Endvergleich auf den 1.701 Holdout-Bildern, mehr Epochen und den korrigierten Labels.

---

## 9 · Einschränkungen und Fazit

Die Auto-Labels sind unkorrigiert und stammen vom Modell aus A. Die „manuellen“ Labels sind die KITTI-Referenzlabels. Gemessen wurde mit einem Seed auf einem M1.

Die Pipeline erfüllt die Aufgabe. Jeder Run hält Datenstand, Einstellungen, Startgewichte und Git-Commit fest und speichert Kurven, Endmetriken, Plots und `best.pt`. Die Fairness wird automatisch geprüft. Der Versuch zeigt auch, wozu das gut ist: Ohne den Blick auf die Klassen und den Verlauf pro Epoche hätte man +3,5 Punkte mAP50 leicht als Erfolg der Auto-Labels gewertet.

---

## Anhang A · Fehlersuche

| Problem | Ursache | Lösung |
| --- | --- | --- |
| `HTTP 403`, `Server: AirTunes` unter `localhost:5000` | macOS-AirPlay-Empfänger auf Port 5000 | `127.0.0.1:5000` verwenden oder AirPlay-Empfänger abschalten |
| UI zeigt keine Runs | Server aus einem anderen Ordner gestartet (andere `mlflow.db`) | Server im Projektordner starten |
| `FileNotFoundError` bei Bildern | SSD nicht angeschlossen (Symlinks ins Leere) | SSD anschließen |
| Zwei Runs pro Training | Ultralytics-MLflow-Anbindung aktiv | `yolo settings mlflow=False` (macht das Skript automatisch) |
| `Validation set of B differs from A` | Datensatz A neu gebaut, B noch alt (oder umgekehrt) | erst A, dann B neu bauen |
| Ausgabeordner heißt `A-baseline2` | Ordner existierte schon | Pfad aus der Ausgabe von `train_and_log` verwenden oder alten Ordner löschen |

## Anhang B · Was in jedem Run geloggt wird

| Art | Name | Beschreibung |
| --- | --- | --- |
| Parameter | `n_train_images`, `n_val_images`, `n_auto_label_images` | aus den Datensatzordnern gezählt |
| Parameter | `dataset_version`, `data_yaml` | Datenstand |
| Parameter | `model_variant`, `start_weights`, `start_weights_md5` | Modell und Startgewichte |
| Parameter | `epochs`, `seed`, `imgsz`, `batch`, `rect`, `freeze`, `optimizer`, `lr0`, `warmup_epochs`, `workers`, `amp`, `deterministic`, `plots`, `fraction`, `device` | Trainingseinstellungen |
| Tag | `git_commit`, `dataset_variant`, `dataset_description` | Kontext |
| Metrik | `precision`, `recall`, `mAP50`, `mAP50-95`, `mAP50_<Klasse>` | Endwerte von `best.pt` |
| Metrik | `train_time_s` | Wanduhrzeit von `train()` in Sekunden |
| Metrik pro Epoche | `train/box_loss`, `train/cls_loss`, `train/dfl_loss`, `val/*_loss`, `val/precision`, `val/recall`, `val/mAP50`, `val/mAP50-95`, `lr/pg0..2` | Kurven |
| Artefakt | `dataset/data.yaml`, `dataset/dataset_info.json` | Datensatzbeschreibung |
| Artefakt | `plots/results.png`, `plots/confusion_matrix*.png`, `plots/BoxPR_curve.png`, `plots/results.csv`, `plots/args.yaml` | Plots und Rohdaten |
| Artefakt | `weights/best.pt` | bestes Modell |
