# Experiment D · Bagging-Ensemble auf DT V2 und V3

Woche 5, Folien 60 bis 65. Zuständig: Jan. Code: [dt_data.py](../src/detector/dt_data.py) (Import, Split), [autolabel.py](../src/detector/autolabel.py) (Labels), [bagging.py](../src/detector/bagging.py) (Training), [ensemble.py](../src/detector/ensemble.py) (Zusammenführen und Auswerten). Konfiguration: [dt-v2v3.yaml](../configs/detector/dt-v2v3.yaml).

**Frage der Folie 65:** Rechtfertigt der Gewinn an Erkennungsleistung durch drei YOLO-Modelle die dreifache Rechenzeit in einem Echtzeit-ADAS?

> ⏳ **Offen, bis die vier Läufe mit 30 Epochen fertig sind.** Die Antwort stützt sich auf die Testtabelle unten: mAP50-95 und Recall des Ensembles gegen die Baseline, und dagegen die Latenz (drei Modelle nacheinander kosten rund das Dreifache, siehe [Latenz](#latenz)).

## D1 · Datensatz

### Was in den Daten steckt

| | DT V2 | DT V3 |
| --- | ---: | ---: |
| Bilder | 2.964 | 1.130 |
| davon verschiedene Szenen | **988** (jede dreifach) | 1.130 |
| Größe | 320 × 320 | 320 × 320 |
| Herkunft | Screenshots (`vlcsnap-…`) und Videoframes (`frame_…`) der Testfahrten 2023, dieselben Fahrten wie DT V1 | eine durchgehende Fahrt von Lkw L963V1480 am 27.06.2025, sechs Kameras |
| Fahrsequenz erkennbar an | Aufnahmetag (5 Tage) bzw. Video (`frame_*`) | Aufnahmeblock ohne Lücke (10 Blöcke) |

- **DT V2 enthält jedes Bild dreimal.** Roboflow hat jeden der 988 Frames dreimal mit anderer Augmentierung exportiert (gekippt, geschert, heller/dunkler), erkennbar am gleichen Namen vor `.rf.<hash>`. Die drei Kopien sind keine unabhängigen Bilder: Liegen sie in verschiedenen Splits, sieht das Modell die Testszene im Training. Der Split hält sie deshalb immer zusammen.
- **DT V2 stammt aus denselben Fahrten wie DT V1.** 673 V2-Bilder haben ein fast gleiches V1-Bild (Ähnlichkeit > 0,95, Maß wie in [audit.py](../src/detector/audit.py)), keine Datei ist identisch. Experiment D nutzt V1 deshalb nicht (V1 dient nur als geprüfte Referenz für den Lehrer). Nach dem Split haben nur 19 Validierungs- und Testbilder ein fast gleiches V1-Bild, siehe [Grenzen](#grenzen).
- **Die Zeit im V2-Dateinamen ist die Zeit des Screenshots,** nicht der Aufnahme. Screenshots eines Tages können dieselbe Fahrt zeigen. Eine Fahrsequenz ist deshalb ein ganzer Aufnahmetag. Feiner ginge es nur mit Annahmen, die wir nicht prüfen können.
- **DT V3 ist eine Fahrt in Stücken von je etwa 136 s,** jedes Bild zeigt einen Moment aus einer von sechs Kameras (MF4 und MF42, je LeftFront, LeftRear, LFrontNear). Aufeinanderfolgende Stücke setzen dieselbe Straße fort. Eine Gruppe ist deshalb eine Folge von Stücken ohne Lücke; fehlt mehr als ein Stück (> 200 s), beginnt eine neue Gruppe. Die sechs Kameras eines Moments bleiben so immer zusammen.

### Split

| Split | Bilder | Anteil | Gruppen | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2.810 | 68,6 % | V2: 29.08., 31.08., 12.09., 13.09. · V3: 4 Blöcke (06:57, 07:09, 07:32, 09:34) | 1.888 | 133 | 45 | 951 | 977 | 4 |
| val | 615 | 15,0 % | V2: 27.09. · V3: 3 Blöcke (07:23, 08:29, 09:29) | 952 | 129 | 35 | 78 | 51 | 43 |
| test | 669 | 16,3 % | V2: `frame_*` (ein Video) · V3: 3 Blöcke (07:41, 07:59, 08:43) | 744 | 80 | 66 | 153 | 44 | 6 |

Objekte nach den Lehrer-Labels, jedes Bild einmal gezählt. Geprüft mit `python -m src.detector.audit --config configs/detector/dt-v2v3.yaml --output docs/experiment_d_audit` ([Bericht](experiment_d_audit/dataset_audit.md)): kein Bild in zwei Splits, **kein Validierungsbild und 2 Testbilder mit fast gleichem Trainingsbild** (Ähnlichkeit > 0,95).

Die Aufteilung wählt [dt_data.py](../src/detector/dt_data.py) automatisch unter allen Zuordnungen der 16 Gruppen: Jede Gruppe liegt ganz in einem Split, die Anteile liegen höchstens 3 % neben 70/15/15, Validierung und Test enthalten beide Datensätze und je mindestens 40 Lkw und 40 Radfahrer. Unter diesen gewinnt die Aufteilung mit den **wenigsten Validierungs- und Testbildern, die ein fast gleiches Trainingsbild haben.** Das war nötig: Die erste Fassung (nur nach seltenen Klassen gewählt) hatte 106 solche Bilder in der Validierung. Verschiedene Fahrten wiederholen dasselbe Manöver auf demselben Testgelände (V2: 29.08. und 12.09.), und V3 fährt um 07:09 und 09:34 dieselbe Strecke. Das erkennt keine Gruppierung nach Fahrten, nur der Bildvergleich. Das Manifest [dt-v2v3-split.csv](../data/splits/dt-v2v3-split.csv) ist in Git, ein Neubau muss dieselbe Datei ergeben. Alle Experimente (D, E und das nächste Hauptmodell) nutzen dieselbe Validierung und denselben Test.

Die Folie nennt 2.800/600/600 bei rund 4.000 Bildern. Mit 4.094 Bildern und ganzen Fahrsequenzen ergeben sich die Zahlen oben. Die Bootstrap-Stichproben haben die Größe des Trainingssplits.

### Labels

Die Datensätze kommen ohne Labels. Sie stammen von einem **Lehrer-Modell**, also Self-Training im Sinn der Vorlesung (Folie 40 bis 43).

**Welcher Lehrer?** Gemessen mit `python -m src.detector.autolabel check --split-file data/splits/daimler-main-split.csv --split val` auf den 56 geprüften Validierungsbildern des Daimler-Datensatzes (V1, gleiche Kamera wie V2, dieselben Bilder wie in A bis C), AP50 pro Klasse, gleiche Zuordnung COCO → Projektklassen für alle:

| Lehrer | mAP50 | mAP50-95 | Car | truck | bus | pedestrian | cyclist | motorcycle | CPU s/Bild |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8m, COCO | 0,333 | 0,267 | 0,71 | 0,42 | 0,40 | 0,32 | 0,05 | 0,09 | 0,74 |
| YOLOv8x, COCO | 0,421 | 0,279 | 0,71 | **0,47** | 0,50 | 0,39 | 0,10 | **0,36** | 2,1 |
| YOLOv8s, auf V1 nachtrainiert | 0,457 | 0,308 | **0,79** | 0,00 | 0,00 | **0,87** | **0,93** | 0,15 | 0,24 |
| **YOLOv8s nachtrainiert + YOLOv8m für truck/bus** | **0,608** | **0,457** | **0,79** | 0,25 | **0,66** | **0,87** | **0,93** | 0,15 | 0,98 |
| dasselbe, YOLOv8s (COCO) für truck/bus | 0,556 | 0,396 | 0,79 | 0,18 | 0,41 | 0,87 | 0,93 | 0,15 | 0,48 |
| dasselbe mit imgsz 320 statt 640 | 0,438 | 0,305 | 0,65 | 0,18 | 0,02 | 0,82 | 0,96 | 0,00 | – |

Objekte in diesen 56 Bildern: 32 Car, 7 truck, 2 bus, 39 pedestrian, 17 cyclist, 7 motorcycle. Auf allen 299 geprüften Bildern kommen die COCO-Modelle auf mAP50 0,305 (m) und 0,339 (x).

- **COCO-Modelle erkennen Fußgänger und Radfahrer auf diesen Bildern kaum.** Die Radfahrer sind meist Dummys auf Testplattformen. COCO sieht darin eine Person, aber kein Fahrrad (COCO kennt nur das Rad ohne Person), also wird ein Fußgänger daraus. YOLOv8x ist kaum besser als YOLOv8m, aber dreimal so langsam.
- **Ein auf V1 nachtrainierter Lehrer** ([daimler-week3-recipe.yaml](../configs/detector/daimler-week3-recipe.yaml) mit YOLOv8s statt YOLOv8n, 197 geprüfte Trainingsbilder, Backbone eingefroren) erkennt Fußgänger und Radfahrer sehr gut. **Lkw und Busse kennt er nicht**, weil im Daimler-Training keine liegen (alle sieben handgelabelten Lkw sind im Test). Deshalb übernimmt YOLOv8m (COCO) diese beiden Klassen, aber nur dort, wo der nachtrainierte Lehrer nicht schon ein Objekt sieht: Transporter heißen bei uns `Car`, COCO nennt sie oft `truck`.
- **Geplant waren 30 Epochen.** Das Training auf zwei CPU-Kernen wurde zweimal wegen Speichermangel abgebrochen, wir nehmen den besten Stand nach **Epoche 14** (Ultralytics-Validierung mAP50 0,462, seit Epoche 12 zwischen 0,45 und 0,46). Die Gewichte liegen als `models/dt-teacher-v1-yolov8s.pt` in DVC, Prüfsumme in `autolabel.json`.
- **Zu optimistisch für den Lehrer:** 30 der 56 Bilder haben ein fast gleiches Trainingsbild des Lehrers ([Hauptmodell-Doku](detector/README.md#verfahren)). Der Abstand zu den COCO-Modellen ist trotzdem bei Fußgängern und Radfahrern so groß, dass die Wahl nicht davon abhängt.
- **DT V3 bekommt YOLOv8m (COCO) als Lehrer.** V3 zeigt echten Straßenverkehr mit einer anderen Kamera. Auf Stichproben hielt der nachtrainierte Lehrer dort ein Verkehrsschild für einen Radfahrer und übersah ein großes Auto direkt neben der Kamera, das COCO fand. Für V3 gibt es keine geprüften Labels, die Wahl beruht auf diesem Augenschein. Die V3-Labels sind deshalb die unsichersten und sollten zuerst geprüft werden.
- **Schwellen:** nachtrainierter Lehrer Car 0,45, pedestrian 0,60, cyclist 0,30 (beste F1 auf den 56 Bildern), truck, bus, motorcycle 0,25 (zu wenige Objekte zum Einstellen). COCO 0,25 für alle.

**Ergebnis:**

| | Lehrer | Bilder | ohne Objekte | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DT V2 | YOLOv8s nachtrainiert + YOLOv8m für truck/bus | 2.964 | 369 | 1.926 | 157 | 37 | 1.071 | 1.064 | 43 |
| DT V3 | YOLOv8m (COCO) | 1.130 | 493 | 1.658 | 185 | 109 | 111 | 8 | 10 |

Auf Stichproben sitzen die Boxen meist richtig, typische Fehler sind übersehene Personen am Rand, ferne Lkw ohne Box und vereinzelt Pfosten oder Schilder als Person oder Radfahrer. Motorräder sind praktisch nur im Validierungstag (43 von 53), das Modell kann sie kaum lernen. Motorrad ist keine Pflichtklasse.

**Prüfung.** Die Labels sind unkorrigierte Vorschläge (`annotation: pseudo`). Für das Training ist das zulässig, für Validierung und Test eigentlich nicht ([data.py](../src/detector/data.py) lehnt das ab). Experiment D erlaubt es mit `pseudo_eval` und schreibt das in jeden MLflow-Lauf (`eval_labels`). Der Vergleich Baseline gegen Ensemble bleibt fair, weil alle auf denselben Labels gemessen werden. Die absoluten Werte messen aber die Übereinstimmung mit dem Lehrer.

Für geprüfte Labels in Validierung und Test (Ziel für das Hauptmodell):

```bash
python -m src.detector.autolabel studio --root data/raw/dt-v2 --manifest data/splits/dt-v2v3-split.csv --splits val test --out data/dt-review/dt-v2-val-test.json
python -m src.detector.autolabel studio --root data/raw/dt-v3 --manifest data/splits/dt-v2v3-split.csv --splits val test --out data/dt-review/dt-v3-val-test.json
# in Label Studio importieren, Vorschläge korrigieren, als JSON exportieren, dann:
python -m src.detector.autolabel review export.json
# Kopien, die sich nicht ausrichten ließen (auf DT V2/V3: 4 von 512), stehen in review-todo.txt:
python -m src.detector.autolabel studio --root data/raw/dt-v2 --todo --out data/dt-review/dt-v2-todo.json
```

Von jedem V2-Frame wird nur eine der drei Kopien geprüft, `review` überträgt die Boxen per Bildregistrierung auf die beiden anderen (Median der Übereinstimmung 0,999). Zusammen sind es 256 V2- und 516 V3-Bilder statt 1.284.

`review` schreibt die korrigierten Boxen in die Label-Dateien und die Bildnamen in `data/raw/dt-v*/reviewed.txt` (in der Konfiguration als `reviewed` eingetragen). Diese Bilder zählen dann als `corrected`. Sind alle Validierungs- und Testbilder geprüft, fällt `pseudo_eval` aus der Konfiguration weg; fehlt dann noch ein Bild, meldet `audit` es mit Namen. Label Studio braucht dafür `LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true` und `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<Projekt>/data/raw` und diese Label-Konfiguration:

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="Car"/><Label value="truck"/><Label value="bus"/>
    <Label value="pedestrian"/><Label value="cyclist"/><Label value="motorcycle"/>
  </RectangleLabels>
</View>
```

### DVC

| DVC-Ziel | Inhalt |
| --- | --- |
| `data/raw/dt-v2.dvc` | `images/` (2.964), `labels/` (YOLO-Format, Klassenreihenfolge `Car, truck, bus, pedestrian, cyclist, motorcycle`), `autolabel.json` (Lehrer, Prüfsumme, Schwellen) |
| `data/raw/dt-v3.dvc` | dasselbe für die 1.130 V3-Bilder |
| `models/dt-teacher-v1-yolov8s.pt.dvc` | der nachtrainierte Lehrer (22 MB), damit die Labels nachvollziehbar bleiben. YOLOv8m lädt Ultralytics selbst |

Label-Korrekturen ändern nur einzelne Dateien, `dvc push` lädt dann nur diese hoch.

## D2 · Bagging

### Verfahren

| Lauf | Trainingsdaten | sonst |
| --- | --- | --- |
| `d-baseline` | alle 2.810 Trainingsbilder je einmal | YOLOv8n ab COCO, Einstellungen aus [base.yaml](../configs/detector/base.yaml) mit 30 Epochen, Patience 10, Batch 16, imgsz 640 |
| `d-bag1` bis `d-bag3` | je 2.810 Bilder mit Zurücklegen gezogen (Seed 1, 2, 3) | identisch |

- **Bootstrap** ([data.py](../src/detector/data.py), `bootstrap: {seed}`): zieht aus den Trainingsbildern so viele, wie es gibt, mit Zurücklegen. Ein gezogenes Bild steht so oft im Datensatz, wie es gezogen wurde. Im Mittel enthält eine Stichprobe 63 % der Bilder, der Rest fehlt. Validierung und Test werden nie gezogen (Unit-Test). Die drei Kopien eines V2-Frames werden einzeln gezogen, wie jedes andere Bild.
- **Gleiche Rechenmenge:** Jedes Mitglied sieht pro Epoche gleich viele Bilder wie die Baseline.
- **Zusammenführen** ([ensemble.py](../src/detector/ensemble.py)): Jedes Modell sagt jedes Bild einmal vorher (Score ≥ 0,001, eigene NMS). **NMS** (Pflicht) wirft alle Boxen der drei Modelle zusammen und behält pro Klasse die stärkste eines Clusters (`torchvision.ops.batched_nms`, IoU 0,7 wie bei den Einzelmodellen). **WBF** (optional, `--fusion nms wbf`, Paket `ensemble-boxes` aus der requirements.txt) mittelt überlappende Boxen gewichtet nach Score.
- **Messung:** Alle Zeilen der Tabelle rechnet derselbe Code wie beim Hauptmodell ([evaluate.py](../src/detector/evaluate.py)). Precision und Recall bei Confidence 0,25 und IoU 0,5, Intervalle über die Fahrsequenzen. **Latenz** = Median pro Bild; beim Ensemble die drei Modelle nacheinander plus Fusion, wie auf einem Steuergerät.

### Infrastruktur für alle Experimente

- **Modell austauschbar:** Architektur und Startgewichte stehen nur in der Konfiguration. `--set model.weights=models/yolo11n.pt model.name=yolo11n --prefix d-yolo11n` trainiert dieselbe Gruppe mit einem anderen Modell, ohne Codeänderung.
- **Nachträglich einsetzbar:** `ensemble.py` nimmt Laufordner oder beliebige `.pt`-Dateien. Jedes später trainierte Modell (auch aus Experiment E) lässt sich als Baseline oder Mitglied gegen dieselbe Validierung stellen.
- **MLflow:** Experiment `experiment-d-bagging`. Jeder Trainingslauf hat die Tags `experiment=D`, `bagging_group`, `role` (baseline/member) und die Parameter `bootstrap_seed`, `n_train_images`, `n_train_unique_images`, `eval_labels`, Datensatzversion. Jede Fusion ist ein eigener Lauf (`role=ensemble`) mit den Run-IDs der Mitglieder, den Metriken, der Vergleichstabelle und den Fehlerbildern. Filter in der UI: `tags.bagging_group = "d"`.
- **Abgebrochen?** `bagging.py` überspringt fertige Läufe und setzt abgebrochene fort.

### Ergebnisse

> ⏳ Hier die beiden Tabellen eintragen, die `bagging.py` ausgibt (auch unter `runs/detector/ensemble/d/<split>/comparison_<split>.md` und als Artefakt der Ensemble-Läufe in MLflow).

**Validierung** (Auswahl und Fusionseinstellungen):

_Tabelle aus `comparison_val.md`_

**Test** (einmal, nach dem Training, mit `--final`):

_Tabelle aus `comparison_test.md`_

#### Latenz

Die Latenz hängt nur von Architektur und Bildgröße ab, nicht von den Gewichten. Deshalb ließ sie sich schon vor dem Training messen, mit drei Kopien von YOLOv8n (COCO) als Mitglieder, imgsz 640, 615 Validierungsbilder, zwei CPU-Kerne ohne GPU:

| | Median ms/Bild |
| --- | ---: |
| ein YOLOv8n | 93 bis 109 |
| Ensemble, NMS | 310 |
| Ensemble, WBF | 311 |

- **Das Ensemble kostet das 3,1-Fache**, die Fusion selbst nur 1 bis 3 ms. Dazu kommt der dreifache Speicher für die Gewichte (3 × 6 MB).
- Auf dem Apple M3 Pro maß Nicolas für YOLOv8n 10 ms (GPU) und 32 ms (CPU) pro Bild ([Hauptmodell](detector/README.md#kurzfassung)). Das Ensemble läge dort bei rund 30 und 100 ms. Bei 30 Bildern pro Sekunde (33 ms pro Bild) passt es nur auf der GPU, und dann ohne Reserve.
- **Plausibilitätsprüfung der Fusion:** Mit drei identischen Mitgliedern liefert das Ensemble exakt die Werte des Einzelmodells (mAP50 0,141, Precision 0,494, Recall 0,300). NMS und WBF verfälschen also nichts. Nebenbei ist das die Referenz ohne Training: YOLOv8n mit COCO-Gewichten erreicht auf der Validierung mAP50-95 0,099.
- Mit `--final` misst `bagging.py` die Latenz auf dem eigenen Rechner neu, diese Werte gehören in die Tabelle oben.

#### Einordnung

Beim Ausfüllen beantworten:

- Ist das Ensemble besser als **jedes einzelne Mitglied** und besser als die Baseline? Ein Mitglied hat nur rund 63 % der Bilder gesehen und ist allein meist schlechter als die Baseline. Der Gewinn des Baggings ist der Abstand Ensemble gegen Baseline, nicht Ensemble gegen Mitglied.
- Liegt der Abstand außerhalb des Intervalls der Kernklassen (Spalte mit eckigen Klammern)? Wenn nicht, ist er nicht belastbar.
- Wo kommt der Gewinn her: Recall (mehr gefunden) oder Precision (weniger Fehlalarme)? NMS erhöht meist den Recall und lässt mehr Fehlalarme durch; WBF glättet die Boxen und verbessert eher mAP50-95.
- Folie 65: Bei 30 Bildern pro Sekunde bleiben 33 ms pro Bild. Passt das Ensemble auf dem Zielgerät da hinein, und rechtfertigt der Gewinn den dreifachen Rechenaufwand und Speicher? Alternative mit demselben Budget: ein größeres Einzelmodell (z. B. YOLOv8s statt drei YOLOv8n), das ließe sich mit `--set model.weights=...` als neue Baseline messen.

## Grenzen

- **Labels vom Lehrer.** Solange Validierung und Test nicht geprüft sind, messen alle Zahlen die Übereinstimmung mit dem Lehrer. Ein Modell, das dem Lehrer ähnlicher ist, wird bevorzugt. Für den Vergleich Baseline/Ensemble gilt das für alle gleich.
- **Wenige Fahrsequenzen.** V2 hat 6 Gruppen, V3 10, Validierung und Test haben je 4. Die Intervalle der Tabelle beruhen auf diesen Gruppen und sind grob.
- **Dreifache V2-Bilder in Validierung und Test.** Jeder V2-Frame zählt dreimal (in drei Augmentierungen). Das gewichtet V2-Szenen höher und macht die Intervalle zu schmal. Der Effekt ist für alle Modelle gleich.
- **V1 und das Hauptmodell.** Das bisherige Hauptmodell und der Lehrer wurden mit V1 trainiert. 3 Validierungs- und 16 Testbilder haben ein fast gleiches V1-Bild. Kommt V1 ins Training des nächsten Hauptmodells, sollten diese 19 Bilder aus der Auswertung fallen (oder V1 bleibt weg).
- **Lehrer-Bias in Validierung und Test.** Der Lehrer für V2 kennt V1, also dieselben Testfahrten. Modelle, die auf seinen Labels trainiert werden, lernen auch seine Fehler (übersehene Personen am Rand, ferne Lkw). Das betrifft Baseline und Ensemble gleich.
- **Motorräder** liegen fast nur in der Validierung (43 von 53), im Training sind 4. Ihre Werte sind bedeutungslos.
- **Ein Seed pro Lauf.** Ob der Abstand Baseline/Ensemble größer ist als die Streuung zwischen Seeds, zeigt erst ein zweiter Durchgang (`--prefix d-s43 --set train.seed=43`).

## Befehle

Im Projektstamm mit aktivierter Umgebung (`pip install -r requirements.txt` nach dem Pull, neu ist `ensemble-boxes`). Für `dvc pull` und `dvc push` braucht es die Google-Zugangsdaten aus dem [README](../README.md).

**Einmalig: Daten ins DVC-Remote bringen** (nur wer sie als Erster hochlädt). Die `.dvc`-Dateien sind schon in Git, die Daten müssen genau dazu passen:

```bash
pip install py7zr
python -m src.detector.dt_data import ~/Downloads/DT_Dataset_V2.7z ~/Downloads/DT_Dataset_V3.7z   # Bilder
unzip experiment-d-labels.zip                                       # labels/, autolabel.json, Lehrer
dvc add data/raw/dt-v2 data/raw/dt-v3 models/dt-teacher-v1-yolov8s.pt
git status          # darf keine geänderte .dvc-Datei zeigen, sonst sind es andere Daten
dvc push data/raw/dt-v2.dvc data/raw/dt-v3.dvc models/dt-teacher-v1-yolov8s.pt.dvc
```

**Danach für alle:**

```bash
dvc pull data/raw/dt-v2.dvc data/raw/dt-v3.dvc

# Prüfen: Labels, Split, Tests
python -m src.detector.audit --config configs/detector/dt-v2v3.yaml --output docs/experiment_d_audit
python -m unittest discover tests

# MLflow in eigenem Terminal
mlflow server --host 127.0.0.1 --port 5000

# Kurzer Probelauf (2 Epochen auf 10 % der Bilder, eigener Präfix und eigenes MLflow-Experiment).
# Die Dauer einer Epoche hier mal 10 mal 30 mal 4 ergibt ungefähr die Dauer des echten Laufs.
python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --prefix smoke --set train.epochs=2 train.fraction=0.1 mlflow.experiment=smoke

# Experiment D: Baseline + 3 Mitglieder trainieren, auf der Validierung vergleichen
python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --fusion nms wbf

# Einmal zum Schluss: Vergleich auf dem Test (trainiert nichts neu, die Läufe werden wiederverwendet)
python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --fusion nms wbf --final
```

Dauert es zu lange, für **alle vier** Läufe weniger Epochen setzen (`--set train.epochs=15`), damit der Vergleich fair bleibt. Ein abgebrochener Lauf wird beim nächsten Aufruf fortgesetzt.
