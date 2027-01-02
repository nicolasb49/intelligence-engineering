# Experiment D · Bagging-Ensemble auf DT V2 und V3

Woche 5, Folien 60 bis 65. Zuständig: Jan. Code: [dt_data.py](../src/detector/dt_data.py) (Import, Split), [autolabel.py](../src/detector/autolabel.py) (Labels), [bagging.py](../src/detector/bagging.py) (Training), [ensemble.py](../src/detector/ensemble.py) (Zusammenführen und Auswerten). Konfiguration: [dt-v2v3.yaml](../configs/detector/dt-v2v3.yaml).

**Frage der Folie 65:** Rechtfertigt der Gewinn an Erkennungsleistung durch drei YOLO-Modelle die dreifache Rechenzeit in einem Echtzeit-ADAS?

**Antwort: Nein.** Experiment D lief zweimal, einmal mit den Lehrer-Labels im Training (`d`) und einmal mit von Hand geprüften Trainingslabels (`d-geprueft`). Validierung und Test waren beide Male geprüft. Ergebnisse auf dem Test, mAP50-95:

| | ein Modell (Baseline) | Ensemble NMS | Ensemble WBF | Latenz |
| --- | ---: | ---: | ---: | ---: |
| Lehrer-Labels im Training | 0,128 | 0,140 | 0,145 | 7,8 / 24,2 / 24,6 ms |
| geprüfte Trainingslabels | **0,147** | 0,153 | **0,164** | 7,8 / 24,2 / 24,7 ms |

- **Das Ensemble bringt 4 bis 13 %**, am meisten mit WBF. Der Abstand liegt aber innerhalb der Intervalle der Kernklassen und ist damit nicht belastbar.
- **Dafür kostet es die 3,2-fache Rechenzeit** (7,8 → 24,7 ms pro Bild auf einem Apple M3 Pro), dreimal so viel Speicher und dreimal so viel Training. Bei 30 Bildern pro Sekunde bleiben 33 ms pro Bild, das Ensemble verbraucht davon drei Viertel, ohne Vorverarbeitung, Tracking oder andere Funktionen. Auf einem Fahrzeug-Steuergerät wäre es langsamer als auf dem Laptop.
- **Die Pflicht-Fusion NMS** findet mehr Objekte (Recall 0,59 → 0,68), senkt aber die Precision auf 0,31. Für eine Notbremsfunktion wären das viele Fehlalarme.
- **Geprüfte Labels bringen so viel wie das Ensemble, ohne Rechenzeit:** Ein einzelnes Modell mit geprüften Trainingslabels (0,147) ist so gut wie das Ensemble mit Lehrer-Labels (0,145), bei einem Drittel der Latenz. Der Aufwand liegt einmalig beim Labeln (knapp drei Stunden für die 2.810 Trainingsbilder), nicht in jedem Bild im Fahrzeug.

Die Rechenzeit ist deshalb besser angelegt in Datenqualität oder ein größeres Einzelmodell. Soll ein Ensemble eingesetzt werden, dann mit WBF: Recall und Precision liegen beide über der Baseline.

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
| train | 2.810 | 68,6 % | V2: 29.08., 31.08., 12.09., 13.09. · V3: 4 Blöcke (06:57, 07:09, 07:32, 09:34) | 2.540 | 116 | 7 | 1.235 | 932 | 3 |
| val | 615 | 15,0 % | V2: 27.09. · V3: 3 Blöcke (07:23, 08:29, 09:29) | 1.179 | 267 | 42 | 169 | 47 | 192 |
| test | 669 | 16,3 % | V2: `frame_*` (ein Video) · V3: 3 Blöcke (07:41, 07:59, 08:43) | 771 | 120 | 12 | 268 | 48 | 7 |

Objekte nach der [Prüfung](#prüfung), jedes Bild einmal gezählt. Geprüft mit `python -m src.detector.audit --config configs/detector/dt-v2v3.yaml --output docs/experiment_d_audit` ([Bericht](experiment_d_audit/dataset_audit.md)): kein Bild in zwei Splits, **kein Validierungsbild und 2 Testbilder mit fast gleichem Trainingsbild** (Ähnlichkeit > 0,95).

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
- **DT V3 bekommt YOLOv8m (COCO) als Lehrer.** V3 zeigt echten Straßenverkehr mit einer anderen Kamera. Auf Stichproben hielt der nachtrainierte Lehrer dort ein Verkehrsschild für einen Radfahrer und übersah ein großes Auto direkt neben der Kamera, das COCO fand. Für V3 gab es keine geprüften Labels, die Wahl beruht auf diesem Augenschein.
- **Schwellen:** nachtrainierter Lehrer Car 0,45, pedestrian 0,60, cyclist 0,30 (beste F1 auf den 56 Bildern), truck, bus, motorcycle 0,25 (zu wenige Objekte zum Einstellen). COCO 0,25 für alle.

**Ergebnis:**

| | Lehrer | Bilder | ohne Objekte | Car | truck | bus | pedestrian | cyclist | motorcycle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DT V2 | YOLOv8s nachtrainiert + YOLOv8m für truck/bus | 2.964 | 369 | 1.926 | 157 | 37 | 1.071 | 1.064 | 43 |
| DT V3 | YOLOv8m (COCO) | 1.130 | 493 | 1.658 | 185 | 109 | 111 | 8 | 10 |

Typische Fehler der Lehrer sind übersehene Personen am Rand, ferne Lkw ohne Box und vereinzelt Pfosten oder Schilder als Person oder Radfahrer.

### Prüfung

**Validierung und Test sind von Hand geprüft** (30.12.2026, Jan und ein zweiter Prüfer, Label Studio): 776 Aufgaben (256 V2-Frames, 516 V3-Bilder, 4 Nachzügler). Die Boxen der V2-Frames hat `review` per Bildregistrierung auf die beiden anderen Kopien übertragen, damit haben alle 1.284 Validierungs- und Testbilder geprüfte Labels. `pseudo_eval` ist aus der Konfiguration entfernt, `audit` bestätigt, dass kein Validierungs- oder Testbild mehr unkorrigiert ist. Was die Prüfung geändert hat (Validierung und Test zusammen):

| | Lehrer | geprüft | Änderung |
| --- | ---: | ---: | ---: |
| Car | 1.696 | 1.950 | +15 % |
| truck | 209 | 387 | +85 % |
| bus | 101 | 54 | −47 % |
| pedestrian | 231 | 437 | +89 % |
| cyclist | 95 | 95 | ±0 |
| motorcycle | 49 | 199 | +306 % |
| Bilder ohne Objekte (V2 und V3, alle Splits) | 862 | 608 | |

Nach den Zahlen hat der Lehrer also rund die Hälfte der Fußgänger und Lkw und drei Viertel der Motorräder übersehen und Busse erfunden. Radfahrer, die Stärke des nachtrainierten Lehrers, blieben gleich.

**Das Training ist ebenfalls von Hand geprüft** (02.01.2027, Jan, Label Studio): 1.346 Aufgaben (732 V2-Frames, 614 V3-Bilder) in fünf Paketen nach Fahrsequenzen, knapp 3 Stunden. `review` übertrug die Boxen auf die übrigen V2-Kopien, 5 Kopien ließen sich nicht ausrichten und wurden einzeln geprüft. Damit sind alle 4.094 Bilder geprüft (`reviewed.txt`). Änderung im Training (2.810 Bilder):

| | Lehrer | geprüft | Änderung |
| --- | ---: | ---: | ---: |
| Car | 1.888 | 2.540 | +35 % |
| truck | 133 | 116 | −13 % |
| bus | 45 | 7 | −84 % |
| pedestrian | 951 | 1.235 | +30 % |
| cyclist | 977 | 932 | −5 % |
| motorcycle | 4 | 3 | |
| V2-Bilder ohne Objekte (alle Splits) | 159 | 0 | |

Im Training hat der Lehrer also rund jedes vierte Auto und jeden vierten Fußgänger übersehen, und fast alle seine Busse waren falsch. Wie sich das auf die Modelle auswirkt, zeigt der [zweite Durchgang](#durchgang-2-geprüfte-trainingslabels-d-geprueft).

So wurden die Aufgaben erzeugt und zurückgespielt (für das Training `--splits train`):

```bash
python -m src.detector.autolabel studio --root data/raw/dt-v2 --manifest data/splits/dt-v2v3-split.csv --splits val test --out data/dt-review/dt-v2-val-test.json
python -m src.detector.autolabel studio --root data/raw/dt-v3 --manifest data/splits/dt-v2v3-split.csv --splits val test --out data/dt-review/dt-v3-val-test.json
# in Label Studio importieren, Vorschläge korrigieren, als JSON exportieren, dann:
python -m src.detector.autolabel review export.json
# Kopien, die sich nicht ausrichten ließen (auf DT V2/V3: 4 von 512), stehen in review-todo.txt:
python -m src.detector.autolabel studio --root data/raw/dt-v2 --todo --out data/dt-review/dt-v2-todo.json
```

Von jedem V2-Frame wird nur eine der drei Kopien geprüft, `review` überträgt die Boxen per Bildregistrierung auf die beiden anderen (Median der Übereinstimmung 0,999). Zusammen sind es 256 V2- und 516 V3-Bilder statt 1.284. Prüfregeln: Transporter sind `Car`, Fahrzeug und Fahrer eine Box, parkende Fahrzeuge ja, abgestellte Fahrräder und Spiegelungen nein, nur klar erkennbare Objekte.

`review` schreibt die korrigierten Boxen in die Label-Dateien und die Bildnamen in `data/raw/dt-v*/reviewed.txt` (in der Konfiguration als `reviewed` eingetragen). Diese Bilder zählen dann als `corrected`. Fehlt ein Validierungs- oder Testbild, meldet `audit` es mit Namen. Label Studio braucht dafür `LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true` und `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<Projekt>/data/raw` und diese Label-Konfiguration:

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

Beide Durchgänge auf einem Apple M3 Pro (MPS), gleiche Konfiguration, gleicher Split, Validierung und Test geprüft. Unterschied: die Trainingslabels.

#### Durchgang 1: Lehrer-Labels im Training (`d`)

Lauf vom 01.01.2027. Ein Training dauert dort gut 40 Minuten (`d-bag3`: Early Stopping nach 27 Epochen, 0,66 h, bestes Modell aus Epoche 17). Precision und Recall bei Confidence 0,25 und IoU 0,5, Kernklassen Car, truck, pedestrian, cyclist.

**Validierung** (615 Bilder):

| Modell | Precision | Recall | mAP50 | mAP50-95 | mAP50-95 Kern [95 %] | ms/Bild |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0,619 | 0,399 | 0,139 | 0,083 | 0,145 [0,144; 0,190] | 7,7 |
| Mitglied 1 | 0,620 | 0,386 | 0,131 | 0,077 | 0,130 [0,129; 0,248] | 7,6 |
| Mitglied 2 | 0,624 | 0,348 | 0,151 | 0,086 | 0,130 [0,130; 0,220] | 7,6 |
| Mitglied 3 | 0,588 | 0,393 | 0,139 | 0,082 | 0,136 [0,135; 0,175] | 7,7 |
| **Ensemble NMS** | 0,470 | **0,475** | 0,166 | 0,098 | 0,145 [0,144; 0,227] | 23,9 |
| **Ensemble WBF** | **0,714** | 0,366 | **0,169** | **0,101** | **0,150** [0,149; 0,284] | 24,4 |

**Test** (669 Bilder, einmal nach dem Training mit `--final`):

| Modell | Precision | Recall | mAP50 | mAP50-95 | mAP50-95 Kern [95 %] | ms/Bild |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0,530 | 0,506 | 0,200 | 0,128 | 0,245 [0,147; 0,292] | 7,8 |
| Mitglied 1 | 0,531 | 0,511 | 0,203 | 0,125 | 0,237 [0,128; 0,291] | 7,8 |
| Mitglied 2 | 0,524 | 0,480 | 0,196 | 0,124 | 0,230 [0,127; 0,291] | 7,8 |
| Mitglied 3 | 0,530 | 0,522 | 0,207 | 0,127 | 0,251 [0,150; 0,296] | 7,8 |
| **Ensemble NMS** | 0,395 | **0,592** | 0,220 | 0,140 | 0,260 [0,154; 0,307] | 24,2 |
| **Ensemble WBF** | **0,632** | 0,508 | **0,228** | **0,145** | **0,272** [0,150; 0,330] | 24,6 |

#### Durchgang 2: geprüfte Trainingslabels (`d-geprueft`)

Lauf vom 02.01.2027, alle 2.810 Trainingsbilder von Hand geprüft. Die Läufe stoppten früher (`d-geprueft-bag3`: 20 Epochen, bestes Modell aus Epoche 10).

**Validierung** (615 Bilder):

| Modell | Precision | Recall | mAP50 | mAP50-95 | mAP50-95 Kern [95 %] | ms/Bild |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0,677 | 0,409 | 0,165 | 0,094 | 0,176 [0,159; 0,299] | 7,8 |
| Mitglied 1 | 0,466 | 0,444 | 0,135 | 0,077 | 0,136 [0,122; 0,257] | 7,7 |
| Mitglied 2 | 0,520 | 0,430 | 0,153 | 0,089 | 0,172 [0,158; 0,267] | 7,7 |
| Mitglied 3 | 0,454 | 0,432 | 0,144 | 0,082 | 0,134 [0,124; 0,341] | 7,8 |
| **Ensemble NMS** | 0,307 | **0,521** | 0,162 | 0,094 | 0,165 [0,150; 0,297] | 24,4 |
| **Ensemble WBF** | 0,649 | 0,437 | **0,172** | **0,102** | **0,176** [0,165; 0,323] | 25,1 |

**Test** (669 Bilder, `--final`):

| Modell | Precision | Recall | mAP50 | mAP50-95 | mAP50-95 Kern [95 %] | ms/Bild |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0,576 | 0,586 | 0,227 | 0,147 | 0,292 [0,172; 0,338] | 7,8 |
| Mitglied 1 | 0,452 | 0,595 | 0,208 | 0,131 | 0,260 [0,162; 0,297] | 7,8 |
| Mitglied 2 | 0,501 | 0,612 | 0,243 | 0,153 | 0,303 [0,169; 0,357] | 7,8 |
| Mitglied 3 | 0,475 | 0,573 | 0,212 | 0,132 | 0,257 [0,155; 0,297] | 7,8 |
| **Ensemble NMS** | 0,312 | **0,682** | 0,244 | 0,153 | 0,301 [0,179; 0,343] | 24,2 |
| **Ensemble WBF** | **0,607** | 0,600 | **0,255** | **0,164** | **0,322** [0,186; 0,367] | 24,7 |

#### Vergleich der Durchgänge (Test)

| | Baseline | Ensemble WBF | Baseline Recall | Baseline Kern |
| --- | ---: | ---: | ---: | ---: |
| Lehrer-Labels (`d`) | 0,128 | 0,145 | 0,506 | 0,245 |
| geprüfte Labels (`d-geprueft`) | 0,147 | 0,164 | 0,586 | 0,292 |
| Gewinn durch die Prüfung | **+15 %** | **+13 %** | +16 % | +19 % |

MLflow-Experiment `experiment-d-bagging`: Trainingsläufe `d-baseline`, `d-bag1` bis `d-bag3` und `d-geprueft-baseline`, `d-geprueft-bag1` bis `-bag3` (mit `test/`-Metriken), Fusionen `d-nms-val`, `d-wbf-val`, `d-nms-test`, `d-wbf-test` und dieselben mit `d-geprueft-`. Filter in der UI: `tags.bagging_group = "d-geprueft"`. Die Läufe liegen im lokalen MLflow auf Jans Rechner, Screenshots liegen der Abgabe bei.

#### Latenz

Median pro Bild, imgsz 640, drei Mitglieder nacheinander plus Fusion:

| | Apple M3 Pro, GPU (MPS) | 2 CPU-Kerne, ohne GPU |
| --- | ---: | ---: |
| ein YOLOv8n | 7,7 bis 7,8 | 93 bis 109 |
| Ensemble, NMS | 23,9 bis 24,2 | 310 |
| Ensemble, WBF | 24,4 bis 24,6 | 311 |

- **Das Ensemble kostet das 3,1-Fache**, die Fusion selbst nur 1 bis 3 ms. Dazu kommt der dreifache Speicher für die Gewichte (3 × 6 MB).
- Bei 30 Bildern pro Sekunde (33 ms pro Bild) passt das Ensemble auf der M3-GPU hinein, verbraucht aber drei Viertel des Budgets. Ohne GPU ist es zehnmal zu langsam. Die CPU-Werte stammen aus einer Messung mit drei Kopien von YOLOv8n (COCO); die Latenz hängt nur von Architektur und Bildgröße ab, nicht von den Gewichten.
- **Plausibilitätsprüfung der Fusion:** Mit drei identischen Mitgliedern liefert das Ensemble exakt die Werte des Einzelmodells (mAP50 0,141, Precision 0,494, Recall 0,300). NMS und WBF verfälschen also nichts. Nebenbei ist das die Referenz ohne Training: YOLOv8n mit COCO-Gewichten erreicht auf der Validierung mAP50-95 0,099.

#### Einordnung

- **Das Ensemble ist in beiden Durchgängen besser als die Baseline,** am deutlichsten mit WBF (Test +13 % bzw. +12 %). NMS bringt weniger (+9 % bzw. +4 %) und kostet viel Precision.
- **Nicht belastbar.** Die Intervalle der Kernklassen überlappen stark (Durchgang 2, Test: Baseline [0,172; 0,338], WBF [0,186; 0,367]). Sie beruhen auf nur vier Fahrsequenzen pro Split. Es gibt einen Lauf pro Modell.
- **NMS und WBF verbessern Verschiedenes.** NMS übernimmt alle Boxen der drei Modelle: Der Recall steigt am stärksten (Durchgang 2, Test 0,59 → 0,68), aber leicht verschobene Doppelboxen (IoU unter 0,7) bleiben stehen und zählen als Fehlalarme, die Precision fällt auf 0,31. WBF fasst überlappende Boxen zu einer zusammen und senkt die Scores von Boxen, die nur ein Modell sieht: Recall und Precision leicht über der Baseline (Durchgang 2, Test 0,60 und 0,61 gegen 0,59 und 0,58) und das beste mAP50-95.
- **Die Mitglieder** liegen nahe an der Baseline, obwohl jedes nur rund 63 % der Bilder gesehen hat (von jedem V2-Frame gibt es drei Kopien, fehlt eine, ist die Szene meist trotzdem dabei). Mit geprüften Labels streuen sie stärker (Test 0,131 bis 0,153).
- **Der größte Hebel sind die Trainingslabels.** Die Prüfung hebt die Baseline auf dem Test um 15 % (0,128 → 0,147), den Recall um 16 % und die Kernklassen um 19 %. Das ist so viel wie das ganze Ensemble, aber ohne zusätzliche Rechenzeit im Fahrzeug. Auf der Validierung ist der Effekt kleiner (0,083 → 0,094).
- **Absolut bleiben die Werte niedrig** (mAP50-95 um 0,15). Die Bilder haben nur 320 × 320 Pixel mit vielen kleinen, fernen Objekten, YOLOv8n ist das kleinste Modell, und seltene Klassen (Bus, Motorrad) sind im Training kaum vertreten.

### Ausblick

- Ein zweiter Seed (`--prefix d-geprueft-s43 --set train.seed=43`) zeigt, ob der Abstand Baseline/Ensemble größer ist als die Streuung zwischen Läufen.
- YOLOv8s als einzelnes Modell mit ähnlichem Rechenbudget wie das Ensemble: `python -m src.detector.train --config configs/detector/dt-v2v3.yaml --set name=d-yolov8s model.weights=models/yolov8s-coco.pt model.name=yolov8s`, dann mit `python -m src.detector.ensemble --config configs/detector/dt-v2v3.yaml --baseline runs/detector/d-yolov8s --members runs/detector/d-geprueft-bag1 runs/detector/d-geprueft-bag2 runs/detector/d-geprueft-bag3 --fusion wbf` gegen das Ensemble stellen.
- Die geprüften DT-V2/V3-Labels sind die Grundlage für Experiment E und das nächste Hauptmodell.

## Grenzen

- **Prüfung durch wenige Personen.** Validierung und Test haben zwei Personen geprüft, das Training eine Person in einer Nacht. Einheitliche Regeln waren abgesprochen, eine zweite Prüfung derselben Bilder gab es nicht. Grenzfälle (ferne Objekte, Transporter oder Lkw) können uneinheitlich sein.
- **Wenige Fahrsequenzen.** V2 hat 6 Gruppen, V3 10, Validierung und Test haben je 4. Die Intervalle der Tabelle beruhen auf diesen Gruppen und sind grob.
- **Dreifache V2-Bilder in Validierung und Test.** Jeder V2-Frame zählt dreimal (in drei Augmentierungen). Das gewichtet V2-Szenen höher und macht die Intervalle zu schmal. Der Effekt ist für alle Modelle gleich.
- **V1 und das Hauptmodell.** Das bisherige Hauptmodell und der Lehrer wurden mit V1 trainiert. 3 Validierungs- und 16 Testbilder haben ein fast gleiches V1-Bild. Kommt V1 ins Training des nächsten Hauptmodells, sollten diese 19 Bilder aus der Auswertung fallen (oder V1 bleibt weg).
- **Motorräder** liegen fast nur in der Validierung (192), im Training sind 3. Die Modelle können sie nicht lernen, ihre Werte sind bedeutungslos. Busse gibt es im Training nach der Prüfung nur 7, im Test 12.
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

# Startgewichte: das offizielle yolov8n.pt (MD5 95a2449609c73cd69a072b09daaff0cc), nicht in DVC
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && mv yolov8n.pt models/yolov8n-coco.pt

# Prüfen: Labels, Split, Tests
python -m src.detector.audit --config configs/detector/dt-v2v3.yaml --output docs/experiment_d_audit
python -m unittest discover tests

# MLflow in eigenem Terminal
mlflow server --host 127.0.0.1 --port 5000

# Kurzer Probelauf (2 Epochen auf 10 % der Bilder, eigener Präfix und eigenes MLflow-Experiment).
# Auf dem M3 Pro dauert eine Epoche mit allen Bildern gut 1,5 min, der echte Lauf rund 3 Stunden.
python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --prefix smoke --set train.epochs=2 train.fraction=0.1 mlflow.experiment=smoke

# Experiment D: Baseline + 3 Mitglieder trainieren, auf der Validierung vergleichen
python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --fusion nms wbf

# Einmal zum Schluss: Vergleich auf dem Test (trainiert nichts neu, die Läufe werden wiederverwendet)
python -m src.detector.bagging --config configs/detector/dt-v2v3.yaml --fusion nms wbf --final
```

Auf dem Mac den Befehl mit `caffeinate -i` davor starten, sonst schläft er ein. Dauert es zu lange, für **alle vier** Läufe weniger Epochen setzen (`--set train.epochs=15`), damit der Vergleich fair bleibt. Ein abgebrochener Lauf wird beim nächsten Aufruf fortgesetzt.
