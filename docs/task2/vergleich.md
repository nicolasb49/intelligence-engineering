# KITTI-Experiment · CNN/SSD und YOLOv8n

## Ergebnis und Einsatzempfehlung

**YOLOv8n ist der Kandidat für den nächsten Test auf dem ADAS-Zielgerät.** Auf 1.701 Bildern erreicht es 29,16 % mAP gegenüber 10,72 % beim verbesserten SSD. Besonders relevant ist der Vorsprung bei Radfahrenden (23,03 % gegenüber 2,07 % AP) und zu Fuß Gehenden (29,13 % gegenüber 11,89 %). Auf der Test-CPU kostet das pro Einzelbild rund 9 ms zusätzliche Medianlatenz.

| Messgröße auf dem Holdout | Verbesserter CNN/SSD | YOLOv8n |
| --- | ---: | ---: |
| Checkpointgröße | 2,57 MiB | 6,17 MiB |
| Parameter | 665.352 | 3.138.732 |
| Latenz, 1 Bild · p50 / p95 | 6,95 / 7,50 ms | 16,00 / 16,41 ms |
| Latenz, 8 Bilder · p50 / p95 je Batch | 48,61 / 48,87 ms | 85,45 / 90,30 ms |
| Durchsatz · Einzelbild | 141,8 Bilder/s | 64,3 Bilder/s |
| Durchsatz · Achterbatch | 167,5 Bilder/s | 95,3 Bilder/s |
| mAP (IoU 0,50–0,95) | 10,72 % | 29,16 % |
| AP50 / AP75 | 25,59 / 7,23 % | 52,13 / 29,12 % |

Bei einer beispielhaften 30-Hz-Kamera beträgt der Abstand zwischen zwei Bildern 33,3 ms. Der p95-Wert von 16,41 ms für YOLOv8n lässt auf dem M3 Pro Zeit für weitere Verarbeitungsschritte. Für eine Fahrzeugfreigabe fehlen Messungen von der Kamera bis zum nutzbaren Ergebnis auf der Zielhardware, einschließlich Last und Temperatur. Auch die Beispiele mit übersehenen Verkehrsteilnehmenden sind für diese Entscheidung relevant. [Metriken und Laufzeitumgebung](metrics.json) · [Alle 576 Zeitmessungen](timings.csv)

| KITTI-Klasse | Zielboxen | SSD · AP | YOLOv8n · AP |
| --- | ---: | ---: | ---: |
| Car | 7.193 | 28,50 % | 51,97 % |
| Truck | 192 | 0,44 % | 12,52 % |
| Cyclist | 166 | 2,07 % | 23,03 % |
| Pedestrian | 667 | 11,89 % | 29,13 % |

### Was erkennen die Modelle im Bild?

Die Auswahl verwendet für jede Klasse die erste passende Szene im Holdout-Manifest. Links stehen die KITTI-Boxen, in der Mitte der SSD und rechts YOLOv8n. Türkis markiert Autos, Orange Lkw, Violett Radfahrende und Grün zu Fuß Gehende. Beide Detektoren zeigen Boxen ab Score 0,25.

![Vier KITTI-Straßenszenen mit Referenzboxen und den Vorhersagen beider Detektoren](examples.jpg)

- **005069.** YOLOv8n findet alle vier annotierten Autos. Der SSD gibt acht Boxen aus, darunter eine Radfahrerbox am linken Straßenrand ohne passende Referenz.
- **001373.** Beide Modelle finden das vorausfahrende Auto. Den Lkw rechts hinter den Gleisen übersehen beide.
- **001310.** YOLOv8n lokalisiert den Radfahrer rechts mit Score 0,70 und IoU 0,84. Der SSD erkennt die zwei Autos. YOLO liefert außerdem eine Autobox ohne passende Referenz.
- **007331.** Beide Modelle finden das entfernte Auto. Für die kleine Person links im Bild liefert keines bei dieser Schwelle eine Personenbox. [Boxkoordinaten, Klassen und Scores aller vier Szenen](examples.json)

## Versuch und Modellauswahl

Beide Detektoren verwenden dieselben 3.886 Trainingsbilder aus 67 Fahrten und 512 Validierungsbilder aus 17 weiteren Fahrten. Für den abschließenden Vergleich sind 1.701 Bilder aus 24 anderen Fahrten reserviert. Die beiden CSV-Manifeste legen die Zuordnung fest. Der Vergleich nutzt die beschrifteten KITTI-Trainingsdaten und die vier Klassen Car, Truck, Cyclist und Pedestrian.

**SSD-Iteration.** Beim bisherigen SSD lag die AP für Radfahrende auf der Validierung bei 0,40 %. Für drei weitere Epochen zogen wir Trainingsbilder mit Zurücklegen. Das Gewicht eines Bilds richtet sich nach der seltensten enthaltenen Zielklasse und steigt mit der Quadratwurzel der inversen Bildhäufigkeit. Pro Epoche gab es 3.886 Ziehungen. Architektur, Zoom, horizontale Spiegelung und Farbjitter blieben wie im vorherigen Weitertraining. AdamW verwendete eine Lernrate von 0,00015 und für die Auswertung wurden die Gewichte exponentiell gemittelt (Faktor 0,98). Epoche 0 misst den bisherigen DVC-Stand im selben Lauf.

| Validierung in % | Vorher | Beste neue Epoche (2) |
| --- | ---: | ---: |
| mAP | 17,10 | 17,22 |
| AP50 | 36,19 | 37,78 |
| AP75 | 15,59 | 13,90 |
| Car | 28,21 | 28,27 |
| Truck | 31,22 | 30,89 |
| Cyclist | 0,40 | 0,54 |
| Pedestrian | 8,57 | 9,17 |

Epoche 2 gewann nach dem vorab festgelegten Kriterium der höchsten Validierungs-mAP. Der Gewinn von 0,12 Prozentpunkten ist klein. Bei strengerer Boxüberdeckung (AP75) verlor der SSD 1,69 Punkte. Die dritte Epoche fiel auf 16,25 % mAP zurück. [Vollständiger Trainingsverlauf](ssd-refinement.csv)

**YOLOv8n.** Die Nano-Variante startet mit offiziellen COCO-Gewichten. Die ersten zehn Module (Backbone) waren eingefroren. Das Training auf den KITTI-Boxen lief fünf Epochen mit rechteckigen Batches, 640 Pixeln langer Kante, Batchgröße 16, AdamW und einer anfänglichen Lernrate von 0,001 auf der Apple-GPU. Der Trainer wählte Epoche 4 mit 33,66 % mAP auf seiner KITTI-Validierung. Für den Holdout wertet dieselbe Routine beide Detektoren aus. Der ursprüngliche 40-Bilder-Funktionstest bleibt separat reproduzierbar. Die unterschiedlichen Vortrainings- und Trainingsbudgets gehören zur Interpretation des Vergleichs der beiden fertigen Modelle. [Offizielle Startgewichte](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt) · [YOLO-Trainingsverlauf](yolov8n-training.csv)

## Messverfahren

- **Qualität.** Beide Modelle erhalten dieselben bilinear auf 640 × 192 Pixel skalierten RGB-Bilder. Eine gemeinsame TorchMetrics-/COCO-Auswertung berechnet AP über IoU 0,50 bis 0,95 in Schritten von 0,05. KITTI-`DontCare`-Flächen werden für jede Klasse als Crowd-Region mitgegeben. Score-Untergrenze 0,001, klassenweise NMS bei IoU 0,45, höchstens 100 Detektionen pro Bild. Diese Vierklassen-mAP unterscheidet sich vom offiziellen KITTI-Ranking nach Schwierigkeitsgrad.
- **Laufzeit.** Apple M3 Pro, 18 GB RAM, fünf PyTorch-CPU-Threads, FP32. Beide Detektoren verarbeiten dieselben ersten 64 Holdout-Bilder in Manifestreihenfolge. Die Messung beginnt beim dekodierten RGB-Bild und endet mit Boxen, Klassen und Scores. Resize, Normalisierung und NMS sind enthalten. Modellladen, PNG-Dekodierung und Zeichnen liegen außerhalb der Messung. Score-Schwelle 0,25.
- **Wiederholungen.** Drei Aufwärmaufrufe je Kombination, dann vier Durchläufe in rotierender Reihenfolge. Das ergibt je Modell 256 Einzelbild- und 32 Achterbatch-Messungen. p50 und p95 beziehen sich auf einen vollständigen Aufruf. Durchsatz ist die Gesamtzahl verarbeiteter Bilder geteilt durch die Summe der gemessenen Aufrufzeiten.
- **Modellgröße.** Angegeben ist die Größe der veröffentlichten Checkpointdatei in MiB (2²⁰ Byte). Sie enthält beim SSD FP32-Gewichte und bei YOLO den vom Trainer gespeicherten FP16-Gewichtsstand. Die Parameterzahl erlaubt einen zusätzlichen Vergleich unabhängig vom Speicherformat.

## Reproduktion

Vom Repository-Stamm aus stellt DVC die Gewichte und Rohdaten aus dem konfigurierten Remote `storage` wieder her. Dieser Speicher liegt im Nachbarordner des Repositorys. Auf einem anderen Rechner muss er zugänglich sein. Die Git-Version enthält die Split-Manifeste, die DVC-Zeiger, die Trainingskurven und sämtliche hier berichteten Ergebnisse.

```bash
dvc pull data/raw/kitti.dvc models/kitti-ssd-refined.pt.dvc models/kitti-yolov8n-full.pt.dvc
python -m src.compare_kitti
```

Der Befehl erzeugt `metrics.json`, `timings.csv`, `examples.jpg` und `examples.json` in `runs/kitti/comparison/`. Die Modell- und Holdout-Prüfsummen stehen in der Metrikdatei. Bei einer erneuten Messung können die Laufzeiten mit der Auslastung variieren.

Zum Wiederholen des Trainings die Ausgangsgewichte abrufen und danach die neu erzeugten Checkpoints an die Auswertung übergeben. Ultralytics gibt den Pfad zum ausgewählten YOLO-Checkpoint aus und nummeriert das Laufverzeichnis bei wiederholtem Training.

```bash
dvc pull models/kitti-ssd.pt.dvc models/yolov8n-coco.pt.dvc
python -m src.training.refine_ssd
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.training.yolo --comparison --device mps
python -m src.compare_kitti --ssd runs/kitti/ssd-refined/best.pt --yolo runs/kitti/yolov8n-full/weights/best.pt
```
