# Abgleich mit den Aufgabenstellungen

Stand 30.12.2026 (Zeilen zu Woche 5 aktualisiert), geprüft gegen die acht vorliegenden Foliensätze. „F“ ist die aufgedruckte Foliennummer. **Es fehlen die Folien 12 bis 22** (vermutlich Woche 2, auf die Folie 26 als „Last Week Task“ verweist: DVC installieren, Datensatz und Modell wählen, Latenz und Durchsatz messen). Diese Aufgabe können wir nicht im Original prüfen.

Teacher-Student oder Knowledge Distillation verlangt keine Folie. Verlangt ist Self-Training in der Form „Auto-Labels erzeugen, korrigieren, neu trainieren“.

Status: ✅ erfüllt und geprüft · 🟡 teilweise · ❌ fehlt · ⏳ wartet auf andere · ❔ nicht prüfbar

## Pflichtaufgaben

| Anforderung | Quelle | Wer | Nachweis | Status | Lücke und nächster Schritt |
| --- | --- | --- | --- | --- | --- |
| Erkennung von Auto, Lkw, Fahrrad, Person mit Box, Klasse, Score | Projekt F4, F5 | Nicolas | [Hauptmodell](detector/README.md) | 🟡 | Lkw 0 von 7 im Test, abgestellte Fahrräder nicht gelabelt. Mehr Daten, Fahrradklasse mit dem Dozenten klären |
| Git-Repository, README, venv | Projekt F10 | Team | dieses Repository | ✅ | |
| Datensatz v1, v2 (10 % weg, neue dazu), zurück zu v1 | Woche 3 F29 | Team | Zwei Durchführungen. Nicolas: Commits `aad3f08` → `6ec9d38` → `eaf8445` (7.000 und 6.781 Bilder, Hash nach der Rückkehr identisch), Screenshots in `d010f39`. Jonas: Tags `v1` und `v2` | ✅ | Damals erfüllt und im Verlauf belegt. Die alten Versionen fehlen aber im heutigen DVC-Remote, vorführen lässt sich das nur noch von einem Rechner mit altem Cache |
| Mindestens zwei Modelle auf demselben Datensatz vergleichen: Größe, Latenz (Batch 1 und 8), Durchsatz, Qualität mit Beispielen, Empfehlung, mit Git und DVC | Woche 3 F30, F31 | Nicolas, Nick | [CNN-Notebook](../results/kitti_cnn_ssd.ipynb) Abschnitt 3, [nick.ipynb](../nick.ipynb) | ✅ | Zahlen aus dem Notebook, in diesem Audit nicht neu gemessen |
| Label Studio in der Projektumgebung, 50 Bilder von Hand labeln | Woche 3 F33 | Team | [manual-50.json](../data/daimler/manual-50.json) | ✅ | Label Studio läuft laut Daimler-Notebook in einer eigenen Umgebung, nicht in der Projekt-venv. Begründen können |
| Welche Bilder entfernen, schwierige Beispiele, unklare Fälle | Woche 3 F33, 4.12. F39 | Jonas | [Daimler-Notebook](../results/daimler_prelabeling_experiments.ipynb), Klassenregeln in Abschnitt 1 | 🟡 | Keine ausdrückliche Antwort, welche Bilder wir entfernen würden, und keine drei Beispiele |
| Rest automatisch labeln, korrigieren, neu trainieren | 4.12. F40 bis F43 | Jonas | Daimler-Notebook Abschnitte 3 bis 6 | ✅ | |
| Vorher/Nachher, Zeitersparnis, drei korrigierte Beispiele, drei Lessons Learned | 4.12. F44, Woche 4 F46, F47 | Jonas | Daimler-Notebook Abschnitte 5, 6, 9 | 🟡 | Drei korrigierte Vorschläge und drei Lessons Learned nicht als solche ausgewiesen |
| MLflow, Experimente A und B mit Metriken, Artefakten, Tabelle | Woche 4 F52 bis F54 | Jonas | Daimler-Notebook Abschnitt 7 | ✅ | Runs liegen nur auf Jonas' Rechner, hier nur die Notebook-Ausgaben geprüft |
| Experiment C, Leakage-Frage, Empfehlung | 11.12. F55, F56 | Jonas | Daimler-Notebook Abschnitt 8 | ✅ | wie oben |
| Größerer Datensatz: prüfen, labeln, Split 70/15/15, DVC | Woche 5 F60, F61 | Jan | [Experiment D](experiment_d.md#d1--datensatz), [dt_data.py](../src/detector/dt_data.py), [autolabel.py](../src/detector/autolabel.py) | ✅ | Geprüft, mit einem auf V1 nachtrainierten Lehrer vorgelabelt, alle 4.094 Bilder von Hand geprüft, Split nach Fahrsequenzen im Manifest, in DVC |
| Fahrsequenzen nicht über Splits verteilen | Woche 5 F60, F61 | Jan, alle | [dt-v2v3-split.csv](../data/splits/dt-v2v3-split.csv) | ✅ DT V2/V3 · 🟡 V1 | DT V2: Gruppe = Aufnahmetag, die drei Roboflow-Kopien eines Frames bleiben zusammen. DT V3: Gruppe = Aufnahmeblock ohne Lücke. Im alten Daimler-Datensatz bleiben die Sequenzen unbekannt |
| Gleiche Validierung und gleicher Test für alle Experimente | Woche 5 F61 | alle | [daimler-main-split.csv](../data/splits/daimler-main-split.csv), [dt-v2v3-split.csv](../data/splits/dt-v2v3-split.csv) | 🟡 | Daimler: Validierung wie in A bis C, B und C haben Testbilder gesehen. DT V2/V3: ein Manifest für D, E und das nächste Hauptmodell |
| Experiment D: drei YOLO-Modelle auf je 2.800 mit Zurücklegen gezogenen Bildern, gleiche Einstellungen, einzeln auswerten, mit NMS zusammenführen, gegen Baseline auf allen 2.800 Bildern vergleichen (auch Latenz), MLflow | Woche 5 F61 bis F65 | Jan | [Experiment D](experiment_d.md#d2--bagging), [bagging.py](../src/detector/bagging.py), [ensemble.py](../src/detector/ensemble.py) | ✅ | Zwei Durchgänge (Lehrer- und geprüfte Trainingslabels). Test mit geprüften Labels: mAP50-95 0,147 → 0,153 (NMS) / 0,164 (WBF) bei 3,2-facher Latenz (7,8 → 24,7 ms, M3 Pro). Geprüfte Labels allein: +15 %. Antwort Folie 65: nein |
| Experiment E: automatische Suche (Optuna empfohlen) über drei Parameter, mindestens drei Trials mit 10 bis 15 Epochen, gleicher Startpunkt und Split, Ziel mAP50-95 auf der Validierung, MLflow, Vergleich mit Baseline | Aufgabe 5b F67 bis F69 | Nick | [automl.ipynb](../automl.ipynb) | ✅ | 8 Trials mit 12 Epochen. Die Suche hat nichts verbessert (0,292 gegen 0,344 für die Baseline). Die Baseline ist neu trainiert, weil `daimler-yolov8m.pt` nicht vorlag. Runs liegen nur auf Nicks Rechner, die Zahlen stehen in den Notebook-Ausgaben |
| FastAPI-Backend mit JSON-Antwort | Woche 6 F74 bis F76 | Nick | [backend.py](../app/backend.py), [Tests](../tests/test_backend.py) | ✅ | Läuft mit dem vorläufigen Hauptmodell. Die Gewichte bekommt man nur im Team |
| Streamlit-Frontend | Woche 6 F75, F77 | Nick | [frontend.py](../app/frontend.py) | ✅ | |
| Monitoring mit Dashboard: Zahl der Bilder, mittlere Inferenzzeit, erkannte Klassen, mittlerer Score | Woche 6 F79, F80 | Nick | [monitoring.py](../app/monitoring.py), [Dashboard](../app/pages/Monitoring.py) | ✅ | Übersehene Objekte bemerkt das Monitoring nicht selbst. Hinweise geben nur Konfidenz und Klassenverteilung |

Optional sind die Regressionsaufgabe (Projekt F9, +10 %) und WBF (Woche 5 F64). Teamentscheidungen und keine Vorgaben sind: YOLOv8n als Hauptmodell, KITTI als Zusatzdaten, sechs Klassen, der Faster-R-CNN-Vergleich.

Folie 48 nennt außerdem beispielhaft ein Experiment „nach Rebalancing“. Als eigenes Experiment gibt es das nicht. Das Hauptmodell wiederholt Daimler-Bilder achtmal pro Epoche, um KITTI auszugleichen. Das ist kein Klassenausgleich.

## Fünf unbequeme Fragen

**1. Lkw sind Pflicht. Warum erkennt euer Modell keinen?**
Im Test findet es 0 von 7, in der Validierung 1 von 7. Im Daimler-Training gibt es keinen einzigen Lkw, weil alle sieben handgelabelten im Testset liegen. Die 671 Lkw aus KITTI reichen nicht: andere Kamera, andere Perspektive. Auch YOLOv8n mit COCO-Gewichten findet keinen der Test-Lkw. Das Modell ist deshalb vorläufig, wir brauchen Lkw aus DT V2 und V3.

**2. Woher wisst ihr, dass Training und Validierung unabhängig sind?**
Sie sind es wahrscheinlich nicht. 30 von 56 Validierungsbildern haben ein fast gleiches Trainingsbild, und die Dateinamen verraten nur die Zeit des Screenshots. Wir haben die Validierung behalten, damit sie zu A bis C passt, und zusätzlich auf den 26 unähnlicheren Bildern gerechnet. Die Reihenfolge der Rezepte bleibt dort gleich. Im Testset gibt es keine fast gleichen Bilder, dort sinkt die mAP50-95 der Kernklassen von 0,63 auf 0,32.

**3. Ist euer Rezept wirklich besser als das einfachere?**
Nicht nachgewiesen. Auf der Validierung liegt es bei drei Seeds vorn, der Abstand entspricht etwa der Streuung. Im Test ist die mAP praktisch gleich (0,237 und 0,236). Der messbare Vorteil sind halb so viele Fehlalarme (16 statt 32) bei gleich vielen gefundenen Objekten.

**4. Habt ihr Self-Training gemacht oder nur Fine-Tuning?**
Beides. YOLOv8m hat 249 Bilder vorgelabelt, wir haben die Vorschläge korrigiert und damit trainiert. So beschreibt es die Vorlesung. Mit ungeprüften Pseudo-Labels haben wir nur auf KITTI gearbeitet: einmal im CNN-Notebook (131 Bilder, +0,75 Prozentpunkte mAP, ohne Kontrolllauf mit gleicher Trainingsdauer) und einmal im [MLflow-Vergleich](mlflow_vergleich.md) (133 Bilder). Knowledge Distillation haben wir nicht eingesetzt.

**5. Eure Labels stammen zum Teil von einem Modell. Messt ihr nicht nur, wie ähnlich sich zwei YOLOs sind?**
Teilweise. In der Validierung sind 23 von 104 Boxen unveränderte Vorschläge von YOLOv8m, das begünstigt ähnliche Modelle. 50 Boxen haben wir neu gezeichnet, weil YOLOv8m dort nichts Passendes vorschlug. Davon findet unser Modell 34, es hat also mehr gelernt als den Vorschlaggeber nachzuahmen. Für den endgültigen Test brauchen wir trotzdem Labels, die ohne Modellvorschläge entstehen.
