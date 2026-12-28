# Abgleich mit den Aufgabenstellungen

Stand 28.12.2026, geprüft gegen die acht vorliegenden Foliensätze. „F“ ist die aufgedruckte Foliennummer. **Es fehlen die Folien 12 bis 22** (vermutlich Woche 2, auf die Folie 26 als „Last Week Task“ verweist: DVC installieren, Datensatz und Modell wählen, Latenz und Durchsatz messen). Diese Aufgabe können wir nicht im Original prüfen.

Teacher-Student oder Knowledge Distillation verlangt keine Folie. Verlangt ist Self-Training in der Form „Auto-Labels erzeugen, korrigieren, neu trainieren“.

Status: ✅ erfüllt und geprüft · 🟡 teilweise · ❌ fehlt · ⏳ wartet auf andere · ❔ nicht prüfbar

## Pflichtaufgaben

| Anforderung | Quelle | Wer | Nachweis | Status | Lücke und nächster Schritt |
| --- | --- | --- | --- | --- | --- |
| Erkennung von Auto, Lkw, Fahrrad, Person mit Box, Klasse, Score | Projekt F4, F5 | Nicolas | [Hauptmodell](detector/README.md) | 🟡 | Lkw 0 von 7 im Test, abgestellte Fahrräder nicht gelabelt. Mehr Daten, Fahrradklasse mit dem Dozenten klären |
| Git-Repository, README, venv | Projekt F10 | Team | dieses Repository | ✅ | |
| Datensatz v1, v2 (10 % weg, neue dazu), zurück zu v1 | Woche 3 F29 | Team | Git-Tags `v1` und `v2`, Screenshots in Commit `d010f39` | 🟡 | Die Daten zu den Tags fehlen im heutigen DVC-Remote, `dvc pull` auf `v1` geht nicht mehr. Wer sie noch im Cache hat, sollte sie hochladen |
| Mindestens zwei Modelle vergleichen: Größe, Latenz (Batch 1 und 8), Durchsatz, Empfehlung | Woche 3 F30, F31 | Nicolas, Nick | [CNN-Notebook](../results/kitti_cnn_ssd.ipynb) Abschnitt 3, [nick.ipynb](../nick.ipynb) | ✅ | Zahlen aus dem Notebook, in diesem Audit nicht neu gemessen |
| 50 Bilder von Hand labeln | Woche 3 F33 | Team | [manual-50.json](../data/daimler/manual-50.json) | ✅ | |
| Welche Bilder entfernen, schwierige Beispiele, unklare Fälle | Woche 3 F33, 4.12. F39 | Jonas | [Daimler-Notebook](../results/daimler_prelabeling_experiments.ipynb), Klassenregeln in Abschnitt 1 | 🟡 | Keine ausdrückliche Antwort, welche Bilder wir entfernen würden, und keine drei Beispiele |
| Rest automatisch labeln, korrigieren, neu trainieren | 4.12. F40 bis F43 | Jonas | Daimler-Notebook Abschnitte 3 bis 6 | ✅ | |
| Vorher/Nachher, Zeitersparnis, drei korrigierte Beispiele, drei Lessons Learned | 4.12. F44, Woche 4 F46, F47 | Jonas | Daimler-Notebook Abschnitte 5, 6, 9 | 🟡 | Drei korrigierte Vorschläge und drei Lessons Learned nicht als solche ausgewiesen |
| MLflow, Experimente A und B mit Metriken, Artefakten, Tabelle | Woche 4 F52 bis F54 | Jonas | Daimler-Notebook Abschnitt 7 | ✅ | Runs liegen nur auf Jonas' Rechner, hier nur die Notebook-Ausgaben geprüft |
| Experiment C, Leakage-Frage, Empfehlung | 11.12. F55, F56 | Jonas | Daimler-Notebook Abschnitt 8 | ✅ | wie oben |
| Größerer Datensatz: prüfen, labeln, Split 70/15/15, DVC | Woche 5 F60, F61 | Jan | – | ❌ | DT V2 (2.964 Bilder) und V3 (1.130) sind weder in Git noch in DVC. Jan fragen |
| Fahrsequenzen nicht über Splits verteilen | Woche 5 F60, F61 | Jan, alle | [split.py](../src/detector/split.py) | 🟡 | Im kleinen Datensatz sind die Sequenzen unbekannt, die Validierung ist wahrscheinlich betroffen. Bei DT V2/V3 Sequenznummern festhalten |
| Gleiche Validierung und gleicher Test für alle Experimente | Woche 5 F61 | alle | [daimler-main-split.csv](../data/splits/daimler-main-split.csv) | 🟡 | Validierung wie in A bis C. Das Testset kam später dazu, B und C haben dessen Bilder im Training gesehen |
| Experiment D: Bagging mit drei Modellen, NMS, Vergleich mit Baseline | Woche 5 F61 bis F65 | Jan | – | ⏳ | wartet auf DT V2/V3 |
| Experiment E: Optuna, drei Parameter, mindestens drei Trials mit 10 bis 15 Epochen | Aufgabe 5b F67 bis F69 | Nick | – | ❌ | Kann starten. Baseline und `train.run(config)` stehen bereit. Nur auf der Validierung optimieren |
| FastAPI-Backend mit JSON-Antwort | Woche 6 F74 bis F76 | Nick | – | ❌ | `ObjectDetector` in [infer.py](../src/detector/infer.py) liefert Klasse, Score, Box und Zeit. Nick braucht die Gewichte |
| Streamlit-Frontend | Woche 6 F75, F77 | Nick | – | ❌ | |
| Monitoring und Dashboard | Woche 6 F79, F80 | Nick | – | ❌ | |

Optional sind die Regressionsaufgabe (Projekt F9, +10 %) und WBF (Woche 5 F64). Teamentscheidungen und keine Vorgaben sind: YOLOv8n als Hauptmodell, KITTI als Zusatzdaten, sechs Klassen, der Faster-R-CNN-Vergleich.

Folie 48 nennt außerdem beispielhaft ein Experiment „nach Rebalancing“. Als eigenes Experiment gibt es das nicht. Das Hauptmodell wiederholt Daimler-Bilder achtmal pro Epoche, um KITTI auszugleichen. Das ist kein Klassenausgleich.

## Fünf unbequeme Fragen

**1. Lkw sind Pflicht. Warum erkennt euer Modell keinen?**
Im Test findet es 0 von 7, in der Validierung 1 von 7. Im Daimler-Training gibt es keinen einzigen Lkw, weil alle sieben handgelabelten im Testset liegen. Die 671 Lkw aus KITTI reichen nicht: andere Kamera, andere Perspektive. Auch COCO-Modelle finden keinen der Test-Lkw. Das Modell ist deshalb vorläufig, wir brauchen Lkw aus DT V2 und V3.

**2. Woher wisst ihr, dass Training und Validierung unabhängig sind?**
Sie sind es wahrscheinlich nicht. 30 von 56 Validierungsbildern haben ein fast gleiches Trainingsbild, und die Dateinamen verraten nur die Zeit des Screenshots. Wir haben die Validierung behalten, damit sie zu A bis C passt, und zusätzlich auf den 26 unähnlicheren Bildern gerechnet. Die Reihenfolge der Rezepte bleibt dort gleich. Im Testset gibt es keine fast gleichen Bilder, dort sinkt die mAP50-95 der Kernklassen von 0,63 auf 0,32.

**3. Ist euer Rezept wirklich besser als das einfachere?**
Nicht nachgewiesen. Auf der Validierung liegt es bei drei Seeds vorn, der Abstand entspricht etwa der Streuung. Im Test ist die mAP gleich. Der messbare Vorteil sind halb so viele Fehlalarme (16 statt 32) bei gleich vielen gefundenen Objekten.

**4. Habt ihr Self-Training gemacht oder nur Fine-Tuning?**
Beides. YOLOv8m hat 249 Bilder vorgelabelt, wir haben die Vorschläge korrigiert und damit trainiert. So beschreibt es die Vorlesung. Mit ungeprüften Pseudo-Labels haben wir nur auf KITTI gearbeitet (131 Bilder, +0,75 Prozentpunkte mAP, ohne Kontrolllauf mit gleicher Trainingsdauer). Knowledge Distillation haben wir nicht eingesetzt.

**5. Eure Labels stammen zum Teil von einem Modell. Messt ihr nicht nur, wie ähnlich sich zwei YOLOs sind?**
Teilweise. In der Validierung sind 28 von 104 Boxen unveränderte Vorschläge. Darum haben wir getrennt gezählt: Von den 76 von Hand gezeichneten Boxen findet unser Modell 54, das größere YOLOv8m ohne Training 14. Der Gewinn durch unser Training hängt also nicht an den übernommenen Vorschlägen.
