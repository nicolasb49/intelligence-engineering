# KITTI · Datenversionierung und ADAS-Objekterkennung

Das [Ergebnisnotebook](results/kitti_adas_ergebnisse.ipynb) enthält beide Aufgaben mit DVC-Nachweis, SSD-Iteration, Modellvergleich und Entscheidung für den ADAS-Test. Tabellen und Bilder sind eingebettet. Für die Präsentation genügt diese Datei.

## Experimente wiederholen

Im Repository-Stamm mit Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dvc pull
python -m src.evaluate_ssd_iteration
python -m src.compare_kitti
```

DVC bezieht Daten und Gewichte aus dem konfigurierten Remote `storage` im Nachbarordner `intelligence-engineering-dvc-storage`. Die Auswertungen erzeugen ihre Messdateien lokal unter `runs/kitti/`. Die [Split-Manifeste](data/splits/) legen die Bildauswahl fest. Der [Trainingscode](src/training/) enthält die Läufe für SSD und YOLOv8n.
