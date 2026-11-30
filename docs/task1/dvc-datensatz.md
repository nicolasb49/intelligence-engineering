# Aufgabe 1 · KITTI mit DVC versionieren

Auf dem Branch `nicolas` ist der Übungsdatensatz unter `data/task1/kitti.dvc` versioniert. Er enthält KITTI-Straßenbilder und die zugehörigen 2D-Labeldateien. Beide Versionen liegen im konfigurierten DVC-Remote `storage`. Am Ende ist **v1** wiederhergestellt.

## Was hat sich geändert?

| Stand | Git-Commit | Bilder | Labeldateien | DVC-Verzeichnishash (MD5) |
| --- | --- | ---: | ---: | --- |
| v1 | `aad3f08` | 7.000 | 7.000 | `3f38b2e5b078caff94117c973a4376e3.dir` |
| v2 | `6ec9d38` | 6.781 | 6.781 | `97ba6e6aaa26d5c45d8372604cdd3d72.dir` |
| v1 wiederhergestellt | `eaf8445` | 7.000 | 7.000 | `3f38b2e5b078caff94117c973a4376e3.dir` |

v1 enthält die ersten 7.000 beschrifteten KITTI-Bilder nach Bild-ID (`000000` bis `006999`). Für v2 wurde jedes zehnte Bild entfernt, beginnend mit `000009`. Das sind genau **700 von 7.000 Bildern (10 %)**. Hinzu kamen die **481** zuvor zurückgehaltenen Originalbilder mit den IDs `007000` bis `007480`. Jede Änderung umfasst das Bild und sein gleichnamiges Label. Damit ergibt sich für v2 ein Bestand von 7.000 − 700 + 481 = **6.781 Bild-Label-Paaren**.

Für beide Stände wurde zuerst das Datenverzeichnis mit `dvc add data/task1/kitti` erfasst und mit `dvc push data/task1/kitti.dvc` gesichert. Anschließend wurde der jeweilige Zeiger in Git eingecheckt.

## Git- und DVC-Historie

Git zeigt die drei Commits für den DVC-Zeiger.

![Git-Terminal mit dem Branch nicolas und den Commits für v1, v2 und die Rückkehr zu v1](screenshots/01-git-historie.png)

DVC zählt für Bilder und Labels jeweils 481 Zugänge und 700 Abgänge. Beim Vergleich der ursprünglichen mit der wiederhergestellten v1 ergibt `dvc diff --json` eine leere Änderungsmenge (`{}`).

![DVC-Terminal mit dem Versionsvergleich für Bilder und Labels und einem sauberen Status nach der Wiederherstellung](screenshots/02-dvc-historie.png)

## Nachweis der Reproduzierbarkeit

Vor der Änderung wurde für jede Datei der relative Pfad und der SHA-256-Hash ihres Inhalts erfasst. Nach der Rückkehr zu v1 waren alle **14.000 Einträge** identisch. Ein zweiter Test startete mit einem frischen Klon von `nicolas`, leerem DVC-Cache und leerem Datenverzeichnis. `dvc pull data/task1/kitti.dvc` stellte alle 14.000 Dateien allein aus dem DVC-Remote wieder her.

![Terminal mit der Dateianzahl, drei identischen SHA-256-Manifestprüfsummen und dem erfolgreichen Vergleich des frischen Klons mit v1](screenshots/03-reproduzierbarkeit.png)

### Selbst prüfen

Voraussetzungen sind die [Projektumgebung und Zugriff auf den DVC-Remote](../../README.md#projekt-einrichten). Die Befehle laufen vom Projektordner aus auf `nicolas`. Sie wechseln nur den Zeiger des Übungsdatensatzes.

```bash
# v2 laden und den Unterschied zur ursprünglichen v1 anzeigen
git restore --source=6ec9d38 --worktree -- data/task1/kitti.dvc
dvc pull data/task1/kitti.dvc
dvc diff aad3f08 6ec9d38 --targets data/task1/kitti/image_2 | tail -1

# v1 wiederherstellen
git restore --source=aad3f08 --worktree -- data/task1/kitti.dvc
dvc pull data/task1/kitti.dvc
dvc status data/task1/kitti.dvc

# Alle relativen Pfade und Dateiinhalte in stabiler Reihenfolge prüfen
(cd data/task1/kitti && find image_2 label_2 -type f | LC_ALL=C sort | xargs shasum -a 256) | shasum -a 256
```

Das v1-Manifest ergibt die SHA-256-Prüfsumme `eb20b44a9cf9d680e8b0328d41e6add420e6edb46bd861df2c3330ab1150e86f`.
