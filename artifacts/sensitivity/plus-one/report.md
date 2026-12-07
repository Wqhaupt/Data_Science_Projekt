# Logistische Regression für Steam-Rabatte

Ziel ist der Beginn mindestens einer bestätigten Preisaktion an Tag 1 bis 30.
Die Bewertung verwendet aus SteamDB-Preisverläufen abgeleitete Labels.

## Chronologischer 70/15/15-Split

Abgedeckte Kalendertage: 2012-09-10 bis 2026-11-29. Validierung ab 2022-08-24, Test ab 2024-10-11.

| Block | Auswertbare Fenster | Positive Fenster | Spiele | Mit bekanntem Saisontermin | Mit bekanntem Publisher-Sale |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 23015 | 12023 | 99 | 1442 | 13 |
| validation | 11166 | 6649 | 120 | 4733 | 0 |
| test | 12373 | 7562 | 125 | 4906 | 6 |

## Abschlusstest

Die Validierung nach Brier Score wählte `with_catalog_snapshot` mit `C=0.01` unter den Modellen mit Saison- und Publisher-Merkmalen.
Average Precision fasst die Precision-Recall-Kurve zusammen.

| Modell | Brier Score ↓ | Log Loss ↓ | Average Precision ↑ |
| --- | ---: | ---: | ---: |
| logistic | 0.2119 | 0.6225 | 0.7898 |
| historical_rate | 0.2455 | 0.6842 | 0.6112 |
| season_rate | 0.2394 | 0.6719 | 0.6676 |

Im Abschlusstest lag der Brier Score der Regression unter beiden Baselines.

Die Teilgruppen und die Sensitivitätsprüfung mit nicht überlappenden Fenstern stehen in `metrics.json`.
Die Kalibrierung ist in `calibration.png` dargestellt.

## Grenzen

- Bestätigte Rabatte werden über eine Rückkehr zum vorherigen Preisniveau erkannt. Lange oder mehrstufige Preisänderungen können deshalb ausgeschlossen oder anders eingeordnet werden.
- Die Quellzeitzone wird angenommen und kann beim Training geändert werden. Die letzte Preisbeobachtung begrenzt die belastbare Abdeckung pro Spiel.
- Offizielle Kalendereinträge sind selektiv belegt. Fehlende Ankündigungen bedeuten fehlende Information. Publisher-Zuordnungen und Genres stammen aus dem aktuellen Stammdatenstand.
- Wöchentliche Fenster überlappen sich. Die Anzahl der Zeilen entspricht daher keiner ebenso großen Zahl unabhängiger Preisereignisse.
