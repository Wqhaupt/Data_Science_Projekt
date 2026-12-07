# Logistische Regression für Steam-Rabatte

Ziel ist der Beginn mindestens einer bestätigten Preisaktion an Tag 1 bis 30.
Die Bewertung verwendet aus SteamDB-Preisverläufen abgeleitete Labels.

## Chronologischer 70/15/15-Split

Abgedeckte Kalendertage: 2012-09-08 bis 2026-11-27. Validierung ab 2022-08-22, Test ab 2024-10-09.

| Block | Auswertbare Fenster | Positive Fenster | Spiele | Mit bekanntem Saisontermin | Mit bekanntem Publisher-Sale |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 23025 | 12685 | 99 | 1442 | 13 |
| validation | 11130 | 6886 | 120 | 4735 | 0 |
| test | 12351 | 7978 | 125 | 4917 | 6 |

## Abschlusstest

Die Validierung nach Brier Score wählte `with_catalog_snapshot` mit `C=0.01` unter den Modellen mit Saison- und Publisher-Merkmalen.
Average Precision fasst die Precision-Recall-Kurve zusammen.

| Modell | Brier Score ↓ | Log Loss ↓ | Average Precision ↑ |
| --- | ---: | ---: | ---: |
| logistic | 0.2057 | 0.6027 | 0.8174 |
| historical_rate | 0.2377 | 0.6685 | 0.6459 |
| season_rate | 0.2378 | 0.6686 | 0.6152 |

Im Abschlusstest lag der Brier Score der Regression unter beiden Baselines.

Die Teilgruppen und die Sensitivitätsprüfung mit nicht überlappenden Fenstern stehen in `metrics.json`.
Die Kalibrierung ist in `calibration.png` dargestellt.

## Grenzen

- Bestätigte Rabatte werden über eine Rückkehr zum vorherigen Preisniveau erkannt. Lange oder mehrstufige Preisänderungen können deshalb ausgeschlossen oder anders eingeordnet werden.
- Die Quellzeitzone wird angenommen und kann beim Training geändert werden. Die letzte Preisbeobachtung begrenzt die belastbare Abdeckung pro Spiel.
- Offizielle Kalendereinträge sind selektiv belegt. Fehlende Ankündigungen bedeuten fehlende Information. Publisher-Zuordnungen und Genres stammen aus dem aktuellen Stammdatenstand.
- Wöchentliche Fenster überlappen sich. Die Anzahl der Zeilen entspricht daher keiner ebenso großen Zahl unabhängiger Preisereignisse.
