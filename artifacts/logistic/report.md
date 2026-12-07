# Logistische Regression für Steam-Rabatte

Ziel ist der Beginn mindestens einer bestätigten Preisaktion an Tag 1 bis 30.
Die Bewertung verwendet aus SteamDB-Preisverläufen abgeleitete Labels.
Das Modell verwendet die Preishistorie und die Position im Jahresverlauf. Der Sale-Kalender liefert die saisonabhängige Baseline und die Vergleichsgruppen.
Die früheren Modellvergleiche und die Prüfung der Nachkalibrierung stehen im [CRISP-DM-Plan](../../MODEL_PLAN.md#entscheidungsweg-zum-grundmodell).

## Chronologischer 70/15/15-Split

Abgedeckte Kalendertage: 2012-09-09 bis 2026-11-28. Validierung ab 2022-08-23, Test ab 2024-10-10.

| Block | Auswertbare Fenster | Positive Fenster | Spiele | Mit bekanntem Saisontermin |
| --- | ---: | ---: | ---: | ---: |
| train | 23027 | 11978 | 99 | 3392 |
| validation | 11162 | 6436 | 120 | 4734 |
| test | 12364 | 7364 | 125 | 4906 |

## Historischer Backtest

Für `annual_pattern` ergab die Modellauswahl mit `C=0.01` den niedrigsten Brier Score (0.2144).
Average Precision fasst die Precision-Recall-Kurve zusammen.

| Modell | Brier Score ↓ | Log Loss ↓ | Average Precision ↑ |
| --- | ---: | ---: | ---: |
| logistic | 0.2355 | 0.6747 | 0.7566 |
| historical_rate | 0.2466 | 0.6862 | 0.5956 |
| season_rate | 0.2366 | 0.6661 | 0.6568 |

Im Backtest lag der Brier Score der Regression unter beiden Baselines.

Die Teilgruppen und die Sensitivitätsprüfung mit nicht überlappenden Fenstern stehen in `metrics.json`.
Die Kalibrierung ist in `calibration.png` dargestellt.
Der F1-Score bei einem Schwellenwert von 50% beträgt 0.6593.
Die ROC-AUC beträgt 0.6848. [ROC-Kurve](roc.png)

## Grenzen

- Der Testblock wurde bereits für frühere Modellversionen ausgewertet. Eine unabhängige abschließende Bewertung benötigt spätere, bisher ungenutzte Preisdaten.
- Bestätigte Rabatte werden über eine Rückkehr zum vorherigen Preisniveau erkannt. Lange oder mehrstufige Preisänderungen können deshalb ausgeschlossen oder anders eingeordnet werden.
- Die Quellzeitzone wird angenommen und kann beim Training geändert werden. Die letzte Preisbeobachtung begrenzt die belastbare Abdeckung pro Spiel.
- Die Auswertung nach Sale-Terminen beruht auf den belegten Kalenderankündigungen.
- Wöchentliche Fenster überlappen sich. Die Anzahl der Zeilen entspricht daher keiner ebenso großen Zahl unabhängiger Preisereignisse.
