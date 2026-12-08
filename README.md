# Data_Science_Projekt

Das Projekt schätzt aus SteamDB-Preisverläufen für die Region EU, ob innerhalb der nächsten 30 Tage ein neuer Rabatt beginnt und wie hoch er bei Eintritt ausfällt. Beide Modelle verwenden die Preishistorie des Spiels und seine Position im Jahresverlauf. Der [CRISP-DM-Plan](MODEL_PLAN.md) dokumentiert den Ablauf und die [Modellwahl](MODEL_PLAN.md#entscheidungsweg-zum-grundmodell).

## Modelle trainieren und ausführen

Die Befehle im Projektordner mit Python 3.11 ausführen.

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m steam_discount audit
python -m steam_discount train
python -m steam_discount predict --latest
python -m steam_discount predict --as-of 2026-11-28
```

`train` erstellt beide Modellstufen. `predict` gibt je App die Wahrscheinlichkeit eines neuen Rabatts (`discount_probability_30d`, 0 bis 1) und die erwartete höchste Rabatthöhe bei Eintritt (`expected_discount_if_sale_pct`, 0 bis 100 %) aus. Die lineare Regression wird auf Fenstern mit tatsächlich bestätigtem Rabattstart trainiert. Für die beobachtete Rabatthöhe zählen Preisstufen dieser Aktionen bis einschließlich Tag 30.

`--latest` nutzt pro Spiel den letzten gültig beobachteten Preisstand. Der Export `forecast_latest.csv` enthält dessen Datum (`as_of_date`), die Basis `latest_observation` und das zugehörige Prognosefenster von Tag 1 bis Tag 30. Die Fenster können deshalb zwischen Spielen voneinander abweichen. Ein neuer SteamDB-Export aktualisiert den Preisstand für das betreffende Spiel.

Fehlt zu einem beobachteten Preis der reguläre Referenzpreis, kann `--latest` einen geprüften Wert aus [regular_price_overrides.csv](Data/regular_price_overrides.csv) verwenden. Trage dafür App-ID, regulären EUR-Preis, das genaue Beobachtungsdatum (`valid_on`), Prüfdatum und Quelle ein. Für Car Mechanic Simulator 2021 ist der am 29. November im deutschen Steam Store bestätigte reguläre Preis von 24,50 EUR dem Preisstand vom 28. November zugeordnet. Die SteamDB-Historie zeigt dieses Preisniveau zuvor am 17. November. Im Export kennzeichnen die `reference_override_*`-Spalten die verwendete Ergänzung.

`--as-of` nutzt einen einzelnen Stichtag für alle Spiele und verlangt vollständig abgedeckte Tage. Bei älteren Exporten kann ein Spiel dann den Status `outside_coverage` erhalten. Training und Backtest verwenden dieselbe strenge Abdeckung. Kalenderdaten und Publikationsdaten stehen in [steam_events.csv](Data/calendars/steam_events.csv).

Für den Abgleich am ersten wöchentlichen Teststichtag verwende `python -m steam_discount predict --as-of 2024-10-14` und vergleiche die gemeinsamen App-IDs mit `test_predictions.csv`.

## Szenario ohne angekündigten Steam-Saison-Sale

```shell
python -m steam_discount predict --latest --scenario-as-of 2027-03-25
```

Der Vergleichsexport `artifacts/logistic/forecast_scenario_2027-03-25.csv` enthält die Prognose am letzten Datenstand und das Szenario für **26. März bis 24. April 2027**. Der Parameter bezeichnet den Tag vor dem Beginn des 30-Tage-Fensters. Im Projektkalender fällt das Fenster zwischen den Spring und den Summer Sale.

Die Simulation hält Preisstand und bisherige Rabattmerkmale pro Spiel fest. Die Position im Jahresverlauf wird für den Szenariostichtag neu berechnet. `scenario_discount_probability_30d` und `scenario_expected_discount_if_sale_pct` enthalten die beiden Schätzungen für das spätere Fenster. `scenario_delta_pp` misst die Änderung der Eintrittswahrscheinlichkeit in Prozentpunkten. Die Spalten zu angekündigten Sale-Tagen beschreiben das jeweilige Fenster anhand des Kalenders am ursprünglichen Datenstichtag.

Das [Auswertungsnotebook](Untitled.ipynb) liest die erzeugten Dateien und zeigt Datenabdeckung, beispielhafte Preisepisoden, Testkennzahlen und Kalibrierung an.

Der Trainingslauf schreibt in `artifacts/logistic/`:

- `report.md` und `metrics.json` mit Splitgrenzen, getesteten Gruppen, Baselines und Kennzahlen des historischen Backtests.
- `data_audit.json`, `price_episodes.csv` und `labels.csv` zur Daten- und Zielprüfung. `observed_discount_depth_pct` in `labels.csv` ist die maximale Tiefe im jeweiligen 30-Tage-Fenster.
- `validation_grid.csv` mit den getesteten Regularisierungen für `annual_pattern`.
- `calibration.png`, `calibration.csv`, `roc.png` und `test_predictions.csv` zum Backtest. Die ROC-Kurve markiert den 50-%-Schwellenwert, an dem der F1-Score berechnet wird.
- `depth_test_predictions.csv` mit beobachteten Rabatthöhen, Schätzungen, Baselines und Fehlern in Prozentpunkten für alle positiven Testfenster.
- `logistic.joblib` enthält beide trainierten Modelle. `coefficients.csv` zeigt die Koeffizienten der logistischen Regression. `predict` schreibt je nach Stichtag `forecast_latest.csv` oder `forecast.csv`.

## Daten- und Modellannahmen

- Die 70/15/15-Grenzen beziehen sich auf Kalendertage. Die Stichtage liegen montags. Das 30-Tage-Fenster und die Bestätigungsfrist von 21 Tagen werden an den Blockgrenzen berücksichtigt.
- Der historische Preis gilt bis zum nächsten Wechsel innerhalb der beobachteten Abdeckung. Die tagesgenaue Auswertung endet am Tag vor der letzten gültigen Beobachtung. UTC ist die angenommene Quellzeitzone. Stichtage und Kalendermerkmale verwenden `Europe/Berlin`.
- Ein reguläres Preisniveau wird nach 14 stabilen Kalendertagen initialisiert. Eine Senkung um mindestens 5 % mit Rückkehr zum bisherigen Niveau gilt als Rabatt; eine 30 Tage unveränderte Senkung kann als dauerhaftes Preisregime gelten. Unklare Zeitfenster bleiben beim Training unberücksichtigt.
- Der Sale-Kalender liefert die saisonabhängige Baseline und die Gruppen für die Auswertung. Beide Modelle verwenden die Preishistorie des jeweiligen Spiels und vier periodische Merkmale zum Jahresverlauf.
- Der chronologische Validierungsblock dient der Wahl der Regularisierung der logistischen Regression und der Beurteilung der linearen Regression. Deren Vergleichsmodelle sind der Median der Trainingsziele und die letzte am Stichtag bestätigte Rabatthöhe. Der später liegende Testblock wurde bereits für Modellvergleiche verwendet. Eine unabhängige Abschlussbewertung erfordert einen neuen Zeitraum.

Für die Zeitgrenzen lässt sich ein separater Sensitivitätslauf ausführen, beispielsweise `python -m steam_discount --date-shift=1 train --out artifacts/sensitivity/plus-one`.
