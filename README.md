# Data_Science_Projekt

Das Projekt prognostiziert aus SteamDB-Preisverläufen für die Region EU, ob innerhalb der nächsten 30 Tage ein neuer Rabatt beginnt. Der [CRISP-DM-Plan](MODEL_PLAN.md) beschreibt das Vorgehen für beide Modellstufen.

## Logistische Regression ausführen

Die Befehle im Projektordner mit Python 3.11 ausführen.

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m steam_discount audit
python -m steam_discount train
python -m steam_discount predict --latest
python -m steam_discount predict --as-of 2026-11-28
```

`--latest` nutzt pro Spiel den letzten gültig beobachteten Preisstand. Der Export `forecast_latest.csv` enthält dessen Datum (`as_of_date`), die Basis `latest_observation` und das zugehörige Prognosefenster von Tag 1 bis Tag 30. Die Fenster können deshalb zwischen Spielen voneinander abweichen. Ein neuer SteamDB-Export aktualisiert den Preisstand für das betreffende Spiel.

Fehlt zu einem beobachteten Preis der reguläre Referenzpreis, kann `--latest` einen geprüften Wert aus [regular_price_overrides.csv](Data/regular_price_overrides.csv) verwenden. Trage dafür App-ID, regulären EUR-Preis, das genaue Beobachtungsdatum (`valid_on`), Prüfdatum und Quelle ein. Für Car Mechanic Simulator 2021 ist der am 29. November im deutschen Steam Store bestätigte reguläre Preis von 24,50 EUR dem Preisstand vom 28. November zugeordnet. Die SteamDB-Historie zeigt dieses Preisniveau zuvor am 17. November. Im Export kennzeichnen die `reference_override_*`-Spalten die verwendete Ergänzung.

`--as-of` nutzt einen einzelnen Stichtag für alle Spiele und verlangt vollständig abgedeckte Tage. Bei älteren Exporten kann ein Spiel dann den Status `outside_coverage` erhalten. Training und Backtest verwenden dieselbe strenge Abdeckung. Kalenderdaten und Publikationsdaten stehen in [steam_events.csv](Data/calendars/steam_events.csv).

## Szenario ohne angekündigten Steam-Saison-Sale

```shell
python -m steam_discount predict --latest --scenario-as-of 2027-01-04
```

Der Vergleichsexport `artifacts/logistic/forecast_scenario_2027-01-04.csv` enthält die Prognose am letzten Datenstand und eine Kalender-Simulation für **5. Januar bis 3. Februar 2027**. Der Steam Winter Sale endet am 4. Januar, der Spring Sale beginnt am 18. März. Themenspezifische Aktionen und Angebote einzelner Publisher bleiben möglich. [Steamworks-Kalender](https://partner.steamgames.com/doc/marketing/upcoming_events)

Die Simulation hält Preisstand und vergangene Rabattmerkmale pro Spiel fest und ersetzt das Datum und die Kalendermerkmale des Prognosefensters. Sie berücksichtigt Termine, die am zugrunde liegenden Datenstichtag bereits bekannt waren. `scenario_delta_pp` misst die Veränderung in Prozentpunkten. `without_winter_signal_probability_30d` bewertet zusätzlich das ursprüngliche Fenster mit ausgeblendetem Winter-Sale-Kalender, bei gleichem Datum und Preisstand. Das zeigt den Einfluss des Kalendersignals innerhalb des Modells. Die vom Modell gelernte allgemeine Saisonalität ist in diesem Zusatzvergleich weiterhin aktiv.

Das [Auswertungsnotebook](Untitled.ipynb) liest die erzeugten Dateien und zeigt Datenabdeckung, beispielhafte Preisepisoden, Testkennzahlen und Kalibrierung an.

Der Trainingslauf schreibt in `artifacts/logistic/`:

- `report.md` und `metrics.json` mit Splitgrenzen, Baselines und Abschlusstest.
- `data_audit.json`, `price_episodes.csv` und `labels.csv` zur Daten- und Zielprüfung.
- `validation_grid.csv` mit den Varianten und getesteten Regularisierungen.
- `calibration.png`, `calibration.csv` und `test_predictions.csv` zum Backtest.
- `logistic.joblib` für den Prognoselauf, `coefficients.csv` zur Einordnung der Modellmerkmale und `forecast_latest.csv` oder `forecast.csv` nach Ausführung von `predict`.

## Daten- und Modellannahmen

- Die 70/15/15-Grenzen beziehen sich auf Kalendertage. Die Stichtage liegen montags. Das 30-Tage-Fenster und die Bestätigungsfrist von 21 Tagen werden an den Blockgrenzen berücksichtigt.
- Der historische Preis gilt bis zum nächsten Wechsel innerhalb der beobachteten Abdeckung. Die tagesgenaue Auswertung endet am Tag vor der letzten gültigen Beobachtung. UTC ist die angenommene Quellzeitzone. Stichtage und Kalendermerkmale verwenden `Europe/Berlin`.
- Ein reguläres Preisniveau wird nach 14 stabilen Kalendertagen initialisiert. Eine Senkung um mindestens 5 % mit Rückkehr zum bisherigen Niveau gilt als Rabatt; eine 30 Tage unveränderte Senkung kann als dauerhaftes Preisregime gelten. Unklare Zeitfenster bleiben beim Training unberücksichtigt.
- Der Modellvergleich berücksichtigt bekannte Steam-Saisontermine, vergangene Rabatte anderer Spiele desselben Publishers und einzelne belegte Publisher-Sales. Die Erfassung von Publisher-Ankündigungen ist selektiv. Publisher- und Genre-Angaben kommen aus dem aktuellen Stammdatenstand.

Für die Zeitgrenzen lässt sich ein separater Sensitivitätslauf ausführen, beispielsweise `python -m steam_discount --date-shift=1 train --out artifacts/sensitivity/plus-one`.
