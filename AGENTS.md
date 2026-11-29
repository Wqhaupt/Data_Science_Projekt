# Projektanweisungen

Dieses Projekt prognostiziert Steam-Rabatte für kostenpflichtige Spiele im EUR-Datensatz. Der [Umsetzungsplan](MODEL_PLAN.md) folgt den sechs Phasen von CRISP-DM.

## Vorgehen nach CRISP-DM

1. **Fachliches Verständnis (Business Understanding).** Prognoseziel, Zielgruppe, Zeithorizont und Erfolgskriterien festlegen.
2. **Datenverständnis (Data Understanding).** Quellen, App-ID-Abdeckung, Preisverläufe und Grenzen der Beobachtung prüfen. Erkenntnisse im Datenbericht festhalten.
3. **Datenaufbereitung (Data Preparation).** Preise, Rabattlabels, Kalender und Stichtagsmerkmale reproduzierbar erzeugen und mit kleinen Testfällen absichern.
4. **Modellierung (Modeling).** Baselines und beide Regressionen trainieren. Merkmale und Modellparameter anhand des Validierungsblocks auswählen.
5. **Evaluierung (Evaluation).** Festgelegte Modelle auf dem Testblock bewerten und ihre Eignung für das fachliche Ziel dokumentieren.
6. **Bereitstellung (Deployment).** Einen lokal ausführbaren Prognoselauf, CSV-Export und eine kurze Anleitung zur Aktualisierung bereitstellen.

Kehre bei Bedarf in die betroffene Phase zurück und dokumentiere die Entscheidung. Wenn Ergebnisse des Abschlusstests zur Modellüberarbeitung führen, plane für die nächste abschließende Bewertung einen neuen, bisher ungenutzten späteren Zeitraum ein.

## Kursvorgaben

- Verwende das Anforderungsblatt als Maßstab für Prüfungsleistung und Abgabe. Nutze das Vorlesungsskript als methodische Referenz. Der [Abschnitt zur Prüfungsleistung](MODEL_PLAN.md#prüfungsleistung-und-abgabe) enthält Formate, Frist und Abgabecheckliste.
- Halte für jede CRISP-DM-Phase Entscheidungen, Ergebnisse, Schwierigkeiten und Belege für die Ausarbeitung fest. Führe den Machine Learning Canvas anhand der Vorlage aus dem Vorlesungsskript und aktualisiere ihn mit den Projektergebnissen.
- Der chronologische 70/15/15-Split gilt für diese Zeitreihen. Übertrage aus dem Skript die Trennung von Training, Modellauswahl und Abschlusstest sowie die Regeln gegen Data Leakage auf diesen Split.

## Modellziel

- Die logistische Regression schätzt pro Steam-App und Stichtag die Wahrscheinlichkeit, dass in den folgenden 30 Kalendertagen ein neuer Rabatt beginnt.
- Die lineare Regression schätzt bei Eintritt eines Rabatts dessen größte Tiefe im Prognosefenster in Prozentpunkten. Sie wird mit positiven Fenstern trainiert.
- Gib Eintrittswahrscheinlichkeit und bedingte Rabatthöhe separat aus. Das Produkt beider Werte ist die erwartete maximale Rabatthöhe, wenn Fenster ohne neuen Rabatt als null zählen.

## Quelldaten und Zeitbezug

- Behandle `Data/masterdata.csv` und `Data/historic/*.csv` als Rohdaten. Lege normalisierte Daten, Berichte und Modelle in einem separaten Ausgabeverzeichnis ab.
- Die historischen Preisdateien sind manuelle SteamDB-CSV-Exporte aus der Ansicht „Price history (EU)“ in EUR. Behandle sie als erfasste Preisänderungen und dokumentiere pro Datei die belegbare Abdeckung sowie die Interpretation der Zeitstempel.
- Verknüpfe Dateien über die Steam-`app_id`. Prüfe die Abdeckung und protokolliere fehlende oder verwaiste Historien. Verwende `genres` als Mehrfachmerkmal.
- Verwende für historische Features ausschließlich Informationen, die am jeweiligen Stichtag verfügbar waren. Die aktuellen Stammdatenfelder `max_price` und `current_list_price` bleiben Analyse- und Anzeigeinformationen. Die historische Rabattberechnung verwendet einen zeitbezogenen regulären Referenzpreis.
- Versioniere Sale-Kalender einschließlich Quelle und Bekanntgabedatum. Berücksichtige bei Prognosen ausschließlich bis zum Stichtag bekannte Ankündigungen. Trenne Steam-Saisonaktionen von Publisher-Sales.
- Verwende für **alle** Spiele dieselben chronologischen Grenzen im gemeinsam erfassten Kalenderzeitraum. Die ersten 70 % dienen dem Training, die nächsten 15 % der Validierung und die letzten 15 % dem Abschlusstest. Bestimme die Grenzen anhand von Kalendertagen und trainiere Vorverarbeitung und Modelle auf dem Trainingsblock.
- Prüfe an jeder Splitgrenze das 30-Tage-Zielfenster und die Frist zur Labelbestätigung. Nutze Trainingslabels nur, wenn sie vor Beginn der Validierung verfügbar sind. Nutze Validierungslabels für die Modellauswahl nur, wenn sie vor Beginn des Tests verfügbar sind.

## Umsetzung und Prüfung

- Halte Lade-, Feature-, Trainings- und Prognoselogik in importierbaren Python-Modulen. Nutze das Notebook zur Exploration und Ergebnisdarstellung.
- Verwende dieselbe Feature-Pipeline beim Backtest und bei der Prognose. Fixiere Abhängigkeiten und speichere Konfiguration, Datenstand, Splitgrenzen, Kennzahlen und Seed mit dem Modell.
- Prüfe Umformung und Zeitgrenzen an kleinen Testfällen. Decke doppelte Zeitstempel, beide Datumsformate, Dauerpreisänderungen, laufende Aktionen, zensierte Fenster und vorab bekannte Sale-Termine ab.
- Vergleiche beide Modelle mit einfachen Baselines. Berichte Wahrscheinlichkeitskalibrierung, Fehler der Rabatthöhe und Datenabdeckung. Weise Ergebnisse während und außerhalb der Steam-Saisonaktionen separat aus.
- Aktualisiere den Umsetzungsplan, wenn sich eine fachliche Annahme oder ein Abnahmekriterium infolge der Umsetzung ändert.
