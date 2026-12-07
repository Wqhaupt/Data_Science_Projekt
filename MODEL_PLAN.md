# Steam-Rabatte für die nächsten 30 Tage prognostizieren

Der Plan folgt CRISP-DM. Die sechs Phasen beschreiben Arbeitsziele und Ergebnisse. Wenn eine spätere Phase eine Annahme infrage stellt, kehre zur passenden früheren Phase zurück und dokumentiere die Änderung. [CRISP-DM-Übersicht von IBM](https://www.ibm.com/docs/en/spss-modeler/saas?topic=dm-crisp-help-overview)

Die logistische Regression ist als Grundmodell `annual_pattern` umgesetzt. Eine lineare Regression ergänzt die erwartete maximale Rabatttiefe bei Eintritt eines neuen Rabatts. Die [README](README.md#modelle-trainieren-und-ausführen) beschreibt den lokalen Ablauf. Die Ergebnisse stehen im [Backtest-Bericht](artifacts/logistic/report.md).

## 1. Fachliches Verständnis (Business Understanding)

Ziel ist eine Entscheidungshilfe für die Frage, ob sich das Warten auf einen Steam-Rabatt in den nächsten 30 Tagen lohnen könnte. Die Prognose gilt je kostenpflichtigem Spiel im EUR-Datensatz. Ihr Nutzen wird anhand der Kalibrierung der Wahrscheinlichkeiten und der Fehler bei der Rabatthöhe im Vergleich zu einfachen Baselines bewertet.

Eine Modellzeile steht für eine `app_id` an einem Stichtag `t`. Erzeuge Trainingsstichtage zunächst wöchentlich auf einem gemeinsamen Kalenderraster. Der Prognoselauf erhält einen frei wählbaren Stichtag. Der Stichtag endet um Mitternacht, und das Zielfenster umfasst `t+1` bis einschließlich `t+30`. Verwende `Europe/Berlin` als Prognosekalender. Prüfe zuerst die Zeitbasis der Exporte. Ist sie unbekannt, dokumentiere die Interpretation der Zeitstempel und prüfe Datumsgrenzen mit einem Versatz von einem Tag.

| Ausgabe | Definition |
| --- | --- |
| `discount_probability_30d` | Wahrscheinlichkeit für mindestens **einen neuen Beginn** eines bestätigten Rabatts im Zielfenster. Eine am Stichtag laufende Aktion zählt bei Fortsetzung zum aktuellen Status. |
| `expected_discount_if_sale_pct` | Erwartete größte bestätigte Rabatttiefe im Zielfenster, bedingt darauf, dass in ihm mindestens ein neuer Rabatt beginnt. Berücksichtigt werden die neuen Aktionen und ihre innerhalb des Fensters beobachteten Preisstufen. |

Die beiden Werte werden getrennt interpretiert. Eine Prognose kann etwa eine Wahrscheinlichkeit von 70 % für einen neuen Rabatt in den nächsten 30 Tagen angeben. Falls ein neuer Rabatt beginnt, beträgt der erwartete höchste Rabatt im Fenster in diesem Beispiel 40 %.

Die logistische Regression erhält ein binäres Label. Die lineare Regression erhält nur tatsächlich positive Fenster und die beobachtete maximale Rabatttiefe. Preise in EUR und Rabattwerte in Prozentpunkten abspeichern. Preise zum Stichtag und den Status einer bereits laufenden Aktion optional mit ausgeben.

**Ergebnis der Phase:** Festgelegte Prognoseausgaben, Nutzerfrage und Erfolgskriterien für den späteren Backtest.

Halte Ziel, Mehrwert, Kaufentscheidung und ML-Aufgaben im Machine Learning Canvas v0.4 aus dem Vorlesungsskript fest (PDF-Seiten 268–269). Ergänze im weiteren Verlauf Datenquellen und Erhebung, Merkmale, Modelltraining und Prognoselauf sowie Offline-Evaluierung und spätere Überwachung. Gib die Canvas-Quelle im Anhang an.

## 2. Datenverständnis (Data Understanding)

- **Quellen und Abdeckung erfassen.** `Data/masterdata.csv` enthält Spielstammdaten. `Data/historic/*.csv` stammt aus dem manuell heruntergeladenen SteamDB-Diagramm „Price history (EU)“ in EUR, jeweils über „Download CSV“. Vermerke je Datei App-ID, Region und soweit bekannt Exportzeitpunkt sowie gewählten Diagrammzeitraum. Im geprüften Ausgangsstand stimmen die App-IDs aller 125 Stammdatensätze und 125 Preisdateien überein. Erzeuge bei jedem Lauf einen neuen Abgleich. [SteamDB-Preishistorie](https://steamdb.info/pricechanges/)
- **Preisänderungen und Abdeckung prüfen.** SteamDB zeichnet Preisänderungen auf. Behandle `Final price` als beobachteten Endpreis und `Historical Low` als erfassten bisherigen Tiefstpreis. Prüfe anhand von Stichproben, ob die Exportzeilen eine fortlaufende Preisreihe ergeben, wie die Randpunkte des Diagramms abgebildet sind und wie Nullpreise, leere Preiszeilen und mehrere Preise am selben Zeitstempel zu behandeln sind. Bei Preisabweichungen prüfe auch die Paket- und Bundle-Zuordnung. [SteamDB-Preistracking](https://steamdb.info/pricechanges/) · [SteamDB zu Preisabweichungen](https://steamdb.info/faq/?guildid=467730051622764565)
- **Zeitzone der Exporte prüfen.** SteamDB kennzeichnet Website-Zeiten als UTC. Prüfe die zeitzonenlosen CSV-Zeitstempel separat anhand bekannter Aktionsstarts oder direkter Stichproben im Diagramm. Dokumentiere die bestätigte oder angenommene Zeitzone und konvertiere vor dem Kalenderabgleich in `Europe/Berlin`. [UTC-Hinweis von SteamDB](https://steamdb.info/sub/102184/history/)
- **Sale-Termine erfassen.** Der Projektkalender enthält die bekannten Steam-Saisonaktionen und ausgewählte Publisher-Sales aus der früheren Untersuchung. Für historische Steam-Saisonaktionen ohne belegte Vorankündigung wurde der Starttag als Bekanntgabedatum verwendet. Dadurch ist die Vorlaufzeit solcher Aktionen nur teilweise rekonstruierbar.
- **Explorative Datenanalyse dokumentieren.** Zeige exemplarische Preisverläufe, die zeitliche Abdeckung und nach der Label-Erstellung die Verteilung von Rabattfällen und Rabatttiefen. Begründe damit Entscheidungen zur Aufbereitung und halte Problemfälle wie dauerhafte Preisänderungen und unvollständige Fenster für den Bericht fest.

**Ergebnis der Phase:** Datenbericht mit Quellen, Zeitabdeckung, App-ID-Abgleich, Auffälligkeiten und den Annahmen, die in der Aufbereitung geprüft werden müssen.

## 3. Datenaufbereitung (Data Preparation)

### Preise und Rabattlabels

1. **Stammdaten laden.** Der Import liest `Data/masterdata.csv` als kommagetrennte UTF-8-Datei mit optionaler BOM und entfernt Leerzeichen an Feldgrenzen. Er prüft eindeutige numerische App-IDs, das Veröffentlichungsdatum und `is_free`. Berücksichtigt werden veröffentlichte, kostenpflichtige EUR-Einträge vom Typ `game`. Publisher, Genres und weitere Stammdaten stehen für die Exploration zur Verfügung.
2. **Preisdateien laden.** App-ID aus dem Dateinamen in `Data/historic/` lesen. Die Spalten heißen `DateTime`, `Final price` und `Historical Low`. Parser für Semikolon, Dezimalkomma sowie `YYYY-MM-DD HH:MM:SS` und `TT.MM.JJJJ HH:MM` bereitstellen. Preise in Cent normalisieren. Leere Endpreise ignorieren, vollständige Duplikate entfernen und unterschiedliche gültige Preise am gleichen Zeitstempel protokollieren. Übernimm die Reihenfolge des Exports für Konflikte nur, wenn ihre Semantik belegt ist. Andernfalls kennzeichne den betroffenen Zustand als unsicher. Prüfe Nullpreise auf Gratisaktionen oder fehlende Verfügbarkeit.
3. **Gültige Beobachtungsintervalle setzen.** In einer abgedeckten Preisänderungsreihe gilt der zuletzt beobachtete Preis bis zum nächsten Preiswechsel oder bis zum belegten Ende der Abdeckung. Prüfe den letzten Diagrammpunkt und gegebenenfalls den Exportzeitpunkt, bevor du eine Fortführung bis zum Exportende annimmst. Fehlende Historie, unbekannte Preiszustände und unvollständige Zielfenster erhalten ein fehlendes Label.
4. **Regulären Referenzpreis schätzen.** Der Import initialisiert einen regulären Preis nach 14 stabilen Kalendertagen und hält ihn für eine mögliche Aktion fest. Eine Senkung um mindestens 5 % kann als Rabatt gelten. Bei 30 Tagen auf einem neuen stabilen Preisniveau kann ein neues Preisregime beginnen. Für die aktuelle Prognose kann bei fehlendem Referenzpreis ein belegter Preis zum genauen Beobachtungsdatum verwendet werden. Die historischen Preismerkmale beruhen auf zeitbezogenen Preisregimen. `Historical Low`, `max_price` und `current_list_price` stehen als Kontextwerte in den Quelldaten.
5. **Rabatt und echte Preisänderung unterscheiden.** Eine vorübergehende Preissenkung mit Rückkehr zum regulären Niveau ist ein Rabattsignal. Eine bestätigte dauerhafte Preisänderung startet ein neues Preisregime. Nutze bei unklaren Fällen einen Status wie `unknown` und dokumentiere den Ausschluss. Berechne bei positivem Referenzpreis die Größe als `100 * (Referenzpreis - Aktionspreis) / Referenzpreis`. Verwende parametrisierte Toleranzen gegen Rundungsrauschen. Eine durchgehende Aktionsphase zählt als ein Ereignis, auch wenn sich ihre Tiefe ändert.
6. **Labels bestätigen und Rabatthöhe ermitteln.** Nach dem Zielfenster stehen 21 Kalendertage für die Bestätigung zur Verfügung. Bei einem offenen oder an der Splitgrenze ausgeschlossenen Label bleibt auch `observed_discount_depth_pct` leer. In positiven Fenstern wird je bestätigter neu begonnener Aktion der reguläre Referenzpreis vom Aktionsbeginn mit ihrem günstigsten Preis bis einschließlich Tag 30 verglichen. Über mehrere neue Aktionen zählt der höchste Prozentwert. `label_available_at` berücksichtigt die Bestätigungsfrist beim Backtest.

### Modellmerkmale und Saisonkalender

Der versionierte [Sale-Kalender](Data/calendars/steam_events.csv) hält Termine, Quellen und Bekanntgabedaten fest. Bei einer Terminänderung zählt für jeden Stichtag die zuletzt bekannte Fassung. `ends_at` enthält den Kalendertag, an dem die Aktion endet, auch wenn sie im Laufe dieses Tages ausläuft. Für die saisonabhängige Baseline, die Testgruppen und die Szenariohinweise zählt die Überschneidung mit bereits bekannten Steam-Saisonaktionen.

| Merkmalsgruppe | Inhalt des Grundmodells |
| --- | --- |
| Preishistorie | Beobachtungsdauer, regulärer Preis, aktueller Rabatt und laufende Preissenkung, Zeit seit dem letzten Preisregimewechsel, Zeit seit Beginn und Ende der letzten bestätigten Aktion, Rabattstarts in den letzten 30/90/365 Tagen sowie letzte und typische bestätigte Rabatttiefe. Für die Historie zählen nur am Stichtag bestätigte Aktionen. |
| Allgemeines Jahresmuster | Vier periodische Merkmale, jeweils Sinus und Kosinus für die Jahresposition und ihre erste Oberwelle. Die Periodik verbindet das Jahresende mit dem Jahresanfang. |

Die Standardisierung wird auf den Trainingsdaten gelernt. Die funktionale Trennung von Modellmerkmalen und Auswertungsgruppen erlaubt, das Modell auch in Fenstern mit spärlich belegtem Sale-Kalender zu verwenden. [Steam-Saisonaktionen](https://partner.steamgames.com/doc/marketing/discounts/seasonalsales)

**Ergebnis der Phase:** Reproduzierbarer Import, versionierter Sale-Kalender und Modelltabellen mit Stichtag, Merkmalen, Labels und `label_available_at`. Tests decken beide Zeitstempelformate, leere Preiszeilen, dauerhafte Preisänderungen, Rabattbeginn an Tag 1 und 30, Ausschluss an Tag 31, laufende Aktionen, unvollständige Fenster und verspätet bekannt gewordene Ankündigungen ab.

## 4. Modellierung (Modeling)

1. **Baselines.** Die historische Rabattquote ist der positive Anteil im Trainingsblock. Die saisonabhängige Baseline schätzt getrennte Quoten für Fenster mit und ohne bekannten Steam-Saisontermin und glättet sie mit 25 fiktiven Beobachtungen je Gruppe in Richtung der historischen Quote. Die Rabatthöhe wird mit dem Median der positiven Trainingsfenster sowie der letzten am Stichtag bestätigten Rabatthöhe verglichen. Fehlt bei der zweiten Baseline ein früherer Rabatt, gilt der Trainingsmedian.
2. **Modelle.** Das Grundmodell standardisiert seine 16 numerischen Merkmale und verwendet eine L2-regularisierte logistische Regression. Die lineare Regression (OLS) nutzt dieselben Merkmale und lernt ihre Standardisierung auf den positiven Trainingsfenstern. Das Modell minimiert quadratische Fehler. Der Export begrenzt die Rabatthöhe auf 0 bis 100 %. Der Bericht zählt Rohschätzungen, die außerhalb dieses Bereichs liegen. [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
3. **Chronologisch in 70/15/15 teilen.** Sei `d0` der erste zuverlässig erfasste Kalendertag und `D` die Zahl der Tage bis zum letzten erfassten Tag einschließlich beider Grenzen. Die Validierung beginnt bei `d0 + floor(0.70 * D)`, der Test bei `d0 + floor(0.85 * D)`. Für alle Spiele gelten dieselben Grenzen. Trainingslabels müssen vor Beginn der Validierung bekannt sein, Validierungslabels vor Beginn des Tests. Wegen der 30-Tage-Fenster, der Bestätigungsfrist und der Datenabdeckung können die Anteile der auswertbaren Zeilen abweichen. Die Trennung von Modellauswahl und späterer Bewertung folgt dem Vorlesungsskript (PDF-Seite 272).
4. **Tuning.** Die Pipeline vergleicht die Regularisierungswerte `C=0.01`, `0.1`, `1.0` und `10.0`. Maßgeblich ist der niedrigste Brier Score auf der Validierung, bei Gleichstand der Log Loss. Der aktuelle Lauf wählt `C=0.01` mit einem Brier Score von 0,2144 und einem Log Loss von 0,6177. Die Tabelle `validation_grid.csv` protokolliert die Kandidaten.
5. **Modelldiagnostik.** Prüfe, dass spätere Preiszeilen frühere Merkmale unverändert lassen und die Splitgrenzen die Labels korrekt trennen. Das Notebook zeigt die Fehler der linearen Regression über die Zeit und in Abhängigkeit von der geschätzten Rabatthöhe. Berücksichtige wiederholte Beobachtungen je Spiel und überlappende Zeitfenster (Vorlesungsskript, PDF-Seiten 296–302).

### Entscheidungsweg zum Grundmodell

1. **Saison- und Publisher-Signale prüfen.** Die erste Version testete konkrete Steam-Sale-Termine, frühere Aktivitäten anderer Spiele desselben Publishers, angekündigte Publisher-Sales und Stammdatenmerkmale wie Genre und Spielalter. Nach Ergänzung von 24 historischen Steam-Saisonaktionen gab es 3.392 statt 1.442 Trainingsfenster mit bekanntem Saisontermin. Im historischen Vergleich stieg der Brier Score des umfangreichen Modells von 0,2250 auf 0,2478. Der größte Anstieg trat in Fenstern ohne bekannten Saisontermin auf (0,2390 auf 0,2808). Bei älteren Aktionen, deren Ankündigung erst am Starttag belegt ist, kann ein vorausgehendes 30-Tage-Fenster trotz tatsächlich bevorstehendem Sale als Fenster ohne bekannten Termin in die Auswertung eingehen.
2. **Einfachere Merkmale vergleichen.** Auf derselben chronologischen Validierung erreichte die reine Preishistorie einen Brier Score von 0,2185. Die Ergänzung des allgemeinen Jahresmusters senkte ihn auf **0,2144**. Die beste Variante mit konkreten Terminen, Publisher-Merkmalen und Stammdaten erreichte 0,2318. Deshalb verwenden wir Preismerkmale und Jahresmuster für das finale Grundmodell. Die Baseline und die Testgruppen nutzen weiterhin den dokumentierten Saisonkalender.
3. **Nachkalibrierung erproben.** Eine globale Sigmoid-Funktion wurde anhand von 4.829 frühen Validierungsfenstern angepasst. Die Prüfung nutzte 5.579 Fenster ab der internen Grenze **16.09.2023**. Weitere 754 Fenster entfielen, weil ihre Labels erst ab dieser Grenze feststanden. Der Log Loss sank insgesamt von 0,6245 auf 0,5975 und bei bekannten Saisonterminen von 0,6234 auf 0,5524. In den übrigen Fenstern stieg er von 0,6254 auf 0,6337. Weil das vorher festgelegte Kriterium eine Verschlechterung dieser Teilgruppe ausschloss, verwenden wir die Wahrscheinlichkeiten des Grundmodells. Für die finale Regularisierung steht der vollständige Validierungsblock zur Verfügung.

## 5. Evaluierung (Evaluation)

- **Kennzahlen.** Brier Score und Log Loss bewerten die Wahrscheinlichkeiten, die Kalibrierungskurve vergleicht sie mit beobachteten Häufigkeiten. Average Precision und ROC-AUC bewerten die Rangfolge der Vorhersagen. Die ROC-Kurve und die Confusion Matrix verwenden 50 % als Referenz für das Fachgespräch. Der F1-Score fasst Precision und Sensitivität an diesem Punkt zusammen. Der Prognoseexport liefert Wahrscheinlichkeiten. [Wahrscheinlichkeitskalibrierung in scikit-learn](https://scikit-learn.org/stable/modules/calibration.html)
- **Rabatthöhe.** Die lineare Regression erreicht in 7.364 positiven Testfenstern einen MAE von 4,89 und einen RMSE von 8,37 Prozentpunkten. Der Trainingsmedian erzielt 17,81 und 20,49. Die letzte bekannte Rabatthöhe erzielt den niedrigsten MAE (4,02), während die lineare Regression den niedrigsten RMSE erreicht (Baseline 9,49). Damit ist die letzte bekannte Rabatthöhe im mittleren absoluten Fehler genauer, während die Regression beim Maß mit stärkerer Gewichtung großer Fehler besser abschneidet (Vorlesungsskript, PDF-Seiten 335–337).
- **Ergebnisse einordnen.** Vergleiche die Regression mit den beiden Baselines. Berichte die Testgruppen mit und ohne bekannten Steam-Saisontermin und prüfe zusätzlich nicht überlappende 30-Tage-Fenster.

Im historischen Testblock mit 12.364 Fenstern erreichte das Grundmodell einen Brier Score von **0,2355**, einen Log Loss von **0,6747**, eine Average Precision von **0,7566** und eine ROC-AUC von **0,6848**. Bei 50 % beträgt der F1-Score **0,6593**. Die saisonabhängige Baseline erreichte beim Brier Score 0,2366 und beim Log Loss 0,6661. In Fenstern ohne bekannten Saisontermin lag der Log Loss des Grundmodells bei 0,6075 gegenüber 0,6929 für die saisonabhängige Baseline. In Fenstern mit bekanntem Saisontermin lag er bei 0,7770 gegenüber 0,6252. Der bereits wiederholt ausgewertete Testblock liefert einen historischen Modellvergleich. Für eine unabhängige Abschlussbewertung braucht es spätere, bisher ungenutzte Preisdaten.

**Sensitivität der Zeitzuordnung.** Die ursprünglichen Läufe mit dem umfangreichen Modell ergaben bei einem Versatz um −1 beziehungsweise +1 Kalendertag Brier Scores von 0,2057 und 0,2119. Die Prüfung wurde für das Grundmodell mit derselben UTC-Annahme wiederholt:

| Versatz | Testfenster | Anteil mit neuem Rabatt | Brier Score | Log Loss |
| --- | ---: | ---: | ---: | ---: |
| −1 Tag | 12.351 | 64,6 % | 0,2255 | 0,6483 |
| 0 Tage | 12.364 | 59,6 % | 0,2355 | 0,6747 |
| +1 Tag | 12.373 | 61,1 % | 0,2291 | 0,6560 |

Der Versatz ändert die Zuordnung von Preisänderungen zu Kalendertagen und damit die Zusammensetzung und Labels der Testfenster. Der Standardlauf verwendet 0 Tage. Die Sensitivitätsläufe sind über `--date-shift` wiederholbar.

## 6. Bereitstellung (Deployment)

- **Lokaler Ablauf.** Datenprüfung, Training und Prognose lassen sich mit der CLI reproduzieren. Der Modellstand enthält Datenprüfsummen, Konfiguration, Splitgrenzen und Auswertungskennzahlen.
- **CSV-Export.** Die Datei enthält `app_id`, `name`, `as_of_date`, den Abdeckungsstatus und die getrennten Prognosen `discount_probability_30d` und `expected_discount_if_sale_pct`. Prüfe Wahrscheinlichkeiten auf `[0, 1]` und Rabatthöhen auf `[0, 100]`. Gleiche einen historischen Prognosestichtag stichprobenartig mit beiden Backtests ab.
- **Aktueller Preisstand.** `predict --latest` verwendet je Spiel den letzten beobachteten Preis, inklusive des letzten Beobachtungstags. Der Export enthält das tatsächliche Datum, die Basis `latest_observation` und die Grenzen des 30-Tage-Fensters. Der gemeinsame Stichtag mit `--as-of`, Training und Backtest verwenden vollständig abgedeckte Tage.
- **Aktualisierung.** Neue SteamDB-Preisexporte und belegte Sale-Ankündigungen kommen in die entsprechenden Quelldateien. Prüfe bei neuen Datenständen die Abdeckung, den Anteil fehlender Prognosen und nach Ablauf des Prognosefensters die Vorhersagefehler.

Im früheren Kalenderexperiment stieg die mittlere Wahrscheinlichkeit von 91,9 % auf 96,7 %, als bei gleichem Stichtag das Wintersale-Signal ausgeblendet wurde. Die Verschiebung auf den 5. Januar bis 3. Februar 2027 ergab 94,5 %. Das Grundmodell schätzte für dieses Januarfenster 71,7 %, gegenüber 86,7 % am beobachteten Preisstand. Für die aktuelle Auswertung wurde das Fenster vom **26. März bis 24. April 2027** gewählt. Die Simulation hält Preisstand und Rabatthistorie fest. Der Modellwert von **20,5 %** im Mittel für 125 Spiele zeigt den Einfluss des gelernten Jahresmusters unter dieser Annahme.

Der Abgleich am 14.10.2024 ergab für alle 119 auswertbaren Spiele am Stichtag dieselben Wahrscheinlichkeiten im Prognoselauf und im Backtest.

## Prüfungsleistung und Abgabe

Die folgenden Vorgaben stammen aus `Anforderungen_Gruppenpraesentation_v22579.pdf`, PDF-Seiten 1–2. `RoterFaden.pdf` dient als methodische Referenz für die Umsetzung.

- **Gruppenpräsentation:** ca. fünf Personen, 20 Minuten. Bei mehr als zwei Minuten Überziehung gibt es Punktabzug. Ab fünf Minuten Überziehung wird die Präsentation beendet. Die üblichen Präsentationsregeln der BA gelten.
- **Schriftliche Ausarbeitung:** 3–4 Seiten Textanteil. Zeige einen vollständig durchlaufenen CRISP-DM-Zyklus und belege Aussagen an geeigneten Stellen mit Zitaten. Beantworte Projektziel und Mehrwert, Datengrundlage und Aufbereitung, verwendete ML-Algorithmen, Tuning und Bewertung sowie Probleme und Herausforderungen. Nutze die Ergebnisse der sechs Phasen als Material für die Ausarbeitung.
- **Anhang:** ausgefüllter Machine Learning Canvas und der Foliensatz mit einer Folie pro Seite im Querformat. Der Textumfang bezieht sich auf die Ausarbeitung ohne Canvas.
- **Abgabe:** Ergebnisse über Trainex einreichen. Zusätzlich eine Sammelmail an die im Anforderungsblatt angegebene Adresse senden. Sie enthält die Namen der Gruppenmitglieder, eine Themenbeschreibung in einem Satz, den GitHub-Link zum Code und die Ausarbeitung inklusive Canvas und Foliensatz.
- **Frist und Repository:** Die Sammelmail ist spätestens am **09.12.2026 um 23:59 Uhr** fällig. Für die Bewertung zählt der Stand auf dem GitHub-Branch `main` zur Frist. Verspätete Abgaben und spätere Commits werden laut Blatt nicht berücksichtigt.
