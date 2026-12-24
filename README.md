# Welches Verfahren wann? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-stetige-aktionen-verfahrenswahl-demo.streamlit.app/)**

Demo der Konzepte-Reihe zu stetigen Aktionen für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe fragt, was sich ändert, wenn die Aktion eine Zahl ist (etwa eine
Beschleunigung). Diese Demo stellt vier Lernverfahren der Reihe nebeneinander, in sieben Lagen: **Modell schätzen, dann rechnen** (Demo „Modell schätzen, dann rechnen“), **Kritiker** („Ein Kritiker liefert die
Richtung“), **Gradient** (REINFORCE, „Die Zahl direkt lernen“) und **Zufallssuche** („Reicht Probieren?“).

## Die Frage

Wie viele Schritte in der Umgebung braucht jedes Verfahren, bis 90 % seiner Läufe höchstens 10 % über der besten Regel der Lage liegen (mit Stellgrenze oder Sättigung: über der besten gefundenen Regel)? Und ändert die Lage, welches vorn ist?

**Antwort aus den Messungen.** Es gibt kein Verfahren, das in jeder Lage das Ziel erreicht. In den sechs Lagen ohne Stellgrenze erreichte das Modell es mit den wenigsten Schritten, auch beim sättigenden
Antrieb, den es falsch annimmt. Ohne Stellgrenze ändert die Lage den zweiten Platz: Der Kritiker liegt bei stabilem Start und linearer Strecke deutlich vor dem Gradienten. Beim Start mit K = 0 und beim
sättigenden Antrieb liegt er dahinter. An der engen Stellgrenze |u| ≤ 0,2 hält mit den je Schrittzahl gewählten Einstellungen keines der Verfahren das Ziel dauerhaft; der Gradient kommt knapp heran.

## Modell

- **Strecke:** ein Wagen (Ort und Geschwindigkeit, Beschleunigung als Stellgröße, Störung s = 0,2, Kosten x² + u²), bei zwei und vier Wagen getrennte Wagen mit 8 und 32 Gewichten.
- **Regel:** u = −Kx. Startregel 0,6-mal die beste Regel der linearen Strecke ohne Grenze (stabil), außer in der Lage K = 0.
- **Maß:** J/J\* = mittlere Kosten je Schritt der gelernten Regel ohne Erkundungsrauschen, geteilt durch die der besten Regel der Lage. Ohne Grenze und Sättigung wird J exakt berechnet. Mit Grenze oder
  Sättigung wird J simuliert (Zufalls-Seed 9001, 4 000 Läufe zu 600 Schritten, erste 100 nicht gezählt), mit denselben Würfen wie der Vergleichswert J\*.
- **J\* bei der Grenze:** die beste gefundene Gitterregel (0,8244). **J\* bei Sättigung:** die beste gefundene lineare Regel (0,1979).
- **Zählregel:** Ein Lauf zählt als weggelaufen, wenn seine Regel nicht schätzbar ist, wenn sie (ohne Grenze und Sättigung) instabil ist oder wenn (mit Grenze oder Sättigung) J/J\* über 100 liegt. Er geht als
  unendlich in Median, q90 und Anteil ein. Unter der Stellgrenze wird die lineare Stabilität nicht geprüft: 143 der 2 240 dort auf Seed 1000 gemessenen Regeln wären ohne Grenze instabil; 68 davon zählen mit
  ihren simulierten Kosten, 75 als weggelaufen (Messung dieser README, nicht im Test).
- **Die sieben Lagen** (jede weicht in einem Punkt vom Grundfall ab): Grundfall; 2 Wagen; 4 Wagen; Start mit K = 0 (instabil); Stellgrenze 0,2; sättigender Antrieb (die Stellgröße wirkt als u / √(1 + u²),
  gezählt wird die befohlene); große Störung s = 1.

## Methodik

- **Schrittzahlen:** 8, 16, 32, 64, 128, 256, 512, 1 000, 2 000, 4 000, 8 000, 16 000, 32 000, 64 000 je Lauf. Die Kosten während des Lernens sind nicht gezählt.
- **Abstimmung:** Je Lage, Verfahren und Schrittzahl wird die Einstellung auf dem Zufalls-Seed 500 mit 16 Läufen gewählt: zuerst höchstens 20 % weggelaufen, dann kleinster Median, dann kleinstes q90. Beim
  Kritiker (beide Fassungen) wird nur bis 16 000 Schritte abgestimmt; darüber gilt die bei 16 000 gewählte Einstellung.
- **Messung:** 32 Läufe je Zufalls-Seed 1000, 2000 und 3000. Gezeigt wird Seed 1000; wo die Schwelle auf den anderen Seeds anders liegt, steht sie in Klammern.
- **Schwelle:** die kleinste Schrittzahl, ab der q90 von J/J\* bei allen größeren Schrittzahlen höchstens 1,10 ist.
- **Gitter:** Modell: Erkundung σ aus {0,1; 0,3; 1; 2}, Versuchslänge 10, 20, 50. Kritiker: σ aus {0,1; 0,3; 1; 2}, neue Regel alle 10, 50, 200 Schritte (4 Wagen: 20, 100, 500), Versuchslänge 10, 50.
  Gekappter Kritiker (Stellgrenze): dieselben σ, Versuche nur zu 50, neue Regel alle 200, 1 000, 4 000 Schritte, bis 4 000 Schritte zusätzlich alle 10, 20, 50.
  Gradient: σ aus {0,1; 0,3; 1}, normierter oder natürlicher Schritt mit je drei Längen (natürlich gekappt bei 0,1), Basislinie quadratisch oder je Zeit (4 Wagen: nur je Zeit), Episoden zu 10, 20, 50,
  4 Episoden je Verbesserung. Zufallssuche: fünf Schrittweiten, drei Versuchsgrößen, (Richtungen, beste) aus {(2, 2), (8, 4), (32, 16)}, Versuche zu 10, 20, 50.
- **Zufall:** SplitMix64. Die Messungen liegen vorgerechnet in `sav_daten.json` (`python tools/sav_erzeugen.py`, Prüfen mit `--check`).
- **Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch normierte, natürliche oder gekappte Schritte gehen über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

## Befunde

### Schritte bis q90 ≤ 1,10

Zufalls-Seed 1000, in Klammern Seeds 2000 / 3000, wenn abweichend. „nie“ heißt: bei keinem Budget bis 64 000 Schritte dauerhaft am Ziel. „Kritiker gekappt“ gibt es nur unter der Stellgrenze: Er bewertet als nächste Aktion die abgeschnittene, der ungekappte die ganze.

| Lage | Modell | Kritiker | Gradient | Zufallssuche | Kritiker gekappt |
|---|---|---|---|---|---|
| Grundfall | höchstens 8 | 32 | 1 000 (1 000 / 2 000) | 4 000 (2 000 / 1 000) | – |
| 2 Wagen | 16 | 64 | 4 000 | 4 000 | – |
| 4 Wagen | 32 | 256 | 16 000 | 16 000 | – |
| Start K = 0 | höchstens 8 | nie | 4 000 (2 000 / 4 000) | 4 000 (2 000 / 4 000) | – |
| Grenze 0,2 | nie | nie | nie | nie | nie |
| Sättigung | 64 | nie (4 000 / 2 000) | 512 | 8 000 | – |
| Störung s = 1 | 16 | 128 (64 / 128) | 2 000 | 2 000 | – |

- **Grundfall, 2 und 4 Wagen:** Modell vor Kritiker vor Gradient. Auf Seed 1000 braucht der Kritiker rund ein Dreißigstel (Grundfall; auf Seed 3000 ein Sechzigstel) bis ein Sechzigstel (2 und 4 Wagen) der
  Schritte des Gradienten.
- **Start mit K = 0:** Das Modell braucht höchstens 8 Schritte, Gradient und Zufallssuche 4 000 (Seed 2000: 2 000). Der Kritiker erreicht das Ziel bis 64 000 Schritte nicht: Bei 256 bis 64 000 Schritten laufen auf Seed 1000 31 bis
  44 % seiner Läufe weg (alle drei Seeds: 25 bis 47 %), obwohl sein Median ab 1 000 Schritten höchstens 1,001 ist.
- **Sättigender Antrieb:** Modell ab 64, Gradient ab 512, Zufallssuche ab 8 000 Schritten. Der q90 des Kritikers liegt auf Seed 1000 von 2 000 bis 64 000 Schritten zwischen 1,085 und 1,121, auch bei
  64 000 noch über 1,10.
- **Große Störung:** Die Reihenfolge bleibt; Modell ab 16, Kritiker ab 128 (Seed 2000: 64), Gradient und Zufallssuche ab 2 000.

### Bei 1 000 Schritten (Median / q90 / Anteil weggelaufen, Seed 1000)

| Lage | Modell | Kritiker | Gradient | Zufallssuche | Kritiker gekappt |
|---|---|---|---|---|---|
| Grundfall | 1,000 / 1,000 / 0 % | 1,000 / 1,000 / 0 % | 1,022 / 1,097 / 0 % | 1,043 / 1,168 / 0 % | – |
| 2 Wagen | 1,000 / 1,000 / 0 % | 1,000 / 1,000 / 0 % | 1,143 / 1,248 / 0 % | 1,163 / 1,392 / 0 % | – |
| 4 Wagen | 1,000 / 1,000 / 0 % | 1,001 / 1,001 / 0 % | 1,399 / 1,444 / 0 % | 1,401 / 1,511 / 0 % | – |
| Start K = 0 | 1,000 / 1,000 / 0 % | 1,000 / weggelaufen / 38 % | 1,051 / 1,147 / 0 % | 1,117 / 1,742 / 0 % | – |
| Grenze 0,2 | 2,731 / 3,009 / 0 % | 2,711 / 29,9 / 3 % | 1,091 / 1,342 / 0 % | 1,691 / 11,9 / 0 % | 2,108 / weggelaufen / 22 % |
| Sättigung | 1,009 / 1,030 / 0 % | 1,039 / 1,077 / 0 % | 1,017 / 1,032 / 0 % | 1,057 / 1,113 / 0 % | – |
| Störung s = 1 | 1,000 / 1,001 / 0 % | 1,001 / 1,003 / 0 % | 1,035 / 1,128 / 0 % | 1,078 / 1,134 / 0 % | – |

### Bei 16 000 Schritten

| Lage | Modell | Kritiker | Gradient | Zufallssuche | Kritiker gekappt |
|---|---|---|---|---|---|
| Grundfall | 1,000 / 1,000 / 0 % | 1,000 / 1,000 / 0 % | 1,003 / 1,007 / 0 % | 1,002 / 1,005 / 0 % | – |
| 2 Wagen | 1,000 / 1,000 / 0 % | 1,000 / 1,000 / 0 % | 1,017 / 1,044 / 0 % | 1,008 / 1,015 / 0 % | – |
| 4 Wagen | 1,000 / 1,000 / 0 % | 1,000 / 1,000 / 0 % | 1,067 / 1,085 / 0 % | 1,045 / 1,060 / 0 % | – |
| Start K = 0 | 1,000 / 1,000 / 0 % | 1,000 / weggelaufen / 34 % | 1,004 / 1,008 / 0 % | 1,010 / 1,030 / 0 % | – |
| Grenze 0,2 | 2,742 / 2,840 / 0 % | 3,157 / 11,6 / 0 % | 1,034 / 1,143 / 0 % | 1,576 / 2,876 / 0 % | 1,464 / weggelaufen / 25 % |
| Sättigung | 1,012 / 1,015 / 0 % | 1,053 / 1,092 / 0 % | 1,004 / 1,013 / 0 % | 1,012 / 1,031 / 0 % | – |
| Störung s = 1 | 1,000 / 1,000 / 0 % | 1,000 / 1,000 / 0 % | 1,005 / 1,013 / 0 % | 1,006 / 1,016 / 0 % | – |

### Enge Stellgrenze

- Die Startregel liegt abgeschnitten bei J/J\* = 2,71.
- **Modell:** von 1 000 bis 64 000 Schritten ein Median von rund 2,7. Auch die Riccati-Regel der wahren Strecke liegt abgeschnitten bei 2,72: Die Regel aus der Riccati-Gleichung kennt die Grenze nicht.
- **Gradient:** liegt ab 512 Schritten im Median vorn (1,09 bei 1 000, 1,03 bei 16 000 Schritten). Sein q90 erreicht auf Seed 1000 bestenfalls 1,11 (32 000 Schritte); die für 64 000 gewählte Einstellung liegt
  bei 1,60. Dieser Sprung kommt von der Wahl, nicht vom längeren Lernen: Die für 32 000 gewählte Einstellung, bis 64 000 weitergeführt, hat q90 1,09.
- **Kritiker ungekappt:** q90 29,9 bei 1 000 Schritten, 11,6 bei 16 000 auf Seed 1000 (andere Seeds: 4,7 bis 17,5). **Kritiker gekappt:** ab 256 Schritten laufen auf Seed 1000 19 bis 31 % der Läufe weg
  (alle drei Seeds: 19 bis 47 %).

### Sättigung: Das Modell hängt an kleiner Erkundung

Das Modell kommt beim sättigenden Antrieb nur deshalb so früh an, weil die Abstimmung eine kleine Erkundung wählt (σ = 0,1 ab 32 Schritten; mit σ = 1 oder 2 erreicht es 1,10 bis 64 000 Schritte nicht).
Mit der in den Lagen ohne Grenze und Sättigung fast immer gewählten σ = 2 liegt sein Median bei 1 000 Schritten bei 2,87 (Versuche zu 10 Schritten) und 3,05 (zu 50 Schritten), Zufalls-Seed 1000. Bei großen Schrittzahlen bleibt außerdem ein kleiner Fehler: Median 1,012 bei 16 000 Schritten, der Gradient 1,004.

### Gradient gegen Zufallssuche

Auf dem Raster (Faktor 2) erreichen beide das Ziel bei 2 und 4 Wagen, beim Start mit K = 0 und bei großer Störung gleichzeitig. Im Grundfall ist es 1 000 gegen 4 000, auf Seed 3000 aber 2 000 gegen 1 000.
Bei Sättigung ist es 512 gegen 8 000; mit der Wahl nach q90 wäre es 1 000 gegen 2 000. Die Größe dieses Unterschieds hängt also an der Wahlregel.

### Hängt das Ergebnis an der Wahlregel?

Wird die Einstellung nach q90 statt nach dem Median gewählt, ändern sich diese Schwellen (Seed 1000), alle anderen nicht:

| Lage | Verfahren | Wahl nach Median | Wahl nach q90 |
|---|---|---|---|
| Grundfall | Zufallssuche | 4 000 | 2 000 |
| 4 Wagen | Kritiker | 256 | 512 |
| Start K = 0 | Gradient | 4 000 | 2 000 |
| Sättigung | Gradient | 512 | 1 000 |
| Sättigung | Zufallssuche | 8 000 | 2 000 |

## Korrekturen gegenüber dem Plan

- **„Wo die Form nicht stimmt, kippt die Reihenfolge“:** Beim sättigenden Antrieb bleibt das Modell vorn (ab 64 gegen 512 Schritte beim Gradienten). Es kippt der zweite Platz: der Kritiker fällt hinter den
  Gradienten.
- **„Das Würfelverfahren ist oft das, was übrig bleibt“:** Bei den Schritten bis 1,10 ist die Zufallssuche in keiner gemessenen Lage allein vorn. Unter der engen Grenze liegt der Gradient ab 512 Schritten
  im Median vorn, erreicht 1,10 aber nicht dauerhaft.
- **„Der Kritiker ist nach dem Modell der schnellste“:** nur bei stabilem Start und linearer Strecke. Beim Start mit K = 0 erreicht er das Ziel bis 64 000 Schritte nicht.
- **4 Wagen:** Der Kritiker erreicht hier 1,10 ab 256 Schritten; die Demo „Reicht Probieren?“ misst mit ihrem Gitter 1 000. Beide Zahlen gelten für ihr Gitter.
- **Abstimmgitter:** In den sechs Lagen ohne Sättigung wählt die Abstimmung beim Modell in 71 und beim ungekappten Kritiker in 56 von 84 Fällen (6 Lagen, 14 Schrittzahlen) die größte geprüfte Erkundung
  (σ = 2). Größere Werte sind nicht gemessen.

## Ehrliche Grenzen

- Alle Zahlen gelten für **diese Wagen** mit quadratischen Kosten, die genannten sieben Lagen und die genannten Gitter. Jede Lage weicht nur in einem Punkt vom Grundfall ab; Kombinationen (etwa Sättigung und
  Grenze) sind nicht gemessen.
- Die Einstellungen sind **je Lage und Schrittzahl** ausgesucht (Kritiker nur bis 16 000). Die Versuche dafür stehen in keiner Schrittzahl. Wer nur eine Einstellung hat, kann schlechter liegen; das ist nicht
  gemessen.
- Die Kosten **während des Lernens** sind nicht gezählt. Große Erkundung ist hier kostenlos, in einer echten Anlage nicht.
- Die Schrittzahlen liegen auf einem Raster (Faktor 2): feinere Unterschiede sieht man nicht.
- Zustände werden fehlerfrei gemessen. Verrauschte oder fehlende Messungen sind nicht untersucht.
- Außer der Stellgrenze ist eine einzige Abweichung von der linearen Form geprüft (Sättigung). Daraus folgt nichts für andere Nichtlinearitäten.

## Bewusst nicht enthalten

- **Stufen statt Zahl** und **Gitterregeln:** eigene Demos der Reihe; hier nur als Vergleichswert J\* unter der Grenze.
- **DDPG, TD3, SAC:** Sie bewerten wie der Kritiker Zustand und Aktion, ändern die Regel aber in kleinen Gradientenschritten, während sie hier direkt aus der Bewertung gesetzt wird. Sie brauchen neuronale
  Netze, Zielnetze und Speicher und werden hier nicht gebaut.
- **Weitere Verfahren** (natürlicher Gradient als eigenes Verfahren, Entropiebonus, Kreuzentropie, CMA-ES): eigene Demos.
- **Die Verfahrenswahl für diskrete Aktionen**, etwa mehrschrittige oder offline gelernte Verfahren: eigene Demos zu anderen Reihen.

## Literatur

- S. J. Bradtke: *Reinforcement Learning Applied to Linear Quadratic Regulation.* NeurIPS 5, 1992, S. 295–302 (vollständig gelesen). Die Konvergenz der Politikiteration mit Q-Funktion setzt dort einen
  stabilisierenden Start voraus; zum Befund beim Start mit K = 0 passt das.
- B. Recht: *A Tour of Reinforcement Learning: The View from Continuous Control.* 2019, arXiv 1806.09460 (in Teilen gelesen: Abschnitte 3.3, 4.2 und 5). Auf einem Doppelintegrator sind dort Modell und
  LSPI schon mit 10 Beobachtungen im Median praktisch so gut wie das Optimum, Zufallssuche und Politikgradient brauchen viel mehr. Die Aufgabe ist anders (andere Kosten und Störung).
- S. Tu, B. Recht: *The Gap Between Model-Based and Model-Free Methods on the Linear Quadratic Regulator.* 2019, arXiv 1812.03565 (in Teilen gelesen: Abschnitte 1 bis 3). Dort braucht das geschätzte
  Modell weniger Daten als REINFORCE, für besondere Aufgaben und asymptotisch.
- H. Mania, A. Guy, B. Recht: *Simple random search of static linear policies is competitive for reinforcement learning.* NeurIPS 2018, arXiv 1803.07055 (in Teilen gelesen: Abschnitte 1 bis 3 und 4.3).

## Tests

190 Tests in `tests/`.

- **Orakel:** Die Kennzahlen im Grundfall und bei zwei Wagen gegen die des gemeinsamen Messkerns; die schnelle Simulation für Grenze und Sättigung und J(K) gegen eine eigene Schleife in reinem Python; Lagen
  ohne Abweichung stimmen mit dem Kern überein; der gekappte Kritiker ohne Grenze gegen den ungekappten.
- **Kern:** Zufall, Formeln gegen Simulation, Läufe unabhängig voneinander, jedes Verfahren kommt an.
- **Zahlen:** Die Tabellen dieser README werden aus `sav_daten.json` gebildet und gegen den Text geprüft; ausgewählte Messpunkte werden neu gerechnet.
- **Oberfläche:** AppTest mit jedem Preset, jeder Lage, Permalink, Reglergrenzen, PDF erst auf Klick; die erwarteten Verdikte je Preset an den Verdiktfunktionen.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `sav_constants.py` | Messplan, Gitter, Lagen, Presets, Farben |
| `sav_rng.py`, `sav_welt.py`, `sav_verfahren.py` | Zufall (SplitMix64), Strecken und Kosten, die vier Verfahren |
| `sav_lagen.py`, `sav_saettigung.py`, `sav_gekappt.py`, `sav_sim.py` | die sieben Lagen, sättigender Antrieb, gekappter Kritiker, Simulation für Grenze und Sättigung |
| `sav_messung.py`, `sav_daten.py`, `sav_daten.json` | Abstimmung und Messung, vorgerechnete Ergebnisse |
| `sav_evaluation.py`, `sav_beispiel.py` | Verdikte und das live gerechnete Beispiel |
| `sav_visualization.py`, `sav_layout.py`, `sav_presets.py`, `sav_pdf_export.py`, `modul_frisch.py` | Bilder, fester Kopf, Permalink und Presets, PDF, Neuladen nach Updates |
| `sav_schnell.py` | dieselben Zahlen schneller, für die Messungen und das Beispiel der App |
| `tools/sav_erzeugen.py`, `tools/sav_tabellen.py` | Erzeugen der Messungen, Tabellen der README |
| `tests/` | Tests |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12806
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
