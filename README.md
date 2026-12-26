# Verteilungsverschiebung: Wo der Lerner hinkommt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-verteilungsverschiebung-demo.streamlit.app/)**

Zweites Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Vorgänger ist „Verhaltensklonen: Nachahmen aus Beispielen“ (Regret und Pfadtrefferquote einer aus Demonstrationen gelernten Regel), Nachfolger ist DAgger (die Verschiebung beheben).
Das Vehikel ist dasselbe **Lagerroboter-Labyrinth** mit demselben Experten (Value Iteration) und denselben drei Lernern (Tabelle, 1-NN, flacher Baum). Die Demo fragt, **wo der Lerner
sich aufhält** und **was das kostet**: Sie zeigt die erwarteten Besuche von Experte und Lerner auf zwei Karten, misst die Fehlerrate je Schritt unter beiden Verteilungen und rechnet in zwei
kleinen Welten exakt, wann ein Fehler teuer wird: in einer **Kette** mit unumkehrbarem Fehler und in einem **Gang mit Stichgängen** (Sackgasse gegen Einbahn).

## Warum dieses Problem

Wer eine Regel aus Vorführungen eines Experten lernt, wird an den Feldern gemessen, die der **Lerner selbst besucht**, nicht an denen, auf denen der Experte war. Macht der Lerner einen Fehler, kann er an Orte geraten,
die der Experte nie zeigte, oder auf dem Weg des Experten hängen bleiben; seine Fehlerrate je Schritt ist unter seiner eigenen Verteilung oft höher als unter der des Experten: in den 40 festen Labyrinthen (10 × 10, ein Lauf) bei 5, 10 und 20 % Rutschen in 39 oder 40, ohne Rutschen in 0 (Tabelle, 1-NN), 14 (Baum Tiefe 5) bzw. 32 (Baum Tiefe 3), dort nie niedriger.
Ohne Rutschen verlässt ein Baum-Lerner den Weg des Experten meist gar nicht: Von den Labyrinthen, in denen seine Fehlerrate unter der eigenen Verteilung höher ist, bleibt er bei Tiefe 3 in 24 von 32 und bei Tiefe 5 in 13 von 14 auf Feldern dieses Wegs. Im Standardfall der App (Baum Tiefe 3, ein Lauf, ohne Rutschen, Zufalls-Seed 1) ist ein Schritt von 18 auf dem Weg des Experten falsch
(5,6 %), unter der eigenen Verteilung des Lerners sind es 98,8 %: Er kommt innerhalb des Horizonts von 80 Schritten nie ans Ziel (der Experte braucht 18), weil er ab dem zweiten Feld seines Wegs nicht mehr weiterkommt (79 der 80 Schritte dort), Regret 72,00 (ein Einzelfall, Seed 1). Die Kernbotschaft: **Wie viel das kostet, hängt davon ab, ob ein Fehler wieder gutzumachen ist.**
Die Schranke *T*² · ε von Ross und Bagnell (2010) ist ein Worst-Case-Satz; die Demo zeigt, wann er greift und wann nicht, und behauptet nirgends „Fehler wachsen quadratisch“.

## Modell

* **Labyrinth, Experte, Lerner, Rückgabe, Regret:** wie in „Verhaltensklonen“ (Raster 6 bis 12, jedes Feld mit der Wahrscheinlichkeit 10 bis 35 % (Standard 22 %) ein Regal, der tatsächliche Anteil schwankt also von Labyrinth zu Labyrinth;
  Rutschen 0 bis 20 %; Belohnung −1 je Schritt, +9 beim Betreten der Packstation; Horizont *T* = 4 · (Zeilenzahl + Spaltenzahl) = 8 · Kantenlänge). Die Module `labyrinth.py`, `experte.py`, `lerner.py` und `bewertung.py` sind Kopien der gemeinsamen Vehikel-Module.
* **Besuchsverteilung:** Die erwartete Zahl der Besuche je Feld in *T* Schritten, ohne die Packstation, aus fortgeschriebenen Zustandsverteilungen (nichts davon ist gewürfelt).
* **Fehlerrate je Schritt vor dem Ziel:** Anteil der Schritte vor dem Ziel, in denen die gelernte Regel eine andere Richtung wählt als der Experte, **einmal gewichtet mit den Besuchen des Experten, einmal mit den eigenen des Lerners**.
  Der **Faktor** ist die zweite durch die erste Rate; ist die erste 0, ist er nicht definiert und die App sagt das.
* **Kette** (`kette.py`): zwei Zustände, *auf Kurs* (Kosten 0) und *Falle* (Kosten 1 je Zeitpunkt, absorbierend); in jedem Schritt auf Kurs fällt der Lerner mit der Wahrscheinlichkeit ε in die Falle, der Experte nie. Der Regret ist
  *T* − (1 − (1 − ε)^*T*) / ε. Die Kosten liegen in [0, 1], ε ist die Fehlerrate unter der Verteilung des Experten: die Voraussetzungen von Theorem 2.1 in Ross et al. (2011).
* **Gang mit Stichgängen** (`gang.py`): ein Hauptgang (Start links, Ziel rechts) mit Stichgängen der Tiefe 6 alle 4 Felder, Rutschen 5 %, Horizont *T* = 6 · Länge. In der **Sackgasse** kommt man aus einem Stichgang zurück, in der **Einbahn** nicht
  (jeder Schritt dort kostet −1 bis zum Horizont). Der Lerner ist der Experte mit einer Fehlerrate ε in jedem Feld (je ε/3 auf die drei anderen Richtungen).
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Besuche und Raten, exakt** (`bewertung.py`, `vvs_evaluation.py`): Zustandsverteilungen *d*₀ = Start, *d*₍ₜ₊₁₎ = *d*ₜ · *P*_π; Zufällig sind nur Labyrinth und Demonstrationen (Zufallsquelle SplitMix64, `vvs_rng.py`).
* **Schranke von Ross et al. (2011), Theorem 2.2:** Regret ≤ *u* · *T* · ε mit ε unter der **eigenen** Verteilung des Lerners und *u*, dem größten Verlust an Rest-Ertrag durch eine einzige Abweichung vom Experten (über den Horizont gerechnet).
  Die Tabelle der App zeigt sie für vier Lerner im selben Labyrinth; sie begrenzt den Regret, sie sagt ihn nicht voraus. Die Worst-Case-Schranke *T*² · ε (Theorem 2.1) steht nur bei der Kette, denn das Labyrinth hat Kosten außerhalb [0, 1].
  Die Theoremnummern sind die der Druckfassung (AISTATS 2011, PMLR 15, S. 627–635).
* **Experiment:** über 40 feste Labyrinthe (Zufalls-Seeds 100000 bis 100039) mit den Einstellungen der Seitenleiste; die Zählung nennt Lerner, Läufe, Rutschen und die Zahl der Labyrinthe. Der Faktor ist das Verhältnis der Mittel der beiden Raten (nicht das Mittel der Verhältnisse), weil die Rate des Experten oft genau 0 ist; die Raten selbst werden über die Labyrinthe ungewichtet gemittelt.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), ein Lauf des Experten, Mittel der Raten über die Labyrinthe. „Weitere Mengen“ sind je 40 Labyrinthe mit den Seeds 200000 bis 200039 und 300000 bis 300039.
Alle Zahlen stammen aus `tests/test_claims.py` bzw. den Literatur-Tests.

| Frage | Befund | Test |
|---|---|---|
| Standardfall der App (Baum Tiefe 3, ein Lauf, ohne Rutschen, Seed 1) | Fehlerrate 5,6 % unter der Verteilung des Experten (1 falscher von 18 Schritten), 98,8 % unter der eigenen: das 17,8-Fache. Schritte vor dem Ziel 18,0 gegen 80,0, Regret 72,00. | `test_standardfall_ein_fehler_auf_dem_pfad_macht_aus_5_6_prozent_98_8_prozent` |
| Ohne Rutschen: Tabelle und 1-NN? | Keine Verschiebung: Fehlerrate 0,0 % unter beiden Verteilungen in allen 40 Labyrinthen, 18,2 Schritte vor dem Ziel im Mittel. | `test_ohne_rutschen_tabelle_und_1nn_haben_keine_verschiebung_baeume_schon` |
| Ohne Rutschen: flacher Baum? | Tiefe 3: 9,0 % gegen 71,0 %, das 7,9-Fache, Schritte vor dem Ziel 18,2 gegen 66,0; Tiefe 5: 2,3 % gegen 28,6 %, das 12,4-Fache, 18,2 gegen 38,2. In den weiteren Mengen: Faktor Tiefe 3 6,8 und 8,2, Tiefe 5 10,0 und 8,8. | `test_ohne_rutschen_tabelle_und_1nn_haben_keine_verschiebung_baeume_schon`, `test_ohne_rutschen_faktor_in_den_weiteren_mengen` |
| Mit Rutschen (10 %), ein Lauf? | Fehlerrate Experte gegen eigene: Tabelle 9,7 % gegen 24,9 % (das 2,6-Fache), 1-NN 5,5 % gegen 36,8 % (6,7), Baum Tiefe 3 17,8 % gegen 72,0 % (4,1), Baum Tiefe 5 7,9 % gegen 41,0 % (5,2); Schritte vor dem Ziel des Experten 20,4. In den weiteren Mengen: Tabelle 2,2 und 2,3, 1-NN 5,0 und 7,5, Tiefe 3 3,9 und 4,8, Tiefe 5 4,3 und 5,7. | `test_mit_rutschen_alle_vier_lerner`, `test_mit_rutschen_faktor_in_den_weiteren_mengen` |
| Mit Rutschen: mehr Läufe, mehr Felder? | Mit 10 % Rutschen kennt der Lerner nach einem Lauf im Mittel 18,7 verschiedene Felder, nach 11 Läufen knapp 31, von im Mittel 77,7 erreichbaren. Der Regret der Tabelle sinkt dabei im Mittel von 11,2 auf 2,3, die Fehlerrate unter der eigenen Verteilung von 24,9 % auf 7,8 %, der Faktor bleibt (2,6 gegen 3,3). | `test_mit_rutschen_mehr_laeufe_zeigen_mehr_verschiedene_felder` |
| Kette, ε = 1 %: wächst der Regret quadratisch? | Regret geteilt durch ε · *T*²: 0,448 bei *T* = 20 (Regret 1,79), 0,431 bei 40, 0,387 bei 80, 0,313 bei 160 (Regret 80,03). | `test_kette_regret_und_regret_je_eps_t2` |
| Kette, ε = 5 %? | Regret geteilt durch ε · *T*²: 0,395 bei *T* = 10, 0,358 bei 20, 0,189 bei 80 (Regret 60,33), 0,109 bei 160 (Regret 140,01). Das Quadrat trägt nur, solange ε · *T* unter etwa 1 liegt. | `test_kette_regret_und_regret_je_eps_t2` |
| Lange Kette (Preset, ε = 4 %, *T* = 200)? | Regret 175,01 gegen die Schranke *T*² · ε = 1600,00; Regret geteilt durch ε · *T*² 0,109. | `test_kette_regret_und_regret_je_eps_t2`, `test_kette_schranke_der_lange_kette` |
| Gang, Sackgasse: Fehler in jedem Feld? | Regret geteilt durch ε · *T* bei ε = 1 %: 0,208 bei *T* = 48 bis 0,250 bei *T* = 480 (Regret 0,100 bis 1,199); bei ε = 3 % 0,214 bis 0,257. *u* = 10,45 in jedem Gang, *u* / *T* sinkt von 0,22 auf 0,02. | `test_gang_sackgasse_regret_je_eps_t_bleibt_bei_etwa_einem_viertel` |
| Gang, Einbahn: Fehler in jedem Feld? | Regret geteilt durch ε · *T* bei ε = 1 %: 0,540 bei *T* = 48 bis 3,419 bei *T* = 480 (Regret 0,259 bis 16,413); bei ε = 3 % 0,551 bis 3,268. *u* wächst von 50,8 auf 450,4, *u* / *T* bleibt zwischen 1,06 und 0,94. | `test_gang_einbahn_regret_je_eps_t_waechst_mit_t` |
| Gelernte Lerner in der Sackgasse (Länge 20, *T* = 120, 3 Läufe)? | Fehlerrate Experte gegen eigene: Tabelle 0,4 % gegen 6,4 % (das 17,1-Fache, Regret 1,79), 1-NN 0,5 % gegen 20,9 % (41,6, Regret 5,16), Baum Tiefe 5 0,4 % gegen 15,2 % (40,9, Regret 3,81); der Experte erzielt −10,11. Zeit im Stichgang 1,6 %, 4,4 %, 3,3 %. Große Verschiebung, mäßige Kosten: Der Lerner verbringt nur einen kleinen Teil der Zeit im Stichgang (er gerät nur durch Rutschen hinein), der Experte erzielt −10,11. | `test_gelernte_lerner_in_der_sackgasse_grosse_verschiebung_kleiner_regret` |
| Halten die Schranken? | Theorem 2.1: Regret ≤ *T*² · ε in der Kette für ein Gitter aus ε und *T*; Theorem 2.2: Regret ≤ *u* · *T* · ε in 320 von 320 Fällen im Labyrinth (davon 204 mit Regret > 0, in den übrigen sind Regret und ε exakt 0) (40 Labyrinthe × Rutschen 0 und 10 % × Tabelle, 1-NN, Baum Tiefe 3 und 5) und in 40 von 40 Seeds je gelerntem Lerner im Gang. | `test_theorem_2_1_in_der_kette_und_die_schaerfere_form`, `test_theorem_2_2_im_labyrinth_in_320_faellen`, `test_theorem_2_2_im_gang_fuer_gelernte_lerner_in_jedem_der_40_seeds` |

## Ehrliche Grenzen

* **Ein Labyrinthtyp, ein Gangtyp, ein Experte, drei Lerner.** Die Zahlen gelten für 10 × 10, 22 % Regale bzw. den Gang mit Stichgängen der Tiefe 6 und die genannten Zufalls-Seeds; die Faktoren schwanken zwischen den drei Mengen
  (Baum Tiefe 3 ohne Rutschen: 6,8 bis 8,2, Tiefe 5: 8,8 bis 12,4). Sie zeigen eine Größenordnung, keine feste Rate. Signifikanztests gibt es nicht.
* **Die Verschiebung ist gemessen, nicht hergeleitet.** Dass die Fehlerrate unter der eigenen Verteilung höher liegt, ist an diesen Labyrinthen gemessen; in einem Teil der Labyrinthe ohne Rutschen ist sie es nicht (Baum Tiefe 3: in 32 von 40, Tiefe 5: in 14 von 40 höher).
* **Der Faktor ist bei Fehlerrate 0 des Experten nicht definiert** (Tabelle und 1-NN ohne Rutschen, in 8 bzw. 26 von 40 Labyrinthen auch bei den Bäumen Tiefe 3 und 5); die App zeigt dann „–“ bzw. sagt es im Verdikt.
* **Die Kette ist stilisiert.** Sie zeigt, wann das Quadrat in *T* auftritt (ε · *T* unter etwa 1), nicht dass reale Lerner so scheitern. Ross et al. (2011) nennen die Schranke *T*² · ε scharf und verweisen auf Beispiele von Kääriäinen (2006, Sequenzvorhersage) und von Ross und Bagnell (2010); die Demo rechnet diese Beispiele nicht nach, sondern zeigt ihre Kette, in der der Regret höchstens ε · *T* (*T* − 1) / 2 ist.
* **Der Gang mit Stichgängen** zeigt Sackgasse und Einbahn nur für den Experten mit gleichmäßiger Fehlerrate und für gelernte Lerner nur in der Sackgasse; ein anderer Gangaufbau kann anders ausfallen.
* **Der Experte ist das Ziel**, nicht das Optimum für genau *T* Schritte (er rechnet mit γ = 0,99), wie in „Verhaltensklonen“.
* **Die Schranke *u* · *T* · ε** ist hier gemessen locker (Standardfall: 869 gegen einen Regret von 72); die Prüfung zeigt, dass sie hält, nicht wie dicht. Theorem 2.2 ist bei Ross et al. für Kosten in [0, 1] formuliert; hier ist *u* der Verlust an Rest-Ertrag, und ihr Beweis (eine Teleskopsumme über die Zeitschritte) benutzt die Beschränkung nicht.
* **Zufallsquelle SplitMix64** (eigene Implementierung statt `random` oder numpy-Zufall): ausgelegt darauf, dass ein Zufalls-Seed auf Windows und Linux dieselben Labyrinthe und Demonstrationen liefert.

## Verifikation

Die Suite hat 280 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): Kette *T* = 3, ε = 0,1 (Regret 0,29, Schranke 0,9), Gang aus vier Feldern (Fehlerrate 1/3 gegen 1/2, Schritte 3 gegen 4, Regret 11, *u* = 11), Aufbau des Gangs (Zahl der Zustände, Rückweg in der Sackgasse, kein Rückweg in der Einbahn).
* **Orakel** (`tests/test_oracle_verteilungsverschiebung.py`): Kette: Formel gegen Verteilungsfortschreibung gegen Aufzählung aller 2^*T* Folgen gegen Monte Carlo (Toleranz aus dem Standardfehler); Besuche gegen Pfadaufzählung im Mini-Labyrinth und im Gang;
  Fehlerraten und Schritte gegen eine Simulation mit Rutschen; Regret gegen eine Rückwärtsrechnung; Experte im Gang gegen Policy Iteration.
* **Literatur** (`tests/test_literatur_imitation.py`): Theorem 2.1 in der Kette, Theorem 2.2 im Labyrinth (320 Fälle) und im Gang.
* **Eigenschaften** (`tests/test_eigenschaften_verteilungsverschiebung.py`), **Randfälle** (`tests/test_edge_cases.py`, alle Ecken des Labyrinth-Reglerraums), **Verdikte** (`tests/test_verdicts.py`), **Zahlen der README** (`tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jeder Lerner, beide Gänge, alle Minima und alle Maxima zugleich), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bewertung.py` | Rückgabe, Regret, Pfadtrefferquote, Fehlerraten, *u* (exakt aus Zustandsverteilungen) |
| `experte.py` | Value Iteration, Experte, Bellman-Residuum |
| `gang.py` | Gang mit Stichgängen (Sackgasse, Einbahn) |
| `kette.py` | Kette mit unumkehrbarem Fehler: Formel, Fortschreibung, Aufzählung, Stichprobe, Schranke |
| `labyrinth.py` | Labyrinth, Übergangsmodell, Läufe |
| `lerner.py` | Tabelle, 1-NN, flacher Gini-Baum |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `vvs_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `vvs_evaluation.py` | Verschiebung, Messreihen über feste Labyrinthe, Kette, Gang, Verdikte |
| `vvs_layout.py` | Fester Kopf (Stylesheet) |
| `vvs_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `vvs_rng.py` | Zufallsquelle SplitMix64 |
| `vvs_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tests/` | Handrechnung, Orakel, Literatur, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **DAgger und das Beheben der Verschiebung** sind Aufgabe des Nachfolgers; hier steht nur die Messung und die Erklärung, wann sie etwas kostet.
* **Der Abstand der Besuchsverteilungen (Gesamtvariation)** als Kennzahl: Die Karten zeigen den Unterschied, die Kernzahl ist die Fehlerrate je Schritt vor dem Ziel.
* **Kovariatenverschiebung in Statistik und maschinellem Lernen:** verwandt, aber dort ist die Verschiebung vorgegeben; hier erzeugt der Lerner sie selbst.
* **Neuronale Netze, kontinuierliche Zustände, Bilder:** Die Lerner sind bewusst klein.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
