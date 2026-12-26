# KI für erneuerbare Energien: Portfolio (deutsche Kurzfassung)

Drei Projekte zu deutschen Strommärkten: **Optimierung von Batteriefahrplänen** (LP und MILP, rollierende MPC), **probabilistische Prognose** mit einem validierten LightGBM-Quantilmodell und die **Marktregeln**, die die Preise bestimmen (EEG, §41a EnWG, reBAP, aFRR). Jedes Ergebnis stammt aus einer committeten Tabelle und wird von einem Test geprüft.

Die ausführliche Fassung steht im [englischen README](README.md); dort stehen auch Daten, Annahmen und Grenzen jedes Projekts.

## Die drei Projekte

**[01 · PV und Heimspeicher, Regelung im Viertelstundentakt](projects/01-prosumer-pv-bess-mpc-rl/).**
Eine rollierende MPC, die nur nutzt, was ein Heimspeichersystem zum Entscheidungszeitpunkt weiß, erreicht **89,4 %** des Gewinns, den perfekte Vorausschau gegenüber einer Regelstrategie erzielen würde. Gemessen an einem realen Haushalt über 20,5 Monate außerhalb der Trainingsdaten, mit dynamischem Stromtarif nach §41a EnWG. Ein Reinforcement-Learning-Agent (SAC) wird daran gemessen. Das Projekt erweitert meine Masterarbeit und reproduziert deren veröffentlichte Ergebnisse auf den Cent.

**[02 · Wind, PV und Batterie hinter einem Netzanschluss](projects/02-utility-hybrid-plant-dispatch/).**
Day-Ahead-Fahrplan unter der Regel für negative Preise (§51 EEG) je Anlagenjahrgang, dazu aFRR-Kapazität der Batterie, bewertet mit den echten Ausschreibungsergebnissen von regelleistung.net. Plant die rollierende MPC mit einer Day-Ahead-Preisprognose, die schon zum Gebotsschluss der Auktion vorliegt, erreicht sie je nach Prognosemodell **19,5 bis 34,3 %** (Januar 2025) und **64,0 bis 71,0 %** (Juli 2025) des Gewinns bei perfekter Vorausschau. Mit synthetischen Preisprognosen sind es im Mittel 94,4 % und 95,3 %: Der größte Teil des Werts geht also bei der Preisprognose verloren. Die Wind- und PV-Prognosen sind in beiden Fällen synthetisch.

**[03 · Von der Prognose zum Gebot](projects/03-probabilistic-forecast-to-bid/).**
Eine LightGBM-Quantilprognose der Wind- und PV-Einspeisung, einmal auf einem vorher eingefrorenen Testfenster 2026 ausgewertet, erreicht am Day-Ahead-Zeitpunkt einen Pinball-Verlust von **2,41 MW** gegenüber 7,29 MW der Klimatologie. Abgerechnet wird zu echten Intraday- und reBAP-Preisen. Die veröffentlichte Prognose der Übertragungsnetzbetreiber ist noch besser (1,56 MW); das Projekt misst, warum eine bessere Prognose nicht immer mehr Geld bringt.

## Was das Portfolio zeigt

- Optimierungsmodelle formulieren, gegen eine Obergrenze mit perfekter Information testen und auf echten deutschen Marktdaten rechnen
- Prognosen mit einem sauberen Validierungsprotokoll: Trainings-, Validierungs- und Testfenster, Einstellungen vor dem Test eingefroren
- Regulierung als Nebenbedingungen: dynamische Tarife, EEG-Marktprämie und negative Preise, Ausgleichsenergie, Regelleistung
- Ergebnisse, die jeder nachrechnen kann: über 500 Tests, CI auf GitHub Actions

Werkzeuge: Python, PuLP mit CBC, LightGBM, Gymnasium und Stable-Baselines3, pandas, pytest.

## Ausprobieren

```bash
git clone https://github.com/muratkus01/Portfolio.git
cd Portfolio
pip install -e projects/01-prosumer-pv-bess-mpc-rl -e projects/02-utility-hybrid-plant-dispatch -e projects/03-probabilistic-forecast-to-bid
pytest -q
```

Interaktives Schaufenster: [muratkus01.github.io/Portfolio/showcase.html](https://muratkus01.github.io/Portfolio/showcase.html)

**Autor:** Murat Kuş · M.Sc. Sustainable Energy Systems (FH Oberösterreich) · B.Sc. Künstliche Intelligenz (JKU Linz, Abschluss 2027)
