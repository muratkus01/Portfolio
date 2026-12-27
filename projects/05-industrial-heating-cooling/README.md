# Project 05 · Industrial Heating and Cooling: Loads and Machines First

> **Status: work packages 1 and 2 of 6, the measured loads and the models of the machines.** No operation is optimised yet and nothing here is a saving in euro. The plan is in [docs/12](../../docs/12-plan-projects-04-05.md).

**The question of the whole project.** How much does an industrial site save when heat pump, chillers, boilers and storage follow the electricity price and the weather instead of fixed setpoints? And how much of that survives forecast errors and faulty sensors? Before a controller can be trusted, the measurements it reads have to be. And the models of its machines have to fit real ones. These two parts are done.

**In short.** The data are one winter and one summer week of measured loads from a Norwegian dairy.

- **The published units are wrong, and the numbers themselves show it.** The record calls every flow a mass flow in kg/s. The glycol flow is in m³/h and the hot-water flow in kg/h.
- **The winter week looks like minute data but is not.** Its values lie on straight lines between points 15 minutes apart. Only the summer week has a new reading every minute.
- **A load calculated from the sensors cannot check those sensors.** A flow in the wrong unit falsifies 72 % of the energy and is never found that way. With a separate heat meter, 99 % of such faults lasting 24 hours are found.
- **One kelvin of sensor error is a lot.** The glycol warms up by only 1.7 to 2.8 K, so one kelvin changes the cooling energy by 37 to 56 %.
- **Reading every 15 minutes is good enough for energy, not for peaks.** The weekly cooling energy is off by at most 2 % and that of any hot-water flow by at most 10 %. The highest quarter-hour comes out up to 52 % too high.
- **One formula describes chillers it was never fitted on.** A published COP formula for heat pumps, tied to one number from the nameplate, predicts the electricity of 19 real screw chillers at other temperatures with a median error of 1.3 %.

## 1. The loads

Dairy in Røros, 6 to 12 March and 19 to 25 June 2023 ([`whole_week.csv`](reports/data_quality/whole_week.csv), hourly means in [`loads_hourly.csv`](reports/data_quality/loads_hourly.csv)). The first two rows are cooling, the others hot water:

| Circuit | Winter mean kW | Winter highest kW | Summer mean kW | Summer highest kW |
|---|---:|---:|---:|---:|
| Process cooling | 30.7 | 207 | 36.7 | 287 |
| Air conditioning and cold rooms | 12.5 | 75 | 51.6 | 240 |
| Cleaning in place | 2.2 | 13 | 5.8 | 15 |
| Truck hall | 13.5 | 360 | 11.7 | 332 |
| Process hot water | 29.9 | 312 | 31.7 | 327 |
| Surplus | 11.3 | 377 | 21.7 | 176 |

The hot-water loads are measured flows times an assumed temperature drop. The record states 65 °C supply and 10 °C return, and 35 °C for the surplus water in summer. Their temperatures were not measured.

## 2. What is wrong in the published files

- **Units.** The files' own loads give away the units of their flows ([`units.csv`](reports/data_quality/units.csv)). Per unit of flow and kelvin the glycol carries 1.07. If the flow were in kg/s, that would be a heat capacity of 1.07 kJ/(kg K), a quarter of water's 4.19. In m³/h it is 1.07 kWh/(m³ K), close to water's 1.16, as a glycol mixture should be. The hot-water flow fits kg/h: the loads then imply a drop of 54.5 K, where the record states 55 K. The loads in kW fit these units, so only a model that uses the flows would go wrong.
- **Resolution.** In the winter week the course of every temperature bends only every 15 minutes and is straight in between. In summer it bends every minute.
- **Negative cooling.** In winter the process circuit shows negative cooling in 235 of 10,080 minutes. That is 0.3 % of its energy.
- **Negative flow.** The flow for cleaning in place is below zero in 21 minutes of the summer week.
- **Names.** `t_tur` is the cold side in one glycol circuit and the warm side in the other. The record says so, but a script that treats both alike gets the sign wrong.
- **No gaps.** All 10,080 minutes of both weeks are there.

The checks learn from the first three days of each week what is normal and then look at the other four. They object to 71 and 112 of 5,760 minutes in winter and to 9 and 1 in summer ([`findings.csv`](reports/data_quality/findings.csv)).

## 3. Which sensor faults would be noticed

Six faults are put into the four checked days at 100 random times, for both glycol circuits and both weeks. A fault counts as found if a check objects to at least one minute it had not objected to before ([`injected_faults.csv`](reports/data_quality/injected_faults.csv)):

| Fault | Own heat meter, 1 hour | Own heat meter, 24 hours | Load from the same sensors, 1 hour | Load from the same sensors, 24 hours | Energy falsified over 24 hours |
|---|---:|---:|---:|---:|---:|
| Values lost | 100 % | 100 % | 100 % | 100 % | n/a |
| Temperature frozen | 100 % | 100 % | 100 % | 100 % | 221 % |
| Flow frozen | 71 % | 99 % | 44 % | 65 % | 70 % |
| Temperature sensors swapped | 74 % | 99 % | 74 % | 99 % | 200 % |
| Temperature 1 K too high | 74 % | 99 % | 1 % | 26 % | 62 % |
| Flow in the wrong unit | 74 % | 99 % | 0 % | 0 % | 72 % |

- **Own heat meter** means that the load is measured independently and compared with flow times temperature difference. The dairy's files have no such meter: their loads were calculated from the same sensors, which is the right half of the table.
- **Short faults go unnoticed while the pump stands still.** Then they change nothing either.
- **A flow in the wrong unit hides because these pumps run at all speeds.** Divided by 3.6, the flow still lies in the usual range. For a pump at constant speed the range check would find it.
- **Energy falsified** is the median over all tries. Swapped sensors turn cooling into heating of the same size, so the error is 200 %.

**What one kelvin costs** ([`offsets.csv`](reports/data_quality/offsets.csv)):

| Week | Circuit | Median temperature difference K | Mean load kW | Change per kelvin kW | Share of the load |
|---|---|---:|---:|---:|---:|
| Winter | Process cooling | 1.9 | 30.7 | 14.5 | 47 % |
| Winter | Air conditioning and cold rooms | 1.7 | 12.5 | 6.6 | 52 % |
| Summer | Process cooling | 1.9 | 36.7 | 20.5 | 56 % |
| Summer | Air conditioning and cold rooms | 2.8 | 51.6 | 19.0 | 37 % |

For the controller this means that a load from two single temperature sensors needs a second source, or sensors calibrated as a pair.

## 4. What reading less often costs

The summer week was read every minute. Here it is read every 15 or 60 minutes instead and filled up with straight lines, as was done with the winter week, once for each possible first minute. Range of the error over these starts ([`sampling.csv`](reports/data_quality/sampling.csv)):

| Circuit | Energy, 15 min | Energy, 60 min | Highest quarter-hour, 15 min | Highest quarter-hour, 60 min |
|---|---:|---:|---:|---:|
| Process cooling | -1.5 to 0.0 % | -6.8 to 1.9 % | -7.8 to 39.7 % | -15.7 to 54.3 % |
| Air conditioning and cold rooms | -0.3 to 1.7 % | -4.0 to 9.2 % | -5.5 to 51.6 % | -11.5 to 99.7 % |
| Cleaning in place | -1.5 to 1.8 % | -5.2 to 5.7 % | -1.5 to 2.0 % | -5.4 to 2.3 % |
| Truck hall | -10.2 to 7.9 % | -59.8 to 56.3 % | -7.2 to 32.4 % | 15.3 to 34.2 % |
| Process hot water | -7.3 to 5.2 % | -26.3 to 23.3 % | 7.3 to 32.6 % | -26.0 to 42.7 % |
| Surplus | -3.7 to 2.8 % | -13.8 to 14.3 % | -1.1 to 42.5 % | -14.4 to 61.7 % |

The truck hall draws hot water in short bursts, so hourly readings miss much of it or overstate it. The winter loads can be used for energy. Their peaks should not be used to size a chiller or a peak charge. The record does not say whether the winter points are single readings, as assumed here, or 15-minute means; with means the error would be smaller.

## 5. The machines: models against published curves

The optimisation of the next steps needs to know how much electricity a machine takes. Two published sources that have nothing to do with each other are used:

- **A formula for heat pumps.** Jesper et al. (2021) collected 33 large heat pumps of 11 manufacturers and fitted the coefficient of performance (COP) as a function of the temperature lift alone ([open preprint](https://doi.org/10.17170/kobra-202103103481), equation 4-6.2, standard deviation 0.28). The lift is the outlet temperature of the hot side minus the inlet temperature of the cold side.
- **Curves of real chillers.** EnergyPlus ships performance curves of 162 water-cooled chillers, collected from 1991 to 2001 ([`SOURCE.md`](data/raw/energyplus/SOURCE.md)).

A chiller is a heat pump whose cold side is used, so its COP should be the formula's minus one. That can be tested.

**Temperature.** Error of the electricity at full load, over each chiller's own temperature range ([`chiller_temperature.csv`](reports/components/chiller_temperature.csv)): 19 screw chillers with 305 points and 103 centrifugal ones with 1,389. "Nameplate" means that the model knows one number of the machine, its COP at one pair of temperatures. Machines whose nameplate lies outside the formula's range are left out, 5 screw and 27 centrifugal ones, so that every model is judged on the same points:

| Chiller | Model | Median size of the error | 90 % of the errors are below | Mean error |
|---|---|---:|---:|---:|
| Screw | Formula as published | 13.7 % | 17.7 % | 3.5 % |
| Screw | Formula scaled to the nameplate | 1.3 % | 4.3 % | 0.4 % |
| Screw | Fixed share of Carnot, from the nameplate | 2.2 % | 6.7 % | -2.4 % |
| Screw | Nameplate COP, no temperature | 11.6 % | 25.6 % | 8.9 % |
| Centrifugal | Formula as published | 10.6 % | 22.6 % | 8.3 % |
| Centrifugal | Formula scaled to the nameplate | 2.8 % | 9.4 % | -1.2 % |
| Centrifugal | Fixed share of Carnot, from the nameplate | 3.7 % | 12.4 % | -3.0 % |
| Centrifugal | Nameplate COP, no temperature | 6.6 % | 18.4 % | 2.9 % |

- **The formula has the right shape.** Tied to the nameplate, it predicts a screw chiller's electricity at other temperatures with a median error of 1.3 %. A COP that ignores temperature is off by 11.6 %.
- **Without a nameplate it is right on average only.** The mean error over the screw chillers is 3.5 %, but a single machine is typically 13.7 % better or worse.

**Part load.** The optimisation needs electricity as a straight line: a fixed part while the machine runs plus a part that grows with the load. Each machine is judged by a line fitted on the others of its type ([`chiller_part_load.csv`](reports/components/chiller_part_load.csv)):

| Chiller | Model | Median size of the error | 90 % of the errors are below | Mean error |
|---|---|---:|---:|---:|
| Screw | Line fitted on the other machines | 5.5 % | 15.4 % | 1.0 % |
| Screw | Line fitted on the machine itself | 2.6 % | 9.8 % | 0.4 % |
| Screw | Electricity proportional to load | 4.5 % | 26.7 % | -7.0 % |
| Centrifugal | Line fitted on the other machines | 8.2 % | 42.8 % | 4.2 % |
| Centrifugal | Line fitted on the machine itself | 6.0 % | 22.7 % | -0.3 % |
| Centrifugal | Electricity proportional to load | 8.2 % | 42.3 % | 3.4 % |

- **Screw chillers:** the line has a fixed part of 9 % of full power ([`part_load_line.csv`](reports/components/part_load_line.csv)). Against electricity proportional to load it does not lower the median error, but it cuts the large errors from 26.7 % to 15.4 % and removes most of the bias.
- **Centrifugal chillers** differ too much from each other at part load for one common line. The project therefore uses the screw chillers' line.

**Storage tank.** The model is a cylinder twice as high as wide with a layer of insulation (0.04 W/(m K)). No measured tank was found to compare it with. As a check, its loss at 45 K above the room stands next to the highest one the EU allows a tank of that size ([Regulation 814/2013](https://www.legislation.gov.uk/eur/2013/814/data.html), [45 K as in the energy label](https://proceedings.ises.org/conference/eurosun2014/papers/eurosun2014-0096-Bestenlehner.pdf)), in W ([`tank_loss.csv`](reports/components/tank_loss.csv)):

| Volume l | Allowed | 50 mm | 100 mm | 150 mm |
|---:|---:|---:|---:|---:|
| 200 | 86 | 65 | 34 | 23 |
| 500 | 117 | 120 | 63 | 43 |
| 1,000 | 149 | 190 | 100 | 67 |
| 2,000 | 191 | 302 | 158 | 107 |

With 100 mm the model stays below the limit at every size, as a tank on the market has to. A tank of 10 m³ then loses 2.1 % of its heat above room temperature per day ([`tank_decay.csv`](reports/components/tank_decay.csv)). Pipes and fittings are not included, so real losses are higher.

**What this means for the dairy.** COP at full load at the temperatures this project needs ([`operating_points.csv`](reports/components/operating_points.csv)):

| Use | Cold side in °C | Hot side out °C | Lift K | COP |
|---|---:|---:|---:|---:|
| Chiller, glycol of the winter week | -0.9 | 35 | 36 | 3.4 |
| Chiller, glycol of the summer week | -1.6 | 35 | 37 | 3.3 |
| Chiller, chilled water back at 12 | 12.0 | 35 | 23 | 5.0 |
| Heat pump on the condenser's water | 35.0 | 65 | 30 | 5.0 |
| Heat pump on cold water at 10 | 10.0 | 65 | 55 | 2.9 |

The glycol temperatures are measured. The condenser's 35 °C is an assumption, the 65 °C comes from the record. With these COPs the chiller's waste heat would be enough for the hot water in both weeks, as weekly means in kW ([`week_balance.csv`](reports/components/week_balance.csv)):

| | Winter week | Summer week |
|---|---:|---:|
| Cooling load, measured | 43.2 | 88.3 |
| Electricity of the chiller, model | 12.8 | 26.7 |
| Waste heat of the chiller, model | 56.0 | 115.0 |
| Hot water without the surplus, from the record | 45.7 | 49.2 |
| Electricity of the heat pump, model | 9.1 | 9.8 |
| Waste heat the heat pump needs, model | 36.6 | 39.4 |

The heat pump would need 65 % of the waste heat in winter and 34 % in summer. This says nothing about the hours: hot water is drawn in bursts, and whether a tank can bridge them is the next question. According to the record's list of meters, the dairy itself takes hot water from its CO2 refrigeration plants. This is a model site with the dairy's loads, not the dairy.

## 6. Method

- **Checks.** Missing values, a value that stays the same for more than twice as long as in the reference days, temperatures and flows outside the reference range plus 10 %, negative flow, a temperature difference with the wrong sign, and a load that differs from flow times temperature difference by more than 5 % and 1 kW.
- **One rule was changed after the first run.** The range check first objected to 1,103 minutes in summer. In all of them the pump stood still and the pipe had warmed up. It now looks at a circuit only while its pump runs.
- **Models** are linear in the heat moved once the temperatures are known, as a mixed-integer programme needs it. They raise an error outside the temperatures they were fitted on.
- **Tests** check each rule and each model on made-up data where the answer is known, and that every table here equals the committed one.

## 7. Limits

- **Two weeks of one small dairy.** They show daily patterns, not a year. The yearly cooling load will have to be modelled from them and the weather.
- **The heat meter in section 3 is perfect.** A real one has an error of its own, so small sensor offsets would be found less often than the table says.
- **The energy balance covers one side only.** The files hold no measurements from the other side of the heat exchangers.
- **The hot water has no measured temperatures**, so only its flows are checked, and only for gaps and sign.
- **No chiller in the comparison makes glycol below zero.** Their chilled water leaves at 3 °C or more. For the dairy's glycol only the formula's own range speaks, which starts at -10 °C.
- **The chillers are 25 years old or more, and large.** The smallest screw chiller cools 383 kW, while the dairy needs 43 kW on average in the winter week and 88 kW in the summer week. Newer or smaller machines may differ.
- **Part load of the heat pump** is not covered by the formula. It will use the chillers' line, which is an assumption.
- **Free cooling** is only a rule with an assumed 5 K between outdoor air and water. No published curve was found to test it.

## 8. Run it

```bash
pip install -e "projects/05-industrial-heating-cooling[dev]"
python -m heatcool.cli quality     # sections 1 to 4; under a minute, downloads 3 MB on the first run
python -m heatcool.cli components  # section 5; seconds, downloads 1.4 MB on the first run
pytest projects/05-industrial-heating-cooling/tests -q
```

Data: Bengsch et al. (2024), [Zenodo 10497515](https://doi.org/10.5281/zenodo.10497515), CC BY 4.0. The hourly means and the tables of sections 1 to 4 are derived from it. Details are in [`SOURCE.md`](data/raw/zenodo_10497515/SOURCE.md). Chiller curves: EnergyPlus 24.2.0. Heat pump formula: Jesper et al. (2021), CC BY-SA 4.0.
