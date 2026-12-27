# Project 05 · Industrial Heating and Cooling: Measured Loads First

> **Status: work package 1 of 6, the data and its checks.** No operation is optimised yet and nothing here is a saving in euro. The plan is in [docs/12](../../docs/12-plan-projects-04-05.md).

**The question of the whole project.** How much does an industrial site save when heat pump, chillers, boilers and storage follow the electricity price and the weather instead of fixed setpoints? And how much of that survives forecast errors and faulty sensors? Before a controller can be trusted, the measurements it reads have to be. This part asks what can be wrong in them, and what of it would be noticed.

**In short.** The data are one winter and one summer week of measured loads from a Norwegian dairy.

- **The published units are wrong, and the numbers themselves show it.** The record calls every flow a mass flow in kg/s. The glycol flow is in m³/h and the hot-water flow in kg/h.
- **The winter week looks like minute data but is not.** Its values lie on straight lines between points 15 minutes apart. Only the summer week has a new reading every minute.
- **A load calculated from the sensors cannot check those sensors.** A flow in the wrong unit falsifies 72 % of the energy and is never found that way. With a separate heat meter, 99 % of such faults lasting 24 hours are found.
- **One kelvin of sensor error is a lot.** The glycol warms up by only 1.7 to 2.8 K, so one kelvin changes the cooling energy by 37 to 56 %.
- **Reading every 15 minutes is good enough for energy, not for peaks.** The weekly cooling energy is off by at most 2 % and that of any hot-water flow by at most 10 %. The highest quarter-hour comes out up to 52 % too high.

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

## 5. Method

- **Checks.** Missing values, a value that stays the same for more than twice as long as in the reference days, temperatures and flows outside the reference range plus 10 %, negative flow, a temperature difference with the wrong sign, and a load that differs from flow times temperature difference by more than 5 % and 1 kW.
- **One rule was changed after the first run.** The range check first objected to 1,103 minutes in summer. In all of them the pump stood still and the pipe had warmed up. It now looks at a circuit only while its pump runs.
- **Tests** check each rule on made-up data where the answer is known, and that every table here equals the committed one.

## 6. Limits

- **Two weeks of one small dairy.** They show daily patterns, not a year. The yearly cooling load will have to be modelled from them and the weather.
- **The heat meter in section 3 is perfect.** A real one has an error of its own, so small sensor offsets would be found less often than the table says.
- **The energy balance covers one side only.** The files hold no measurements from the other side of the heat exchangers.
- **The hot water has no measured temperatures**, so only its flows are checked, and only for gaps and sign.

## 7. Run it

```bash
pip install -e "projects/05-industrial-heating-cooling[dev]"
python -m heatcool.cli quality     # all tables; under a minute, downloads 3 MB on the first run
pytest projects/05-industrial-heating-cooling/tests -q
```

Data: Bengsch et al. (2024), [Zenodo 10497515](https://doi.org/10.5281/zenodo.10497515), CC BY 4.0. The hourly means and all tables here are derived from it. Details are in [`SOURCE.md`](data/raw/zenodo_10497515/SOURCE.md).
