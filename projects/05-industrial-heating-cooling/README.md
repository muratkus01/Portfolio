# Project 05 · Industrial Heating and Cooling: Loads, Machines, Controllers

> **Status: work packages 1, 2, 4 and 6 of 6: the measured loads, the models of the machines, the controllers, and peak charges.** The load forecast (3) and sensor faults in operation (5) are open. The plan is in [docs/12](../../docs/12-plan-projects-04-05.md).

**The question of the whole project.** How much does an industrial site save when heat pump, chillers, boilers and storage follow the electricity price and the weather instead of fixed setpoints? And how much of that survives forecast errors and faulty sensors? Before a controller can be trusted, the measurements it reads have to be. And the models of its machines have to fit real ones. Sections 1 to 5 cover both, sections 6 and 7 answer the first question for a model site.

**In short.** The data are one winter and one summer week of measured loads from a Norwegian dairy. For sections 6 and 7 they are repeated over 2025 with German prices.

- **The machine matters more than its controller.** A heat pump on the chiller's waste heat cuts the model site's energy cost by 36 %. Planning its operation on prices and expected loads saves another 5.2 %, simple price rules about 1 %.
- **The plan misses 43 % of what perfect foresight would save.** Wrong load forecasts cause 85 % of that gap, not the prices.
- **A peak charge halves the plan's saving, a limit on the electricity is worth more than the plan.** At 181.32 EUR per kW and year the plan saves 1,008 EUR instead of 2,031 EUR. A limit chosen on 2024 lowers its cost by another 4,245 EUR.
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

## 6. The controllers: what following the price is worth

**The site.** It has the dairy's loads, German prices and German weather, and it does not exist. A chiller (220 kW of cooling) feeds a cold tank of 20 m³. It rejects its heat outdoors or keeps it at 35 °C for a heat pump (100 kW of heat), which fills a hot tank of 10 m³ at 65 °C. A gas boiler (250 kW) starts when the hot tank is empty, and there is an electric boiler (100 kW). The machines follow the models of section 5.

**The year.** The winter week is repeated from October to March and the summer week from April to September. Prices, CO2 intensity and temperature are the real hours of 2025.

| Assumption | Value | Where it comes from |
|---|---:|---|
| Electricity | Day-ahead price plus 60 EUR/MWh | [Levies of 26.51 EUR/MWh in 2025](https://www.ihk.de/giessen-friedberg/geschaeftsbereiche/innovation/energie/energiekosten-senken/spitzenausgleich-anerkennung-von-systemen-zur-foerderung-der-en-3153132); the rest, for grid energy charge, tax and margin, is assumed |
| Peak charge | None | Section 7 adds one |
| Gas | 86 EUR/MWh | [Destatis, companies using 1,000 to 10,000 GJ, 2025](https://www.destatis.de/DE/Presse/Pressemitteilungen/2026/03/PD26_111_61243.html), CO2 price included |
| CO2 of gas | 181.4 g/kWh | [EBeV 2030, Annex 2](https://www.gesetze-im-internet.de/ebev_2030/anlage_2.html), gross calorific value |
| CO2 of electricity | Hourly German mix | [Energy-Charts](data/raw/year/SOURCE.md) |
| Gas boiler, heat pump start | 90 %, 1 EUR | Assumed |

**The controllers.** All settings were chosen on 2024 ([`tuning_rules.csv`](reports/operation/tuning_rules.csv), [`tuning_planner.csv`](reports/operation/tuning_planner.csv)) and then used unchanged on 2025.

- **Fixed setpoint:** the heat pump runs between two levels of the hot tank.
- **Fixed time window:** it fills the tank in the same hours every day.
- **Cheapest hours of the day:** it fills the tank in the 8 cheapest hours of each day.
- **Rolling plan:** a mixed-integer programme plans the next 24 hours, every hour anew. It knows the published prices, but tomorrow's only from 13:00. It expects the loads of a mean workday or weekend day. It keeps a fifth of the hot tank as a reserve.
- **Perfect foresight:** the same programme with all prices and loads of the next three days known. It shows what is left to win.

Costs of 2025 with 95 % intervals from resampled weeks ([`ladder.csv`](reports/operation/ladder.csv)):

| Controller | Cost EUR | Saved against the fixed setpoint EUR | CO2 t | Gas MWh | Highest hour of electricity kW |
|---|---:|---:|---:|---:|---:|
| Gas boiler, no heat pump | 62,808 | -22,877 (-24,114 to -21,557) | 140.3 | 457.8 | 68 |
| Fixed setpoint | 39,931 | reference | 95.6 | 2.6 | 88 |
| Fixed time window | 39,492 | 440 (191 to 709) | 94.4 | 4.5 | 88 |
| Cheapest hours of the day | 39,520 | 411 (171 to 668) | 94.7 | 5.9 | 171 |
| Rolling plan | 37,858 | 2,074 (1,734 to 2,438) | 93.3 | 1.0 | 173 |
| Rolling plan, loads known | 36,512 | 3,419 (3,063 to 3,833) | 90.7 | 0.7 | 176 |
| Perfect foresight | 36,272 | 3,660 (3,289 to 4,071) | 90.0 | 0.2 | 178 |

- **The heat pump saves far more than any controller.** It cuts the cost by 22,877 EUR or 36 % and the CO2 by 32 %, before its purchase is paid for.
- **Planning adds 2,074 EUR or 5.2 %.** Simple price rules reach 1.0 % to 1.1 %.
- **Load forecasts are the weak point, not prices.** The plan wins 57 % of what perfect foresight would. With known loads it would win 93 %. A better load forecast is therefore worth up to 1,346 EUR a year here, which is the subject of work package 3.
- **The electric boiler is not worth its peak.** With it the plan's highest hour is 173 kW instead of the setpoint's 88 kW. Without it the plan still saves 2,031 EUR and peaks at 93 kW ([`without_electric_boiler.csv`](reports/operation/without_electric_boiler.csv)). The boiler earns 43 EUR a year, which a peak charge of more than 0.54 EUR per kW and year would use up.

**Does the waste heat suffice hour by hour, and how large must the tank be?** One thing is changed at a time, the settings stay as they are ([`sizes.csv`](reports/operation/sizes.csv)). The last column is the share of the hot water that the heat pump makes under the fixed setpoint:

| Changed | Cost with fixed setpoint EUR | Saved by cheapest hours EUR | Saved by rolling plan EUR | Heat pump's share |
|---|---:|---:|---:|---:|
| Surcharge 30 EUR/MWh | 32,096 | 417 | 2,268 | 99 % |
| Surcharge 60 EUR/MWh (as above) | 39,931 | 411 | 2,074 | 99 % |
| Surcharge 120 EUR/MWh | 55,602 | 390 | 2,196 | 99 % |
| Hot tank 2 m³ | 43,010 | -151 | 2,700 | 88 % |
| Hot tank 5 m³ | 41,031 | 27 | 2,497 | 95 % |
| Hot tank 10 m³ (as above) | 39,931 | 411 | 2,074 | 99 % |
| Hot tank 20 m³ | 40,084 | 1,253 | 2,567 | 100 % |
| Hot tank 40 m³ | 40,348 | 1,625 | 3,059 | 100 % |
| Cold tank 5 m³ | 39,927 | 492 | 1,131 | 99 % |
| Cold tank 20 m³ (as above) | 39,931 | 411 | 2,074 | 99 % |
| Cold tank 80 m³ | 40,205 | 476 | 4,942 | 99 % |

- **Yes, with 10 m³.** The heat pump then makes 99 % of the hot water, with 2 m³ it is 88 %.
- **More cold storage is worth more than more hot storage.** With the plan, 80 instead of 20 m³ of glycol lowers the yearly cost by 2,595 EUR. 40 instead of 10 m³ of hot water lowers it by 568 EUR. The chiller uses most of the electricity, and only the cold tank can move it. Glycol that warms up by 2 K stores little, 80 m³ hold 171 kWh of cooling. The tanks' prices are not included.
- **The surcharge hardly changes the saving**, because it is the same in every hour.

## 7. Peak charges: what the highest hour changes

**The charge.** Larger customers also pay for their highest load of the year. One network operator, EAM Netz, asked 181.32 EUR per kW in 2025 from customers between medium and low voltage who use their connection for 2,500 hours or more ([price sheet, page 4](https://www.eam-netz.de/fileadmin/user_upload/Ueber_Uns/Netzinformation/Netzentgelte/strom/Preisblatt_EAM_Netz_Strom_2025.pdf)). The energy charge in the same row is 3.07 ct/kWh, with the levies that makes 57 of the 60 EUR/MWh of section 6.

**The load control.** The site gets a limit on its electricity per hour. Above it, the control turns down the heat pump, and the gas boiler takes over once the hot tank is empty. The cold tank helps the chiller. Cooling comes first, so a hot hour can still break the limit. The plan knows the limit and avoids it in advance. The electric boiler of section 6 is left out. With it, the plan's peak would cost 14,346 EUR more at this charge, for 43 EUR a year of saved energy.

**How the limit is set.** The rules were run with seven limits from 50 to 80 kW and the plan with 55, 60 and 65 kW, on 2024 and on 2025 ([`limits_2024.csv`](reports/peak/limits_2024.csv), [`limits_2025.csv`](reports/peak/limits_2025.csv)). The limit that was cheapest on 2024 is then used on 2025. The last column takes the limit that turned out best in 2025, which nobody could have known.

Energy and peak charge of 2025 at 181.32 EUR per kW ([`demand_charge.csv`](reports/peak/demand_charge.csv)):

| Controller | Peak without limit kW | Cost without limit EUR | Limit chosen on 2024 kW | Peak with it kW | Cost with it EUR | Cost with the best limit EUR |
|---|---:|---:|---:|---:|---:|---:|
| Gas boiler, no heat pump | 68.0 | 75,131 | 55 | 67.8 | 75,107 | 74,580 |
| Fixed setpoint | 87.9 | 55,862 | 55 | 67.8 | 53,262 | 51,771 |
| Cheapest hours of the day | 87.9 | 55,492 | 55 | 67.8 | 53,206 | 51,477 |
| Rolling plan | 93.5 | 54,854 | 60 | 67.8 | 50,609 | 50,331 |
| Rolling plan with a cold reserve | 93.5 | 54,854 | 55 | 67.8 | 51,848 | 50,409 |

- **A limit is worth more than the plan.** With the limit chosen on 2024 the fixed setpoint saves 2,600 EUR, with the best one 4,091 EUR. Planning without a limit saves 1,008 EUR.
- **Cutting the peak costs little energy.** A limit of 65 kW lowers the plan's peak from 93.5 to 67.8 kW and costs 131 EUR a year. That pays from 5.11 EUR per kW.
- **Too low a limit does not hold.** For the setpoint, 55 kW was cheapest on 2024. In 2025 cooling alone took 67.8 kW in one hour, because the cold tank was empty, so the site paid for the gas and for the peak. A limit taken from one past year needs a margin.
- **Holding back cold does not pay.** The last row always keeps the cold tank half full for loads nobody expected. That holds 65 kW in 2025, but costs 591 EUR of energy to save 514 EUR of peak charge.

What is left of the savings at other charges, 2025:

| Peak charge EUR per kW | Heat pump saves, no limit | Heat pump saves, best limits | Plan saves, no limit EUR | Plan saves, best limits EUR |
|---:|---:|---:|---:|---:|
| 0 | 36 % | 36 % | 2,031 | 2,030 |
| 50 | 33 % | 35 % | 1,749 | 1,811 |
| 100 | 30 % | 33 % | 1,466 | 1,670 |
| 150 | 27 % | 31 % | 1,184 | 1,528 |
| 181.32 | 26 % | 31 % | 1,008 | 1,439 |

- **The heat pump stays worth it.** Its saving against the gas boiler falls from 36 % to 31 % with the best limits, and to 26 % without.
- **The plan stays ahead, by less.** Without a limit half of its saving is lost at 181.32 EUR per kW, because its highest hour is 5.6 kW above the setpoint's.
- **With the limits chosen on 2024 the plan leads by 2,652 EUR.** The difference to the last column comes from the setpoint's badly chosen limit, not from better planning.

## 8. Method

- **Checks.** Missing values, a value that stays the same for more than twice as long as in the reference days, temperatures and flows outside the reference range plus 10 %, negative flow, a temperature difference with the wrong sign, and a load that differs from flow times temperature difference by more than 5 % and 1 kW.
- **One rule was changed after the first run.** The range check first objected to 1,103 minutes in summer. In all of them the pump stood still and the pipe had warmed up. It now looks at a circuit only while its pump runs.
- **Models** are linear in the heat moved once the temperatures are known, as a mixed-integer programme needs it. They raise an error outside the temperatures they were fitted on.
- **The simulation has the last word.** Every controller only gives orders. The same simulated site then runs the hour with the real loads, gives cooling priority, limits the heat pump to the waste heat there is, and starts the gas boiler when the tank is empty. All loads were served by all seven controllers.
- **A chiller below its lowest load** switches on and off within the hour and pays for running at its lowest load that share of the time.
- **The plan** uses whole on/off decisions for its first 6 hours and allows partly running machines after that. By then it has been made anew.
- **Two flaws were found and removed before 2025 was run.** The plan first burned gas in advance for peaks it only expected. And the first simulated site kept all of the chiller's waste heat at 35 °C even if the heat pump needed little of it.
- **2025 was seen before section 7 was finished.** In a first run the plan broke every limit in one hour of July 2025. The variant with a cold reserve was added after looking at that hour. It did not pay, and the rolling plan's own yearly costs moved by less than 1 EUR.
- **Tests** check each rule and each model on made-up data where the answer is known, and that every table here equals the committed one.

## 9. Limits

- **Two weeks of one small dairy.** They show daily patterns, not a year. Section 6 repeats them, so its intervals cover the prices and the weather, not the loads. Norwegian loads are combined with German prices and weather.
- **The heat meter in section 3 is perfect.** A real one has an error of its own, so small sensor offsets would be found less often than the table says.
- **The energy balance covers one side only.** The files hold no measurements from the other side of the heat exchangers.
- **The hot water has no measured temperatures**, so only its flows are checked, and only for gaps and sign.
- **No chiller in the comparison makes glycol below zero.** Their chilled water leaves at 3 °C or more. For the dairy's glycol only the formula's own range speaks, which starts at -10 °C.
- **The chillers are 25 years old or more, and large.** The smallest screw chiller cools 383 kW, while the dairy needs 43 kW on average in the winter week and 88 kW in the summer week. Newer or smaller machines may differ.
- **Part load of the heat pump** is not covered by the formula. It uses the chillers' line, which is an assumption.
- **The load forecast knows the season.** It is the mean of the other days of the measured week, and it never contains the day itself. Real loads change more from week to week, so a real forecast would be worse.
- **The outdoor temperature is taken as known** by the plan. It only moves the chiller's efficiency.
- **The hot water is heated from 10 °C by the heat pump alone.** Preheating with the 35 °C water directly would save electricity and is not modelled.
- **The peak is a mean over an hour.** Networks bill the highest quarter-hour. In the summer week the dairy's highest quarter-hour of cooling lies 7 % above its highest hour ([`quarter_hours.csv`](reports/peak/quarter_hours.csv)). Real peaks and limits would be higher.
- **One hour decides the peak charge**, and the loads of both years are the same two weeks. The savings in section 7 have no interval for that reason.
- **The model site has a meter of its own.** On a real one, the peak of everything else behind the meter counts too.
- **Every site pays the same charges.** The site without a heat pump uses its connection for fewer than 2,500 hours and would get another tariff, with a lower peak charge and a higher energy charge.
- **The plan does not learn from its own peak.** If a hot hour breaks the limit, a real operator could raise it for the rest of the year.
- **CO2 uses the mean mix of each hour**, not the power plant that reacts to a change.
- **Free cooling** is left out of section 6, because the glycol is too cold for it: 2025 had 6 suitable hours. It is only a rule with an assumed 5 K between outdoor air and water. No published curve was found to test it.

## 10. Run it

```bash
pip install -e "projects/05-industrial-heating-cooling[dev]"
python -m heatcool.cli quality     # sections 1 to 4; under a minute, downloads 3 MB on the first run
python -m heatcool.cli components  # section 5; seconds, downloads 1.4 MB on the first run
# section 6, in this order; downloads 2 MB on the first run, minutes each on 12 processes
python -m heatcool.cli tuning
python -m heatcool.cli operation
python -m heatcool.cli boiler
python -m heatcool.cli sizes
python -m heatcool.cli peak        # section 7; 25 minutes on 12 processes
pytest projects/05-industrial-heating-cooling/tests -q
```

Data: Bengsch et al. (2024), [Zenodo 10497515](https://doi.org/10.5281/zenodo.10497515), CC BY 4.0. The hourly means and the tables of sections 1 to 4 are derived from it. Details are in [`SOURCE.md`](data/raw/zenodo_10497515/SOURCE.md). Chiller curves: EnergyPlus 24.2.0. Heat pump formula: Jesper et al. (2021), CC BY-SA 4.0. Prices, CO2 intensity and weather: [`SOURCE.md`](data/raw/year/SOURCE.md).
