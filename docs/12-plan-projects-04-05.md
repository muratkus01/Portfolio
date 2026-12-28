# Plan: Projects 04 and 05

Written 2026-12-26. Both are being built; Project 05 started on 2026-12-27; its work packages 1, 2, 4 and 6 are built. No result is quoted
here: results live in each project's README and come from its committed CSVs.

## Project 04 · Grid battery from price forecast to euro

**Question.** How much of a grid battery's value survives when it has to plan on forecasts, and
which market or method wins the most of it back?

**Why it follows from the first three.** Project 02 shows that its controller loses most of its
gain through the day-ahead price forecast, not through the generation forecast. It also shows
that the transmission system operators' (TSO) wind and PV forecast would help, but appears six
hours after the auction closes. Project 03 already builds features from weather forecasts as
they were known at the time. Project 04 puts these together.

**Asset.** Standalone battery, 10 MW and 20 MWh, price taker in the DE-LU zone. No co-located
generation, so nothing but the market decides the result.

### One point that shapes the design

With fixed volumes and no later correction, a risk-neutral battery's expected revenue is linear
in the prices. Its best plan then depends only on the expected price of each hour, so planning
on many price scenarios gives the same plan as planning on their mean. Scenarios can earn money
only where a decision can still react to the price: bids that depend on the price, trades after
the auction, or a limit on risk. The work packages therefore add those reactions first and
measure scenarios against them.

### Work packages

| WP | Content | Needs | Done when |
|---|---|---|---|
| 1 | Hourly day-ahead price forecast known at 12:00 on the day before, with weather forecasts; quantiles; battery schedule with fixed volumes | cached prices, Open-Meteo | ladder on validation year 2025 is committed, with paired differences and intervals |
| 2 | Bids that depend on the price: several day schedules offered as one exclusive group, of which the auction executes at most one; quantiles recalibrated on past errors. **Built 2026-12-26.** Changed from hourly bid curves, because a schedule executed as a whole can always be delivered and needs no imbalance price | WP1 | groups of 1 to 24 schedules compared with fixed volumes and with a control without a forecast on 2025 |
| 3 | Intraday correction: re-plan after the auction at the ID AEP index with a half-spread sweep; plan on the mean against plan on scenarios. **Built 2026-12-26 on ID AEP, scenarios after the auction included** | WP2, ID AEP from netztransparenz.de | value of the second market and of scenarios reported separately |
| 4 | aFRR capacity next to energy, reusing Project 02's `reserve.py`; the capacity auction closes before the day-ahead auction, so it is decided first. **Built 2026-12-26**, on Project 02's data loader and its reading of the prequalification conditions | WP3 | revenue by market in one table |
| 5 | Ageing: sweep of wear cost and cycles per day; solve time by horizon and solver. **Built 2026-12-27** for the day-ahead auction and intraday trading | WP3 | one sensitivity table |
| 6 | Test year 2026, evaluated once with every setting frozen beforehand | WP2 to WP5 | frozen settings are committed before the run |

**Protocol.** Training starts in 2024, models are refitted each month on earlier days only, 2025
is the validation year, and 2026 stays unread until WP6. Differences between methods are
reported per day with a weekly block bootstrap.

**What WP2 changed.** With many schedules on offer, the day-ahead forecast is hardly needed and little day-ahead revenue is left to win. WP3 and WP4 therefore start from the group bid, not from fixed volumes, and measure what intraday and aFRR add to it.

**What WP3 found.** The intraday gain of 2025 came from the shape within the hour, and none of it came after 1 October 2025, when the auction began to trade quarter-hours. That change is the likely cause; one quarter is too short to prove it. The schedules were therefore moved to quarter-hours the same day, which 2026 needs as well, because every day of it has such an auction. On October to December 2025 that added more than intraday trading, and intraday trading on top showed no reliable gain. aFRR (WP4) starts from quarter-hourly schedules.

**What the scenarios found.** The stop rule below applies. Without the price of the coming hour, planning on scenarios loses against planning on the forecast, in 2024 and in 2025. With it, scenarios add 18,764 EUR in 2025, 1.6 % of the revenue. The simpler planner therefore stays the default. The first way of building them (full surprises everywhere) treats the rest of the day as known an hour later; a planner that reveals prices step by step was not built.

**What WP4 found.** Capacity sold before the day-ahead auction nearly doubles the revenue of 2025, if one hour of energy per MW is enough. With four hours, the rule for a battery without storage management, the gain is a sixth of that. The energy stored at midnight and the bid price were chosen on 2024. The rule itself still has to be checked against the current prequalification conditions.

**What WP5 found.** The wear cost moves the 2025 result more than any forecast does. Intraday trading still adds to it at every wear cost up to 30 EUR per MWh each way, for the year as a whole, and in every case only until September. Planning with too low a wear cost is the expensive mistake. A wear cost uses the cycles better than a daily limit. The plan solves in a fraction of a second up to seven days in quarter-hours, so solve time limits nothing here. aFRR was left at 3 EUR.

**Test year data.** The yearly file with the aFRR results of 2026 is published on 2 January 2027; the loader refuses 2026 until its rules have been checked for that year. ID AEP, reBAP and weather forecasts for January to November 2026 were downloaded on 2026-12-26 into folders of their own, which no study reads. Day-ahead prices for 2026 are still missing for this project.

**Stop rule.** If WP3 finds no reliable gain from scenarios over the mean, that is the result,
and WP4 uses the simpler planner.

**Not included.** aFRR activation, order books, FCR, price impact of the battery.

## Project 05 · Industrial heating and cooling supply

**Question.** How much does an industrial site save when heat pump, chillers, boilers and
thermal storage follow the electricity price and the weather instead of fixed setpoints, and
how much of that saving survives forecast errors and faulty sensor data?

**System.** A heating network and a chilled-water network of one site: compression chiller with
free cooling, heat pump on the chiller's waste heat, electric boiler, gas boiler, and one hot
and one cold water tank. The formulation is a mixed-integer programme with part-load limits,
minimum up and down times, and start costs.

**Controller ladder.** B0 fixed setpoints and priority order, B1 a rule with outdoor temperature
and tariff windows, B2 perfect foresight, B3 rolling optimisation on forecasts. No
reinforcement learning unless B3 leaves a gap worth it.

### Data, checked 2026-12-26

| Data | Content | Licence | Limit |
|---|---|---|---|
| [ETA Research Factory, TU Darmstadt (TUdatalib 4518)](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/4518) | Measured thermal power of a high- and a low-temperature heating network, outdoor temperature, production state | CC BY 4.0 | manual download, the site blocks scripts; one factory; length still to be checked |
| [Dairy in Norway (Zenodo 10497515)](https://zenodo.org/records/10497515) | Measured cooling and heating loads with flows and temperatures | CC BY 4.0 | one winter and one summer week |
| [50 German industrial plants (Zenodo 3899018)](https://zenodo.org/records/3899018) | Electric load, 15 minutes, one year each, 2016 and 2017 | CC BY 4.0 | electric load only |
| Open-Meteo, Energy-Charts | Weather forecasts as issued, day-ahead prices | CC BY 4.0 | already used in Projects 01 to 03 |

No open source found so far has a full year of measured heating and cooling for one site. The
cooling load will have to be modelled from the dairy weeks and the weather, and the README will
say so.

### Work packages

| WP | Content | Done when |
|---|---|---|
| 1 | Load data and check it: gaps, stuck sensors, wrong signs, energy balance per heat exchanger. **Built 2026-12-27** on the dairy weeks; the balance covers one side only, because the other was not measured | a data quality report runs on the raw files, and injected faults are found by a test |
| 2 | Component models: chiller and heat pump efficiency over load and temperature, tank losses. **Built 2026-12-27.** Free cooling is a rule with an assumed approach, because no published curve was found | each model is compared with a published curve or the measured weeks |
| 3 | Heat load forecast against a same-hour-last-week baseline | error on a held-out period is committed |
| 4 | Ladder B0 to B3 in euro and CO2 for one year of prices. **Built 2026-12-27** on the dairy weeks, repeated over 2025. Minimum up and down times were left out: a step is an hour, and starts cost money | ladder table with paired differences |
| 5 | Commissioning view: which sensor fault costs how much, and how a shadow run would find it | one table of faults against cost |
| 6 | Network charges: annual peak price against energy price flexibility. **Built 2026-12-28** with a load control that caps the site's electricity | sweep over the peak price |

**Start condition.** The factory file is downloaded and covers at least several weeks at hourly
resolution. If it is too short, WP3 changes to the electric profiles. WP1 and WP2 do not need it.

**What WP1 found.** The dairy's flows are published in the wrong unit, and its winter week holds a reading every 15 minutes, not every minute. The energy of both weeks can be used, the winter peaks cannot. Loads that are calculated from the sensors they should be checked against hide the most expensive faults; WP5 therefore has to assume a separate heat meter or a shadow run.

**What WP2 found.** One published formula covers both machines: tied to a nameplate, it follows the temperature curves of real screw chillers closely. Part load is the weaker part, and with a common line for all screw chillers a tenth of the errors are above 15 %. On weekly averages the chiller's waste heat would be enough for the dairy's hot water, so WP4 has to ask about the hours and the size of the tank, not about the amount.

**What WP4 found.** The heat pump saves far more than any way of running it. Planning every hour adds a few per cent, and simple price rules about one. The gap to perfect foresight comes mostly from the load forecast, so WP3 has a value in euro now. The electric boiler earns almost nothing and doubles the highest hour of electricity; WP6 should start without it. More cold storage helps the plan more than more hot storage. Free cooling was left out, because the glycol is too cold for it in nearly every hour.

**What WP6 found.** With a real peak charge of 2025, a limit on the site's electricity saves more than planning without one, and it costs little energy. The plan stays the cheapest controller, but its lead shrinks. The heat pump stays worth it. The limit has to be chosen with a margin: the one that was cheapest on 2024 could not be held on one hot day of 2025. Keeping the cold tank half full as a reserve did not pay. The peak is a mean over an hour, so a bill by quarter-hours would be higher.

## What this means for the archive

| Archived project | Relevance now | Smallest step that would make it current |
|---|---|---|
| A4 · Energy sharing | **Raised.** §42c EnWG has applied since 1 June 2026, and the regulator explained on [7 July 2026](https://www.bundesnetzagentur.de/DE/Beschlusskammern/BK06/BK6_81_GPKE_GeLi/Mitteilung_Nr_73/MitteilungNr73.html) how it fits into balancing groups. The project still treats energy sharing as a parametric rule | Rewrite the regime after §42c and the notice, allocate per quarter-hour, and export the allocation as BO4E objects; the game theory becomes an appendix |
| A3 · EV charging under §14a | **Some.** The control method fits commercial charging, but the sessions are synthetic | Run it on measured sessions. [ACN-Data](https://ev.caltech.edu/dataset) is one candidate (terms to be checked); the [Dutch office car park](https://data.4tu.nl/datasets/80ef3824-3f5d-4e45-8794-3b8791efbd13) is CC BY-NC-SA 4.0, so its data and derived tables cannot sit under this repository's MIT licence |
| A2 · Pumped storage | **None on its own.** Its reserve modelling already lives in Project 02 and will be used in Project 04 | Leave it archived |
