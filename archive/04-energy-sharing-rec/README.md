# Archived project A4 · Energy sharing under §42c EnWG and cost allocation in a community

A small model of a community that shares PV electricity. It answers two questions:

1. **What does energy sharing under §42c EnWG require, and who gains from it at which price?**
   (sections 1 to 3)
2. **How can the gain be divided so that nobody wants to leave?** (appendix, cooperative game
   theory, computed for a building under §42b EnWG)

Archived on 2026-10-09, brought up to §42c EnWG on 2026-12-26. Package `rec`, 88 tests.

```bash
pip install -e ".[dev]" && python -m pytest tests/ -q
python -m rec.cli para42c      # §42c: conditions, quarter-hour allocation, balancing groups
python -m rec.cli policy       # §42c: internal price, and a hypothetical lower grid charge
python -m rec.cli regimes      # individual / Mieterstrom / §42b / §42c
python -m rec.cli mechanisms   # the four allocation mechanisms
python -m rec.cli game         # Shapley, Owen, and which allocations are stable
python -m rec.cli correlation  # how much benefit comes from the profile generator
```

This is a model, not legal advice. The legal sources were read on 2026-12-26.

## 1. What §42c EnWG requires

| Topic | Rule | Source | In the model |
|---|---|---|---|
| Plant | Renewable, or a storage that holds only renewable electricity | §42c (1) [EnWG][42c] | condition `renewable` |
| Operator | A natural person, or a partnership or private legal entity whose members are all final customers or public legal entities; running the plant must not be mainly a commercial or self-employed activity | §42c (1) no. 1 and 5 | `operator`, `not_commercial` |
| Companies | Take part only if micro, small or medium-sized | §42c (2) | `company_size` |
| Contracts | Two per consumer: a supply contract, and a sharing contract with scope of use, **allocation key** and price in ct/kWh, if any | §42c (1) no. 2 and 3, (3) | `supply_contract`, `sharing_contract` |
| Area | Plant and all consumers in the balancing area of one distribution grid operator from 1 June 2026; from 1 June 2028 also in a directly adjacent area in the same control zone | §42c (1) no. 4, (4) | `area`, checked for a given day |
| Metering | Quarter-hourly at the plant and at every consumer: Zählerstandsgangmessung (meter readings every 15 minutes, §2 no. 27 [MsbG][msbg]) or registering load metering | §42c (1) no. 6 and 7 | `metering_plant`, `metering_consumer` |
| Allocation | The consumer receives its share of the **simultaneous** feed-in. The statute asks for a key and does not prescribe its form | [regulator's FAQ on energy sharing][faq]; §42c (3) no. 2 | `allocate_quarter_hours` |
| Remaining demand | The operator need not cover all demand and must say so in text form before the contract, including that the remaining supply can cost more than average. The consumer freely chooses the other supplier | §42c (6) | `information`, `residual_supply` |
| Supplier duties | §§5 and 40 to 42 EnWG do not apply to a household's plant up to 30 kW, or up to 100 kW if run by households living in the same multi-party building | §42c (7) | `supplier_duties_waived` |
| Balancing group | Every feed-in and draw point is assigned in full to a balancing group, and all quantities are balanced | §20 (1a) [EnWG][20]; [notice no. 73][n73] | `balancing_group`, `balance_by_group` |
| Supplier's role | The regulator points to the **service model**: the operator's direct marketer takes the feed-in, handles the shared deliveries, sells the surplus, and may also supply the rest. Suppliers do not have to offer this service | [notice no. 73][n73]; [FAQ][faq] | one group for all, or `--second-supplier` |
| Grid operator | Because the service model already works, the regulator sees no further implementation duty for grid operators | [notice no. 73][n73] | none |
| Charges | Network charges and levies are due as usual on the whole draw, shared or not; the explanatory memorandum also names taxes | [FAQ][faq]; [BT-Drs. 21/1497][drs], pp. 155 and 156 | same charges on both sides |
| Support for the plant | Direct marketing is mandatory and the fixed feed-in tariff is excluded. If the plant is eligible, the market premium is paid on all electricity fed in, shared or not | [regulator's FAQ on solar plants][solar]; §21 (2) no. 1 [EEG][21eeg] | `direct_marketing` |

The section implements Article 15a of the EU electricity market directive
([BT-Drs. 21/1497][drs], p. 154).

**What the model reads into it.** Three points are my interpretation and not in a source:

- Only the static key and the consumption key are allowed under §42c, because they can be
  written into a contract as a formula. The greedy mechanisms `optimisation` and `market` are
  refused.
- What one consumer cannot use of its share becomes surplus. It is not passed on to the others.
- A consumer whose remaining demand comes from another supplier sits in that supplier's
  balancing group, and the shared energy moves between the groups as a transfer. The notice says
  that more complex arrangements are possible, but does not describe this one.

## 2. Results under §42c

20 members, 120 kWp, 14 synthetic summer days, seed 0, internal price 8 ct/kWh. The result is for
these 14 days and must not be scaled to a year.

| Allocation key | Shared kWh | Surplus kWh | Remaining supply kWh | Consumers € | PV owner € | Together € |
|---|---:|---:|---:|---:|---:|---:|
| Static, equal shares | 2,459 | 6,729 | 4,568 | 117.05 | 85.87 | 202.92 |
| By consumption in the quarter-hour | 2,822 | 6,366 | 4,204 | 134.34 | 98.55 | 232.89 |

**Where the value comes from.** Shared and other electricity carry the same network charge,
levies and electricity tax, so these cancel. What is left is the gap between the energy part of
the retail price (12 ct/kWh here, an assumption) and the market value of solar electricity
([4.508 ct/kWh for 2025][mw]). The market premium cancels too, because it is paid either way.

**The price must sit between those two.** Both sides gain only between 4.51 and 12.00 ct/kWh.
Below, the owner would rather sell elsewhere; above, the consumer pays more than for its other
supply.

| Internal price ct/kWh | Consumers € | PV owner € | Together € |
|---:|---:|---:|---:|
| 4 | 268.67 | -14.34 | 254.34 |
| 6 | 201.50 | 42.11 | 243.61 |
| **8** | 134.34 | 98.55 | 232.89 |
| 12 | 0.00 | 211.44 | 211.44 |
| 18 | -201.50 | 380.77 | 179.27 |

The total falls with the price because VAT is charged on it.

**The saving is fragile.** If the remaining supply costs 3.20 ct/kWh more (2.56 ct with the
static key), the consumers' saving is gone. §42c (6) no. 3 makes the operator warn about this,
and the [regulator's FAQ][faq] expects it too. Service fees for metering, balancing and billing
are not modelled and would come off the same margin.

**A lower network charge on shared energy** is not current law. If there were one, the total
would rise from 232.89 € at the full charge (8.5 ct/kWh, assumed) to 316.85 € at 6 ct and
518.35 € at zero.

![Internal price under §42c, and stability of the allocations under §42b](docs/figures/rec_sharing_benchmark.png)

## 3. Superseded results

The earlier version treated energy sharing as a parametric rule, with a network charge of 3 ct/kWh
on shared energy, an internal price of 18 ct/kWh and the fixed feed-in tariff. None of the three
matches §42c. These results are replaced:

| Earlier result | Status |
|---|---|
| Table "network charge on shared energy", consumers negative from 3 ct/kWh, break-even at 11 ct/kWh | **Superseded** by section 2. The break-even belonged to the old parameters |
| `results/p04_scenarios.parquet`, 660 scenarios | **Superseded, not rerun.** It sweeps the old network charge, and the script that wrote it is not in the repository. The P04 view of `dashboards/app.py` still shows the old sweep |
| `docs/figures/p04_sharing_2024.png`, `_2025.png`, `_2026.png` | **Not results.** `scripts/generate_all_figures.py` draws them from sine curves, not from the model |
| `docs/figures/rec_sharing_benchmark.png` | Redrawn on 2026-12-26 |
| §42b and game theory figures in the appendix | Rerun on 2026-12-26, unchanged |

## 4. The other regimes

| Regime | Rule used | Source |
|---|---|---|
| Mieterstrom | Supply in the same building or quarter without using the grid, with a surcharge on what is delivered and consumed | §21 (3) [EEG][21eeg], §48a [EEG][48a] |
| §42b building supply | Use in the same building without using the grid; quarter-hourly metering; per quarter-hour the smaller of generation and consumption is divided by an agreed key, capped at each consumer's own use | §42b (1) and (5) [EnWG][42b] |

The figures behind them:

- **Feed-in tariff 7.86 ct/kWh:** the rate for building PV up to 10 kW with partial feed-in,
  commissioned August 2025 to January 2026 ([regulator's rate tables][rates]). It is generous for
  the 120 kWp model plant: a single plant above 100 kW could not claim it at all
  (§21 (1) no. 1 [EEG][21eeg]). It is kept so that the earlier results stay comparable.
- **Mieterstrom surcharge 2.61 ct/kWh:** close to the rate up to 10 kW from August 2024 to January
  2025, 2.616 ct/kWh ([regulator's rate tables][rates]). Larger plants get less.
- **Electricity tax 2.05 ct/kWh:** §3 [StromStG][st3]. The model charges it in full under
  Mieterstrom and §42c. §9 (1) no. 3 b [StromStG][st9] exempts supply from plants up to 2 MW
  to final customers nearby, which §12b (3) [StromStV][sv12b] sets at 4.5 km, subject to
  conditions such as no further party in the supply chain (§12b (2)). Whether a sharing project
  with a service provider meets them is not examined here.
- **VAT 19 %:** §12 (1) [UStG][ust12]. A small business under §19 [UStG][ust19] charges none,
  which would raise the value; not modelled.
- **Retail price parts and internal prices:** assumptions, not statutory values.

## 5. BO4E export: not built

`bo4e` 202607.1.0 was checked on 2026-12-26. Its time series objects (`Lastgang`, `Zeitreihe`) can
hold quarter-hour values, and `Bilanzierung` ties a metering point to a balancing group. But the
package has no object or field for an allocation key, a sharing contract, or for which of two
suppliers a part of the draw belongs to; the words "sharing", "42b" and "42c" do not occur in its
code. The split is the whole content of this export, and it would only survive in free text. So
there is no export until the standard covers it.

## 6. Limits

- Load and PV profiles are synthetic, and the PV profile is a clear summer fortnight. The size of
  the gain is indicative only.
- Members differ in size and noise, hardly in the shape of their day. The correlation parameter
  therefore changes almost nothing, which
  `test_correlation_moves_the_distribution_not_the_total` records.
- Solar electricity is valued at one annual figure, not at the price of each quarter-hour.
- Members do not react to prices.
- The grid is a single power limit at the transformer. There is no feeder model.
- The conditions are checked on what the user enters. The model cannot know whether an entry is true.

**Planned earlier and never built:** multi-agent reinforcement learning, a community battery, a
feeder model with voltage limits, a rolling central controller, and the nucleolus. An earlier
version of this README described the multi-agent problem in detail (its section 6.3). No such code
or result ever existed, so the description was removed.

---

## Appendix: which split is stable?

Regime §42b, 14 days. A coalition of members is worth what it could gain by pooling its own PV
shares and consumption:

```
value  =  consumer saving  +  owner gain  =  s × shared kWh

s  =  grid price  −  charges on shared energy (with VAT)  −  VAT on the internal price
      −  export price  +  Mieterstrom surcharge
```

The internal price only moves value between consumers and owner. The test suite asserts the
identity for every mechanism. Each quarter-hour is a small linear programme whose resources the
members own, so this is a **linear production game** (Owen, 1975): a split that no group wants to
leave always exists, and the dual gives one directly. Where generation is scarce the value goes
to the PV owners, where consumption is scarce to the consumers.

At 12 members all 4,095 coalitions are checked. At 20 members the check samples 19,095, which can
refute stability but not prove it.

| Allocation | 12 members: blocking coalitions | Single members who would leave | Largest excess € | 20 members: blocking (sampled) |
|---|---:|---:|---:|---:|
| **Owen (core)** | **0 / 4,095** | 0 | 0.00 | 0 / 19,095 |
| Shapley value | 1,712 / 4,095 | 0 | 2.48 | 7,316 / 19,095 |
| Optimisation / market | 2,043 / 4,095 | 2 | 77.81 | 9,042 / 19,095 |
| Dynamic proportional | 2,042 / 4,095 | 2 | 79.16 | 9,047 / 19,095 |
| Static key | 3,019 / 4,095 | 2 | 104.61 | 13,373 / 19,095 |

- **The Shapley value is not in the core here**, but it misses narrowly: no member would leave
  alone, and no coalition gains more than 2.48 €.
- **"Better than no sharing" is the wrong test.** Every mechanism passes it. Measured against
  keeping one's own PV share, the two commercial members are underpaid by 27 to 38 € and would leave.
- **A static key creates no pooling gain.** Its total equals the sum of what members reach alone
  (260.82 €).

The game assumes that a leaving member takes its PV share along. `optimisation` and `market` are
theoretical comparisons: §42b (5) [EnWG][42b] also divides by an agreed key. Under §42c the same
game scales with `s`, but a single member supplying itself is not a sharing project, because
§42c (1) requires sharing with other final customers.

[42c]: https://www.gesetze-im-internet.de/enwg_2005/__42c.html
[42b]: https://www.gesetze-im-internet.de/enwg_2005/__42b.html
[20]: https://www.gesetze-im-internet.de/enwg_2005/__20.html
[msbg]: https://www.gesetze-im-internet.de/messbg/__2.html
[21eeg]: https://www.gesetze-im-internet.de/eeg_2014/__21.html
[48a]: https://www.gesetze-im-internet.de/eeg_2014/__48a.html
[st3]: https://www.gesetze-im-internet.de/stromstg/__3.html
[st9]: https://www.gesetze-im-internet.de/stromstg/__9.html
[sv12b]: https://www.gesetze-im-internet.de/stromstv/__12b.html
[ust12]: https://www.gesetze-im-internet.de/ustg_1980/__12.html
[ust19]: https://www.gesetze-im-internet.de/ustg_1980/__19.html
[n73]: https://www.bundesnetzagentur.de/DE/Beschlusskammern/BK06/BK6_81_GPKE_GeLi/Mitteilung_Nr_73/MitteilungNr73.html
[faq]: https://www.bundesnetzagentur.de/DE/Vportal/Energie/Energy_Sharing/start.html
[solar]: https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/ErneuerbareEnergien/Solaranlagen/start.html
[rates]: https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/ErneuerbareEnergien/EEG_Foerderung/Archiv_VergSaetze/start.html
[drs]: https://dserver.bundestag.de/btd/21/014/2101497.pdf
[mw]: https://www.netztransparenz.de/de-de/Erneuerbare-Energien-und-Umlagen/EEG/Transparenzanforderungen/Marktpr%C3%A4mie/Marktwert%C3%BCbersicht
