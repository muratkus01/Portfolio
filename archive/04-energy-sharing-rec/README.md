# Project 04 · Energy Sharing and Allocation in Renewable Energy Communities

**Mechanism design and cooperative game theory for allocating shared renewable
generation, storage and flexibility across the members of a German energy community - under
`§42b EnWG` collective building supply, `§21 EEG` Mieterstrom, and the energy-sharing rules
being transposed from RED II.** Multi-agent reinforcement learning was planned as a later
rung and was not built (section 0).

## 0. Implementation status

Community profiles, four allocation mechanisms, four legal regimes, three-perspective
settlement, and a **cooperative game module** (Shapley value, Owen core allocation, exhaustive
core check) implemented. 41 tests pass.

```bash
pip install -e ".[dev]" && python -m pytest tests/ -q
python -m rec.cli mechanisms   # the four allocation families
python -m rec.cli regimes      # individual / Mieterstrom / §42b / energy sharing
python -m rec.cli policy       # RQ5: charges on shared energy, three perspectives
python -m rec.cli game         # Shapley, Owen, and which allocations are stable
python -m rec.cli correlation  # how much benefit is a profile-generator artefact
```

### One identity organises everything

Three parties see a shared kWh differently. The consumer saves the gap between the grid price
and what it pays for shared energy. The PV owner earns the internal price instead of the
feed-in tariff. The state collects charges and VAT. With all three on the same footing:

```
coalition value  =  consumer saving  +  owner gain  =  s × shared kWh

s  =  p_grid  −  (network charge + levies + tax) × (1 + VAT)  −  internal price × VAT
                 −  p_export  +  Mieterstrom surcharge
```

The internal price is a transfer between consumers and the owner. It splits the value; it
does not create it. `s` alone decides whether sharing is worth doing, and the test suite
asserts the identity for every mechanism.

### RQ5: the network charge on shared energy (20 members, 14 days, `energy_sharing` regime)

| Charge €/kWh | s €/kWh | Coalition € | Consumers € | Owner € | Consumers worse off | Owen min payoff € |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000 | 0.131 | 370.13 | +83.96 | 286.17 | 0 | 4.70 |
| 0.020 | 0.107 | 302.96 | +16.79 | 286.17 | 0 | 3.84 |
| **0.030** | 0.095 | 269.38 | **−16.79** | 286.17 | **20** | 3.42 |
| 0.050 | 0.072 | 202.21 | −83.96 | 286.17 | 20 | 2.57 |
| 0.085 | 0.030 | 84.67 | −201.50 | 286.17 | 20 | 1.07 |
| **0.110** | **0.000** | 0.71 | −285.46 | 286.17 | 20 | 0.01 |

Consumers turn negative between 0.02 and 0.03 €/kWh: at the default internal price of
0.18 €/kWh the shared price overtakes the grid price there. The community as a whole keeps
creating value up to a **break-even charge of 0.110 €/kWh**, derived in closed form by
`game.break_even_network_charge`. The gap between the two thresholds is a **settlement
failure, not a value failure**. The Owen core allocation keeps every member above what they
could achieve alone right up to break-even; above it, no settlement can help.

![Renewable Energy Community Cooperative Game Benchmarks](docs/figures/rec_sharing_benchmark.png)

### Stability: which allocations would members actually accept?

The community is a **linear production game** (Owen, 1975): each quarter-hour the coalition
solves `max min(generation, consumption)` with resources its members own additively. Such games
always have a non-empty core, and the dual of the grand coalition's programme gives a core
allocation constructively. In a step where generation is scarce, the value goes to the PV
owners; where consumption is scarce, it goes to the consumers. That is also the easiest rule to
explain to a member.

`§42b` regime, 14 days. At 12 members all 4,095 coalitions are checked exactly; at 20 members
the core check samples 19,095 coalitions, which can refute core membership but not prove it.

| Allocation | 12 members: blocking coalitions | Single members who would leave | Largest excess € | 20 members: blocking (sampled) |
|---|---:|---:|---:|---:|
| **Owen (core)** | **0 / 4,095** | 0 | 0.00 | 0 / 19,095 |
| Shapley value | 1,712 / 4,095 | 0 | 2.48 | 7,316 / 19,095 |
| Optimisation / market | 2,043 / 4,095 | 2 | 77.81 | 9,042 / 19,095 |
| Dynamic proportional | 2,042 / 4,095 | 2 | 79.16 | 9,047 / 19,095 |
| Static key | 3,019 / 4,095 | 2 | 104.61 | 13,373 / 19,095 |

Three findings:

- **The Shapley value is not in the core here**, but it misses narrowly: no member would leave
  alone, and no coalition gains more than 2.48 €. Fair by its axioms, nearly stable in practice.
- **Individual rationality is the wrong test.** Every mechanism leaves every member better off
  than *no sharing at all*. Measured against keeping one's own PV share and self-consuming it,
  the two commercial members are underpaid by 27 to 38 € (standalone value about 74 €, paid 36
  to 48 €; Owen pays them 95 to 98 €) and would leave on their own. A flat
  internal price pays PV ownership evenly and underpays the members whose daytime demand
  absorbs the surplus.
- **A static key creates no pooling surplus at all.** Its total equals the sum of standalone
  values exactly (260.82 €), because each member receives only what its own share could have
  covered. `test_static_key_creates_no_pooling_surplus` asserts it.

The game assumes a leaving member takes its PV ownership share with it. If the legal form does
not allow that, the weaker no-sharing counterfactual is the right one, and the mechanisms pass.

### Two corrections to the previous version of this section

The earlier table reported a "community total" that counted export revenue as the community's
but treated internal-price payments to the PV owner as money leaving the community. That mixed
two perspectives, made the internal price look like a real cost, and produced a claim that the
static key beats the adaptive mechanisms. It does not: correctly accounted, the static key is
the worst of the four (417 € against 479 € at 20 members). Separately, the Mieterstrom
surcharge was credited on *exported* kWh; under `§21(3) EEG` it is paid on energy supplied to
tenants, so it now attaches to shared kWh.

> **Limitation, asserted in the test suite so it cannot be quietly forgotten.** The
> inter-member correlation parameter currently changes neither the total nor the distribution
> materially, because member benefit is dominated by member *size* (1,800 to 25,000 kWh/a) and
> inter-member variation is modelled as multiplicative noise around a shared daily shape. Real
> heterogeneity is in the *shape*: shift workers, empty daytime flats, a bakery starting at
> 04:00. That does change overlap with PV. Until per-member shapes are fitted from the measured
> HTW Berlin profiles, any claim about the *size* of the community benefit from this generator
> is indicative only. `test_correlation_moves_the_distribution_not_the_total` will fail loudly
> the day that changes.

**Not yet built:** the PettingZoo multi-agent environment with individually rational members
(the obedience gap, H3), the nucleolus, and the pandapower LV feeder model. The current feeder
check is a transformer-level flow limit.

---

| | |
|---|---|
| **Status** | **Mechanisms, regimes, settlement and cooperative game analysis implemented** · multi-agent RL not yet built |
| **Method** | Allocation mechanism comparison + cooperative game theory; cooperative multi-agent RL (PettingZoo) planned, not built |
| **Actors** | 20-200 members: households, small commercial, shared PV, shared battery, heat pumps, wallboxes |
| **Resolution** | 15 min |
| **Key question** | Not "how much can a community save?" but "**how should the savings be allocated, and does the allocation rule change the physics?**" |

---

## 1. Background and motivation

Energy communities are usually evaluated on a single number: the collective self-consumption
rate, or the aggregate saving relative to individual supply. That framing hides the two
questions that actually determine whether a community works.

**First: the allocation rule is not neutral.** How shared PV output is attributed to members
determines each member's *price signal*, and therefore their behaviour. A static allocation
key gives members no incentive to shift load into surplus hours. A dynamic proportional key
rewards consumption whenever the community is in surplus - including when that is collectively
useless. An optimisation-based allocation can be collectively efficient but arbitrary from an
individual member's point of view, and may be unstable in the game-theoretic sense: a member
who is worse off than they would be alone will leave. **The allocation rule feeds back into
the physical operation of the community**, which is exactly the coupling that single-number
evaluations miss.

**Second: the legal form determines what is possible.** Germany offers several distinct
routes - Mieterstrom under `§21(3) EEG`, collective building supply under `§42b EnWG`
(introduced by *Solarpaket I* in 2024), citizen energy companies under `§3 Nr. 15 EEG` - and
broader energy sharing across the public grid has been the subject of successive EnWG
amendment drafts transposing RED II Article 22 and IEMD Article 16. Each route implies
different metering, supplier obligations, levy treatment and network-charge exposure.

This project is therefore designed to be **robust to the legal outcome**: it implements
several candidate legal/allocation regimes on the same physical and behavioural substrate and
compares them, so the results remain valid whichever variant is finally in force.

---

## 2. Regulatory context

| Route | Legal basis | Modelled characteristics |
|-------|-------------|--------------------------|
| **Individual supply** (reference) | - | Each member independently supplied; PV self-consumption only behind their own meter |
| **Mieterstrom** | `§21(3) EEG` | Landlord-operated supply to tenants in the same building, Mieterstrom surcharge, full supplier obligations, on-site generation only |
| **Gemeinschaftliche Gebäudeversorgung** | `§42b EnWG` (*Solarpaket I*, 2024) | Lighter-weight building-level sharing without full supplier obligations; allocation of on-site generation among building units |
| **Energy sharing across the grid** | RED II Art. 22 / IEMD Art. 16; German transposition via EnWG amendments | Members at different connection points share generation; **modelled parametrically** over the plausible design space (network-charge treatment, levy treatment, geographic scope, allocation timing) because the enacted detail is decisive and was still in motion |
| **Bürgerenergiegesellschaft** | `§3 Nr. 15 EEG` | Privileged status, tendering exemptions under conditions - relevant to community-owned generation assets |

**Design consequence.** Everything regulatory is a configuration switch: whether network
charges apply to shared energy, whether levies and electricity tax are due, whether allocation
is settled per quarter-hour or per billing period, and whether the community may span multiple
connection points. Sensitivity to these switches is a **primary result**, not a caveat - this
is the deliverable most useful to a policymaker.

---

## 3. Scope and objectives

### In scope

- A 15-minute community model: individual member loads, shared and individually-owned PV, a
  shared battery, controllable devices (heat pumps, wallboxes) under `§14a EnWG`.
- **Four allocation mechanism families**, evaluated on identical physics:
  1. **Static keys** - fixed shares by ownership, consumption or unit size.
  2. **Dynamic proportional** - pro-rata by instantaneous consumption within each quarter-hour.
  3. **Optimisation-based** - a central optimiser allocating to maximise collective welfare,
     with the surplus redistributed by a chosen rule.
  4. **Market-based** - an internal price (peer-to-peer or a community clearing price) to
     which members respond.
- **Cooperative game analysis** of the resulting payoff allocations: individual rationality,
  stability (core membership), and comparison with Shapley-value and nucleolus benchmarks.
- **Cooperative multi-agent RL** (planned, not built) where members are individually rational agents responding to
  the price signal the mechanism gives them - the feedback loop above.
- Grid-awareness: a low-voltage feeder model so that "shared" energy respects real network
  limits rather than being a pure accounting exercise.

### Out of scope

- Blockchain-based settlement. The technical settlement layer is not the research question,
  and the accounting can be done with a database.
- Detailed billing-system and metering-code implementation.
- Community formation, governance and financing structures (relevant, but not a modelling
  problem).
- Cross-community trading.

### Objectives

1. Quantify the collective benefit of each legal route relative to individual supply, under
   consistent physical and behavioural assumptions.
2. Show, and measure, how the **allocation rule changes the physical operation** of the
   community - the coupling that single-number studies miss.
3. Determine which mechanisms produce **stable** allocations (no member better off leaving)
   and how much collective efficiency stability costs.
4. Establish whether decentralised learned response outperforms centralised optimisation when
   members are individually rational rather than obedient.
5. Deliver a policy-facing sensitivity analysis over the energy-sharing design parameters
   still open in German transposition.

---

## 4. Research questions and hypotheses

| # | Research question | Hypothesis |
|---|-------------------|-----------|
| RQ1 | How much does the allocation rule change *physical* community operation, not just the split of benefits? | H1: Materially. Dynamic proportional allocation induces consumption at times that are collectively wasteful; market-based allocation aligns individual and collective incentives best |
| RQ2 | Which mechanisms produce stable (core) allocations? | H2: Optimisation-based allocation with Shapley-style redistribution is stable but computationally heavy and hard to explain; simple proportional rules are explainable but frequently leave at least one member worse off than going alone |
| RQ3 | Does the collective benefit survive individually-rational behaviour? | H3: A substantial share of the "potential" benefit reported in the literature assumes obedient members and does not survive; the gap is the project's headline number |
| RQ4 | Do network constraints bind? | H4: In dense LV feeders with shared PV and heat pumps, yes - and accounting-only studies therefore overstate feasible sharing |
| RQ5 | How sensitive is everything to the network-charge and levy treatment of shared energy? | H5: Decisive. The viability of grid-spanning energy sharing is essentially a function of this single policy choice |

---

## 5. System architecture

```mermaid
flowchart TB
    subgraph MEM["Members (agents 1..N)"]
        M1["Household<br/>load · PV · HP · EV"]
        M2["Household<br/>load only"]
        M3["Small commercial<br/>daytime load"]
    end

    subgraph SHARED["Community assets"]
        SPV["Shared PV"]
        SBAT["Shared battery"]
    end

    MECH["Allocation mechanism<br/>static key · dynamic proportional<br/>optimisation-based · market-based"]

    subgraph LEGAL["Regulatory regime (switchable)"]
        L1["§42b EnWG building supply"]
        L2["§21 EEG Mieterstrom"]
        L3["Energy sharing (parametric)"]
        L4["Network charges · levies · tax treatment"]
    end

    GRID["LV feeder model<br/>pandapower · voltage & thermal limits"]

    SET["Settlement<br/>per-member bills · community surplus · residual supply"]

    GAME["Cooperative game analysis<br/>individual rationality · core · Shapley"]

    MEM -->|consumption & flexibility| MECH
    SHARED -->|generation & storage| MECH
    LEGAL --> MECH
    MECH -->|price signal / allocated volume| MEM
    MECH --> GRID
    GRID -->|feasible flows| SET
    MECH --> SET
    SET --> GAME
    GAME -.->|"stability feedback:<br/>would a member leave?"| MECH
```

The dashed feedback edge is the point of the project: mechanisms are evaluated not only on
efficiency but on whether the community they produce is one that holds together.

---

## 6. Problem formulation

### 6.1 Allocation mechanisms

For each quarter-hour `t`, shared generation `G(t)` must be allocated across members `i` with
consumption `c_i(t)`, producing allocated volumes `α_i(t)` with `Σ_i α_i(t) ≤ G(t)`.

| Mechanism | Rule | Incentive property |
|-----------|------|--------------------|
| **Static key** | `α_i(t) = k_i · G(t)`, `k_i` fixed by ownership/size | No temporal incentive; simple, explainable, common in practice |
| **Dynamic proportional** | `α_i(t) = G(t) · c_i(t) / Σ_j c_j(t)` | Rewards consuming during surplus - including collectively useless consumption |
| **Optimisation-based** | Central welfare-maximising allocation, surplus redistributed by a chosen rule | Efficient; individually opaque; stability depends on the redistribution rule |
| **Market-based** | Internal clearing price `p(t)`; members bid demand curves | Aligns incentives if the price is right; requires members (or their agents) to bid |

### 6.2 Member agent problem

Each member solves their own cost-minimisation over their own flexibility (battery, heat
pump, wallbox, shiftable load), given the price/allocation signal the mechanism produces and
their own comfort constraints. **Members are individually rational, not obedient** - this is
the crucial modelling choice, and it is what separates this project from the standard
community-optimisation study.

### 6.3 Multi-agent MDP (planned, not built)

| Element | Definition |
|---------|-----------|
| **Agents** | One per member with flexibility, plus a community operator agent controlling the shared battery |
| **State (per member)** | Own load forecast, own device states, allocated volume history, internal price signal, calendar features, own `§14a` status |
| **Action** | Own device setpoints (heat pump, wallbox, home battery); under the market mechanism, additionally a demand bid |
| **Reward** | Own net bill for the step (individual rationality by construction), plus own comfort penalties |
| **Global constraint** | LV network limits enforced centrally by the safety layer; the mechanism may not allocate what the feeder cannot carry |
| **Training** | Centralised training with decentralised execution (CTDE); PettingZoo API |
| **Evaluation** | Both collective welfare and the **per-member distribution** - including the worst-off member, which is what determines whether the community survives |

### 6.4 Cooperative game analysis

For a community `N`, the value `v(S)` of each coalition `S ⊆ N` is computed by optimising that
coalition alone. From this: check **individual rationality** (`x_i ≥ v({i})` for all members),
test **core membership** of the realised allocation, and compare against the **Shapley value**
and, where computable, the **nucleolus**. For large `N` the full characteristic function is
intractable, so sampling-based Shapley estimation and coalition-structure restrictions
(building- or feeder-level sub-coalitions, which are the realistic exit options anyway) are
used, with the approximation error reported.

---

## 7. Data requirements

| Data | Purpose | Source | Resolution | Status |
|------|---------|--------|-----------|--------|
| Individual household loads | Member heterogeneity - the driver of sharing value | **HTW Berlin** 74 measured German profiles; synthetic expansion preserving inter-member correlation | ≤ 1 min → 15 min | Open |
| Small commercial loads | Complementary daytime profiles | BDEW SLP G0-G6; measured where available | 15 min | Open |
| PV generation | Shared and individual generation | DWD + `pvlib`; PVGIS | 15 min | Open |
| Heat demand & COP | Heat-pump flexibility | **When2Heat**; VDI 4655 | Hourly → 15 min | Open (CC BY 4.0) |
| EV sessions | Wallbox flexibility | ACN-Data / ElaadNL re-weighted with German mobility data (shared with Project 03) | Per session | Open |
| Prices | Residual supply and internal pricing reference | SMARD / ENTSO-E; dynamic tariff structure | 15 min | Open |
| Network charges, levies, tax | Regime comparison - the decisive parameters | DSO price sheets; BNetzA; EEG/StromStG levy rules | Annual | Open |
| Mieterstrom surcharge | `§21 EEG` route | Published EEG values | Annual | Open |
| LV network topology | Physical feasibility of sharing | **SimBench** German LV benchmark networks; pandapower | - | Open |
| Building/unit structure | Community composition archetypes | Census/building statistics; constructed archetypes | - | Constructed |

**Correlation matters more than realism here.** A community's value comes from the
*complementarity* of its members' profiles. Synthetic profiles that are independent draws
overstate that complementarity badly. The synthesis procedure therefore preserves the
empirical inter-household correlation structure from the measured HTW profiles, and the
sensitivity of results to that correlation is an explicit ablation.

---

## 8. Baselines and evaluation

| Rung | Instantiation |
|------|--------------|
| **B0** | Individual supply - every member separately supplied, PV self-consumption behind their own meter |
| **B1** | Static-key sharing with passive members (no behavioural response). **Validation gate** and the realistic status quo |
| **B2** | Perfect-foresight central optimisation of the entire community as a single entity - the collective ceiling, ignoring individual rationality |
| **B3** | Rolling-horizon central MPC with realistic forecasts, obedient members |
| **MARL** | Individually-rational learning agents responding to each mechanism (planned, not built) |

**Primary KPIs:** collective annual cost (€/a) and, equally weighted in reporting, the
**per-member distribution** - median, worst-off member, and the count of members worse off
than under individual supply. **Physical:** collective self-consumption and self-sufficiency,
shared-battery cycles, network constraint violations (must be 0), curtailment.
**Game-theoretic:** individual rationality satisfied (yes/no per member), core membership,
distance from the Shapley allocation.

Ablations: mechanism family (the central comparison); legal regime (`§42b` / Mieterstrom /
parametric energy sharing); network-charge and levy treatment of shared energy; member
obedience (obedient vs. individually rational - the H3 test); community size and composition;
inter-member load correlation; network constraints on/off; `§14a` module choice.

---

## 9. Deliverables

1. An open German energy-community simulator with the four allocation mechanism families,
   switchable legal regimes and an LV network layer - reusable independently of the RL work.
2. A quantified comparison of allocation mechanisms on **both** efficiency and stability.
3. The **obedience gap**: how much of the community benefit reported in the literature
   survives individually-rational members.
4. A policy-facing sensitivity analysis over the open German energy-sharing design parameters
   - the deliverable most directly useful outside academia.
5. A practical recommendation on mechanism choice for community operators, trading off
   efficiency, stability and explainability.

---

## 10. Work packages and roadmap

| WP | Content | Depends on | Output |
|----|---------|-----------|--------|
| WP1 | Member profile synthesis preserving empirical correlation; community archetypes | - | `data/processed`, archetypes |
| WP2 | Community physical model: members, shared PV/battery, devices; LV feeder via pandapower | WP1 | `src/model` |
| WP3 | Regulatory/settlement module: `§42b`, Mieterstrom, parametric energy sharing, charges & levies | - | `src/market` |
| WP4 | The four allocation mechanisms behind one interface | WP3 | `src/mechanisms` |
| WP5 | B0 individual supply, B1 static-key passive sharing + **validation gate** | WP2, WP3 | Validation report - **gate** |
| WP6 | B2 perfect-foresight central optimisation, B3 central MPC | WP2, WP4 | `src/baselines` |
| WP7 | PettingZoo multi-agent environment + central network safety layer | WP2, WP4 | `src/envs`, `src/safety` |
| WP8 | CTDE multi-agent training across mechanisms | WP7 | Trained agents |
| WP9 | Cooperative game analysis: coalition values, IR, core, Shapley estimation | WP6, WP8 | `src/game` |
| WP10 | Evaluation, policy sensitivity analysis, report | WP8, WP9 | `reports/` |

---

## 11. Assumptions and limitations

| Dimension | Core Assumption | Engineering Justification and Reference | Modeling Limitation and Impact |
|---|---|---|---|
| **Physical** | Aggregated rooftop PV (30-120 kWp) and residential loads (6-30 members) on a low-voltage distribution feeder; physical power balance enforced at distribution substation. | Reflects typical European Renewable Energy Community (REC) topologies (SimBench German LV benchmark). | Omits distribution line thermal constraints and voltage rise (Q-U) limits at high PV penetration. |
| **Market** | Internal peer-to-peer (P2P) clearing via cooperative game theory (Owen core, Shapley value); external retail grid import and wholesale export at statutory rates. | Aligns with axiomatic fairness literature in energy sharing and cooperative economics; proves core stability. | Assumes costless internal transaction accounting without commercial platform billing overhead. |
| **Data** | Multi-household empirical demand profiles (HTW Berlin / CREST) with preserved spatio-temporal diversity; Open-Meteo local solar irradiance. | Captures realistic coincidence factors and diversity benefits without artificial demand synchronization. | Extreme correlation shifts (e.g. widespread heat pump adoption) could alter daytime self-consumption ratios. |
| **Regulatory** | German EnWG Section 42b collective building supply and EU RED II Article 22 energy sharing framework; parametric local network charge discounts. | Models statutory provisions for local energy sharing across public distribution feeders. | Note on behavioral modeling: obedient_members is declared for planned behavioral extensions (elastic demand response and non-compliance bounds) and is not yet implemented in the core solver. |

### Operational Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| The legal framework for energy sharing changes | The regime is parametric by design; sensitivity to it is a headline result rather than a threat |
| Synthetic member profiles overstate complementarity | Correlation structure preserved from measured profiles; sensitivity to correlation is an explicit ablation |
| Real members are neither obedient nor perfectly rational | Both extremes are modelled and reported as bounds; behavioural realism is named as the principal open limitation |
| MARL non-stationarity and training instability | CTDE, ≥ 5 seeds with IQR reporting, and centralised MPC as an upper reference throughout |
| Shapley computation intractable at scale | Sampling-based estimation with reported error; realistic coalition structures rather than all 2^N |
| SimBench networks are synthetic | Results stated as conditional on the network; multiple feeders used to show the range |

---

## 12. Repository structure

Follows [`../../templates/project-template/`](../../templates/project-template/), with an
additional `src/mechanisms/` and `src/game/`. Conventions in
[`../../docs/05-tech-stack.md`](../../docs/05-tech-stack.md).

---

## 13. References

- RED II (EU 2018/2001) Art. 22; IEMD (EU 2019/944) Art. 16; `§42b EnWG`; `§21(3) EEG`;
  `§3 Nr. 15 EEG` - see [`../../docs/01-german-market-regulatory-primer.md`](../../docs/01-german-market-regulatory-primer.md).
- SimBench German benchmark distribution networks; pandapower.
- The energy-community and peer-to-peer trading literature, and cooperative game theory
  applied to energy coalitions - against which this project's contribution is the explicit
  coupling between allocation rule, individual rationality and physical operation.

---

## 14. Collaboration

Most valuable contributions: measured data from an operating German energy community or
Mieterstrom project (especially member-level, ≤ 15-minute); a review of the `§42b` settlement
modelling by someone who has implemented it; and LV feeder data with measurements. Enquiries
via the issue tracker.
