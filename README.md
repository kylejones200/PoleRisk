# polerisk

Wood pole failure risk from structural mechanics, inspections and wind climate.

`polerisk` estimates the chance that wind breaks each wood pole in a fleet, updates that estimate with what inspectors find, and decides which poles to inspect, treat, reinforce or replace within a budget. Every number can be traced back to its inputs.

```bash
pip install polerisk
```

## Use it

```python
import polerisk as pr

poles = pr.load_poles("poles.csv", as_of_year=2026)
wind = pr.WindHazard.from_return_periods({10: 76, 50: 90, 100: 96})  # mph at your site

fleet = pr.assess(poles, wind, inspections="inspections.csv")

costs = pr.Costs(
    inspect={"visual": 20, "resistograph": 120, "sonic": 400},
    treat=90,
    reinforce=900,
    replace=4500,
)
plan = fleet.plan(budget=25_000, costs=costs)

plan.table                                    # one action per pole, best value first
print(fleet.explain("P0042", costs))          # the full case for one pole
```

`examples/quickstart.py` runs this on a made up fleet of 400 poles.

## How it works

**Strength.** ANSI O5.1 class, species and length give the original groundline bending strength. Shell rot and heart rot reduce it through the section modulus.

**Load.** Wind on the pole, conductors, communication cables and equipment gives the bending moment, using ASCE 7 exposure and the site's own wind climate.

**Decay.** Each pole starts to decay at an unknown age and then loses strength at an unknown rate. The starting point is a published inspection study. Inspections sharpen it, and so does the fact that the pole is still standing.

**Decisions.** For every pole the planner compares doing nothing, inspecting now, inspecting in a later year, treating, reinforcing and replacing. It values an inspection by simulating what each tool would report and what you would then do. It picks the best tool for each pole and states how far the whole plan can be from the true optimum.

## Calibrate it before you rely on it

The defaults come from published studies, not from your poles. Treat the first run as a ranking and a hypothesis. Then test it.

```python
fleet = pr.assess(poles_2016, wind, inspections=inspections_to_2016)
fleet = pr.assess(poles_2016, wind, inspections=inspections_to_2016, decay=pr.fit_decay(fleet))

check = pr.calibrate(fleet.table.pof_10yr, failed_2016_to_2026)
check.ratio, check.ratio_low, check.ratio_high   # observed over expected failures
```

`fit_decay` allows for the poles that fell before anyone could inspect them. Skipping that step leaves predictions far too low. In `validation/recovery.py` a simulated fleet decays 1.5 times as fast as the published average. Observed failures run 3.09 times the default prediction. After fitting to 4,000 inspections they run 1.02 times.

### Use your own inspection audit

The bundled inspection error rates are assumptions. Replace them, or add a tool, with results from your own re-inspections.

```python
audit = {"resistograph": pr.InspectionMethod(sd=0.09, miss=0.02)}
fleet = pr.assess(poles, wind, inspections="inspections.csv", methods=audit)
```

`sd` is the standard error of the remaining strength fraction. `miss` is the chance that the crew overlooks some or all of the decay.

## Input columns

Required pole columns are `pole_id`, `length_ft`, `pole_class`, `species`, `install_year`, `span_ft`, `conductor_count` and `conductor_diameter_in`.

| Optional column | Meaning |
|---|---|
| `consequence_usd` | Cost of a failure beyond replacing the pole. Needed for planning |
| `load_year` | Year the present attachments went on. Matters for joint use |
| `severity` | Speed of decay at this site relative to average. Soil moisture and climate zone enter here |
| `original_circumference_in` | Measured groundline size, used in place of the ANSI minimum |
| `top_circumference_in` | With the groundline size, stands in for `pole_class` |
| `fiber_strength_psi`, `fiber_strength_cov` | Together stand in for `species`, for timbers outside ANSI O5.1 |
| `comm_diameter_in`, `comm_height_ft` | Communication cable bundle |
| `equipment_area_ft2`, `equipment_height_ft` | Transformers and similar |
| `static_moment_ftlb` | Steady moment from angles or offset equipment |
| `nesc_district`, `nesc_grade` | Turns on the NESC Rule 250B check |
| `wind_zone`, `exposure` | Site wind, when it varies across the fleet |

Inspections need `pole_id`, `year`, `method` and either `strength_remaining`, `measured_circumference_in` or `shell_in`. Missing or impossible values are never filled in. `load_poles` lists every problem it finds.

Tables can be CSV, Parquet, pandas, Arrow, Polars or Spark.

## Limits

It covers groundline bending under wind. It does not cover ice combined with wind in the failure probability, guyed poles, foundation rotation, vehicle strikes, fire or damage above ground. Steel, concrete and composite poles are out of scope.

It has not been checked against observed failures from a real utility. [docs/validation.md](docs/validation.md) sets out what has been checked and what has not. [docs/benchmark_cnaim.md](docs/benchmark_cnaim.md) compares it with Great Britain's CNAIM standard.

The NESC check is a screening aid and does not replace a loading analysis by a licensed engineer.

## Development

```bash
pip install ".[dev]"    # needs a Rust toolchain
pytest
```

Build wheels with `python scripts/build_wheel.py`. Rust stores the build machine's folder names in compiled files, so a plain build would publish them. The script strips them and fails if any are left.

The calculation exists twice. `rust/` is the fast version and `engine.py` is the reference. The tests require them to agree.

MIT license.
