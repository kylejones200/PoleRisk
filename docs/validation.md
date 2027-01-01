# Validation

## What has been checked

| Check | Source | Result |
|---|---|---|
| Permitted groundline moment, 35 ft class 5 pine | USDA RUS Bulletin 1724E-150 example | 43,783 ft-lb, exact |
| Wind moment on the same pole | Same | 2,192 ft-lb, exact |
| Groundline circumference, 12 class and length pairs | ANSI O5.1 Table 8 | Within 0.6 in |
| Share of poles decayed by age | Li et al. (2005) as quoted by Darestani and Shafieezadeh (2019) | Within 0.5 points, ages 30 to 60 |
| Variance of loss among decayed poles | Same | 0.12 against 0.11 at age 50, not fitted |
| Ten year failure chance | Monte Carlo of the same model, 300,000 poles | Within 6% |
| Rust against Python | 300 random poles | Expected costs agree to 0.2% |
| Budget optimizer | Exhaustive search on 12 random cases | True optimum always inside the stated gap |
| A worse reading never lowers the risk | Five methods, ages 1 to 80, readings from 10% to clean | Holds, apart from about 1% of wobble where ten year failure is already above 95% |
| Recovery of a wrong decay rate | Simulated fleet of 60,000 poles | Observed over expected falls from 3.09 to 1.02 |

Run `pytest`, `python validation/fragility.py` and `python validation/recovery.py` to repeat them.

## Fragility against a published study

Chance of failure at 150 mph for a 50 year old southern pine pole, 50 ft above ground, with 2 square metres of conductor. Published values are from Darestani and Shafieezadeh (2019).

| Class | Published | This package, study's strength model | This package, default ANSI strength |
|---|---|---|---|
| 1 | 0.15 | 0.16 | 0.11 |
| 2 | 0.24 | 0.23 | 0.13 |
| 3 | 0.35 | 0.35 | 0.20 |
| 4 | 0.48 | 0.55 | 0.35 |
| 5 | 0.62 | 0.75 | 0.58 |
| 6 | 0.75 | 0.90 | 0.80 |
| 7 | 0.82 | 0.97 | 0.93 |

Classes 1 to 3 agree closely. This package is more pessimistic for classes 4 to 7. The study's exact conductor layout could not be confirmed, so the comparison assumes all conductor area sits at the pole top. Default ANSI strengths are higher than the study's size adjusted strengths, which lowers risk for large poles.

## What has not been checked

**Observed failures.** No public data set with pole attributes, inspections and failures was available. Ergon Energy's failure records are published by the Australian Energy Regulator (document 5.2.02D, November 2024) but could not be retrieved for this release. They describe Australian hardwood poles, so they would need their own species strengths.

**Absolute level for uninspected old poles.** The default decay curves describe one study population. A utility with a working inspection program will usually see fewer failures than the default predicts. Fit first.

**Mean loss at high age.** The model follows the published mean loss among decayed poles within 0.12 from age 30 to 60, then runs low. At 70 it gives 0.69 against 0.90.

## Assumptions to replace with your own

These are defaults, not findings. None comes from a field audit.

| Assumption | Value | Where |
|---|---|---|
| Inspection error, in strength | Visual and sound and bore 0.34, resistograph 0.14, excavation and sonic 0.06 | `assess(methods=...)` |
| Chance of missing decay | 3% to 40% by method | `assess(methods=...)` |
| Share of misses that are total, with the rest understating the loss | 50% | `decay.TOTAL_MISS` |
| Strength scatter for species other than southern pine | 20% | `fiber_strength_cov` column |
| Spread of loss rate between poles | 30% | `DecayModel.rate_cov` |
| Share of poles damaged by something other than decay | 1 in 10,000 | `DecayModel.early_damage` |
| Life of treatment, reinforcement and replacement | 10, 15 and 50 years | `Costs` |
| Reinforcement restores full groundline strength | 1.0 | `Costs.reinforce_strength` |

NESC factors are the Rule 250B values for Grades B and C as quoted in secondary sources. Confirm them against the edition your jurisdiction has adopted.

## A property worth knowing

An old pole that was never inspected does not look much riskier for carrying a heavy load, provided it has carried that load for decades. Surviving is evidence of strength. Set `load_year` when attachments are newer than the pole, otherwise the model credits the pole with a test it never took.

## Sources

- ANSI O5.1, Wood Poles, Specifications and Dimensions
- USDA Rural Utilities Service, Bulletin 1724E-150, Unguyed Distribution Poles, Strength Requirements
- Darestani and Shafieezadeh (2019), Multi-dimensional wind fragility functions for wood utility poles, https://par.nsf.gov/servlets/purl/10100652
- Salman (2014), Age-dependent fragility and life-cycle cost analysis of timber and steel power distribution poles, https://core.ac.uk/download/151508331.pdf
- ASCE 7-16, Minimum Design Loads
