# polerisk against CNAIM

CNAIM is the Common Network Asset Indices Methodology, the health and risk standard that electricity distributors in Great Britain report under. This page scores one synthetic fleet of 100,000 wood poles with both models.

| | CNAIM v2.1 | polerisk 2.0 |
|---|---|---|
| **Modeling basis** | Health score from age and condition bands, then a fixed cubic curve set by the industry | Bending strength against the site's wind, with decay learned from inspections |
| **Geography and standards** | Great Britain, overseen by Ofgem. Wood, steel and concrete poles, and every other network asset | United States, ANSI O5.1 and NESC. Wood poles only |
| **Decision output** | Health and criticality bands, and risk in pounds | An action for each pole within a budget, and the value of inspecting first |
| **Runtime, 100,000 poles, 2 cores** | 1,038 s in the R package. 0.05 s when the same arithmetic is vectorised | 5.1 s to assess, 63 s more to plan |

**No real failures were used. This page shows where the models differ. It cannot show which one is right.**

## They measure different things

CNAIM counts condition based functional failures. For poles that includes a pole weak enough to need replacement within a set time, even though it is still standing. polerisk counts poles that wind breaks at the groundline. CNAIM should therefore give much higher numbers, and it does.

Ergon Energy in Queensland shows how far apart the two events are. It reports about 105 unassisted pole failures a year among 871,347 wood poles, close to 0.01%. It plans for 16,622 defective poles a year out of 981,665, close to 1.7%. The first is the kind of event polerisk predicts. The second is closer to what CNAIM predicts.

Compare the order of the poles and the shape of the curves. Do not compare the levels.

## Failure probability

![Yearly failure probability by age for three inspection results](benchmark_cnaim.png)

Mean yearly probability across the fleet, by CNAIM's decay band.

| Decay band | polerisk | CNAIM as Ofgem wrote it | CNAIM 2.1.4 R package |
|---|---|---|---|
| None | 0.011% | 0.88% | 0.05% |
| No significant | 0.015% | 1.14% | 0.11% |
| High | 0.072% | 2.56% | 2.56% |
| Very high | 0.253% | 5.68% | 5.68% |

**Load is the largest difference.** CNAIM has no load input for poles. Among very high decay poles, polerisk ranges from 0.04% at a 120 ft span to 0.61% at 360 ft. CNAIM gives 5.7% at both.

**Site makes no difference to a wood pole in CNAIM.** The altitude, coast and corrosion factors are all exactly 1 for wood, and all five voltage classes share one expected life and one curve. Across 100,000 varied poles CNAIM returned 26 distinct probabilities. polerisk does not read those site columns either. It takes site effects through `severity`, which this fleet leaves at 1.

## Ageing with the same reading

One 40 ft class 4 pole with a 200 ft span, given the same inspection result at three ages.

| Strength left | Age | polerisk, 1 year | polerisk, 10 years | CNAIM (Ofgem), 1 year |
|---|---|---|---|---|
| 100% | 1 | 0.001% | 0.01% | 0.81% |
| 100% | 25 | 0.002% | 0.03% | 0.81% |
| 100% | 60 | 0.013% | 0.13% | 1.01% |
| 90% | 1 | 0.001% | 0.01% | 0.81% |
| 90% | 25 | 0.002% | 0.06% | 0.81% |
| 90% | 60 | 0.018% | 0.24% | 1.72% |
| 75% | 1 | 0.008% | 0.2% | 1.72% |
| 75% | 25 | 0.022% | 3.9% | 1.72% |
| 75% | 60 | 0.064% | 4.6% | 4.05% |
| 50% | 1 | 0.20% | 50% | 4.48% |
| 50% | 25 | 0.13% | 48% | 4.48% |
| 50% | 60 | 0.17% | 41% | 7.91% |

In CNAIM, age matters until about 55 years, the expected life of a wood pole, and then stops. Two poles aged 55 and 80 with the same condition score the same.

In polerisk, a serious strength reading mostly replaces age. At 50% strength, poles aged 1, 25 and 60 carry similar risk. With a good reading age still counts, because an older pole is more likely to hide decay that the crew missed.

CNAIM is sometimes said to note a survivor bias for assets that pass 25 years. We did not find that in the parts of Ofgem's v2.1 text we read, or in the R package documentation. Ofgem does slow the forecast ageing of older assets, on the reasoning that an old asset with no known problems is likely to keep performing.

## Ranking on the same dollars

Both models used the same failure cost for each pole.

| Compared | Rank correlation | Shared top 10% |
|---|---|---|
| Probability, 1 year | 0.78 | 50% |
| Probability, polerisk over 10 years | 0.84 | 63% |
| Dollar risk, 1 year | 0.78 | 61% |
| Dollar risk, polerisk over 10 years | 0.76 | 54% |
| CNAIM dollar risk against polerisk net benefit of acting | 0.69 | 54% |

The models broadly agree on order. They share between half and two thirds of the worst tenth, and load accounts for much of the rest. Moving the cut points between decay bands changed the ten year dollar correlation to between 0.72 and 0.80.

For the tenth that CNAIM ranks riskiest, polerisk's cheapest action was to treat 35%, inspect 30%, reinforce 25%, leave 9% and revisit 1%. It chose to replace none, which follows from the example costs of $900 to reinforce and $4,500 to replace.

## Speed

Two core cloud machine. polerisk includes loading checks and inspection updates.

| Poles | CNAIM R package | CNAIM vectorised | polerisk assess | polerisk plan | polerisk peak memory |
|---|---|---|---|---|---|
| 10,000, 1 core | 210 s | 0.005 s | 1.0 s | 13 s | 191 MB |
| 100,000, 1 core | about 2,100 s, estimated | 0.05 s | 9.3 s | 125 s | 414 MB |
| 100,000, 2 cores | 1,038 s | | 5.1 s | 63 s | 406 MB |
| 500,000, 1 core | about 10,500 s, estimated | 0.25 s | 44 s | 627 s | 1,110 MB |
| 500,000, 2 cores | about 5,200 s, estimated | | 28 s | 363 s | 1,100 MB |

On 100,000 poles polerisk assesses 19,700 a second and the R package scores 96. R peaked at 178 MB in its largest process.

**This is a comparison of software, not of methods.** The R package accepts one pole per call and repeats its table lookups every time. CNAIM itself is simple arithmetic. Vectorised, it is about 100 times faster than polerisk.

## Two differences between the R package and Ofgem's text

We found these in CNAIM 2.1.4 for R. They belong to the package and not to the standard.

1. **One neutral condition factor is cut to a third.** `mmi()` treats a missing second factor as zero, so a single factor of 1.0 returns 0.33. A 60 year old pole with no condition data scores 1.83. Ofgem's own validation paper puts a pole past its expected life at the bottom of band HI3, a score of 5.5.
2. **The lower limit on health score is missing.** Ofgem treats any score at or below 4 as 4 when it computes probability. `pof_poles()` does not.

Together they make poles over 60 with little or no decay look about 13 times safer than the standard says. The main comparison here uses our own version of Ofgem's rules, in `benchmarks/cnaim_reference.py`. With both differences switched on, it matches the R package on all 10,000 test poles to 15 decimal places. Ofgem's text does not spell out the single factor case, so the first point rests on the validation paper.

## Where CNAIM is stronger

- It has regulatory approval and years of use across a whole industry.
- It reads pole top rot, lean and bird or animal damage. polerisk does not.
- It covers steel and concrete poles, and safety, environmental and network consequences with published reference costs.
- It is simple enough to check by hand.

## Where polerisk needs work

- **The age curves are jagged.** Single years can jump by up to about a factor of two for lightly loaded poles. That comes from the calculation grid and not from the physics.

This benchmark also exposed two faults, both fixed and covered by tests.

- A 1 year old pole measured at 30% strength was treated as sound, because decay could not explain it.
- A clean report on an old pole scored riskier than a 10% loss, because the model assumed a crew misses all of the decay or none. Crews can now also find some and understate the rest.

## How the inputs were mapped

Age, decay, site, span and voltage class were drawn independently, so this fleet is more varied than a real one. Strength comes from shell thickness on a hollow section. CNAIM describes its decay bands in words, so the cut points are ours. No loss is 99% strength or more, no significant decay is 85% or more, high is two thirds or more, and very high is below that. Observed conditions were left at CNAIM's default. Wind speeds are examples and not a real site.

## Repeat it

```bash
cd benchmarks
python make_fleet.py 100000 fleet.csv
Rscript bench_cnaim.R fleet.csv cnaim.csv 2
RAYON_NUM_THREADS=2 python speed.py polerisk fleet.csv
python compare.py fleet.csv
```

## Sources

- CNAIM v2.1, Ofgem, 1 April 2021, https://www.ofgem.gov.uk/sites/default/files/docs/2021/04/dno_common_network_asset_indices_methodology_v2.1_final_01-04-2021.pdf. Version 3.0 went to consultation in 2026 and is not covered here
- CNAIM validation exercise, Ofgem, https://www.ofgem.gov.uk/sites/default/files/docs/2016/01/appendix_2_validation_exercise.pdf
- CNAIM 2.1.4 for R, Utiligize, MIT license, https://github.com/Utiligize/CNAIM
- Ergon Energy pole replacement business case, January 2024, https://www.aer.gov.au/system/files/2024-02/Ergon%20-%205.4.01%20-%20Business%20Case%20Pole%20Replacements%20-%20January%202024%20-%20public.pdf
