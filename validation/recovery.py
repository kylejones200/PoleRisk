"""Can the tools find and fix a wrong decay rate?

This simulates a utility whose poles decay half again as fast as the published
average. The model starts with the published average, fails the calibration
test, learns from 4,000 random inspections, and is tested again on failures
over the following ten years. The data are simulated, so this tests the
method. It says nothing about any real fleet.
"""
import numpy as np
import pandas as pd

import polerisk as pr
from polerisk import fleet, loads, materials
from polerisk.decay import LI_B1, LI_B2

rng = np.random.default_rng(2026)
WORSE, N, YEAR = 1.5, 60_000, 2026
hazard = pr.WindHazard.from_return_periods({10: 76, 50: 90, 100: 96})

poles = pr.load_poles(pd.DataFrame({
    "pole_id": np.arange(N), "length_ft": rng.choice([35, 40, 45], N),
    "pole_class": rng.choice(["3", "4", "5"], N), "species": "southern pine",
    "install_year": YEAR - rng.integers(1, 66, N), "span_ft": rng.uniform(120, 300, N),
    "conductor_count": rng.integers(2, 5, N), "conductor_diameter_in": rng.uniform(0.3, 0.8, N)}), YEAR)

age = poles.age.to_numpy()
onset = (rng.random(N) / LI_B1) ** (1 / LI_B2) / WORSE
rate = 0.0415 * WORSE * np.exp(0.294 * rng.standard_normal(N) - 0.294**2 / 2)
s = np.sqrt(np.log1p(0.169**2))
r0 = materials.moment_capacity_ftlb(poles.gl_circ_in, poles.fiber_psi) \
    * np.exp(s * rng.standard_normal(N) - s**2 / 2)
cp, cw = fleet.coefficients(poles)
sl = np.sqrt(np.log1p(loads.COV_LOAD**2))


def strength(t):
    return np.clip(1 - rate * np.maximum(t - onset, 0), 0, 1)


def storm_season(t):
    v2 = np.maximum(hazard.quantile(rng.random(N)), 0) ** 2
    th = rng.random(N) * np.pi / 2
    m = v2 * np.hypot(cp * np.cos(th), cp * np.sin(th) + cw * np.sin(th) ** 2)
    return m * np.exp(sl * rng.standard_normal(N) - sl**2 / 2) > strength(t) * r0


standing = np.ones(N, bool)
for back in range(65, 0, -1):
    t = age - back + 0.5
    standing &= ~((t > 0) & storm_season(t))
failed = np.zeros(N, bool)
for y in range(10):
    failed |= standing & ~failed & storm_season(age + y + 0.5)

keep = np.flatnonzero(standing)
fleet_now = poles.iloc[keep].reset_index(drop=True)
fleet_now.attrs.update(poles.attrs)
look = rng.choice(len(keep), 4000, replace=False)
m = pr.METHODS["excavate"]
true = strength(age)[keep][look]
seen = true + m.sd * rng.standard_normal(4000)
# half of misses overlook everything, the rest understate the loss
believed = np.where(rng.random(4000) < 0.5, 1.0, true + (1 - true) * rng.random(4000))
as_missed = believed + m.sd * rng.standard_normal(4000)
seen = np.clip(np.where(rng.random(4000) < m.miss, as_missed, seen), 0, 1)
readings = pd.DataFrame({"pole_id": fleet_now.pole_id.to_numpy()[look], "year": YEAR, "method": "excavate",
                         "strength_remaining": seen})
fitted = pr.fit_decay(pr.assess(fleet_now, hazard, readings))
truth = pr.DecayModel(onset_b1=LI_B1 * WORSE**LI_B2, rate=0.0415 * WORSE)
print(f"true share decayed by age 50 {truth.onset_cdf(50):.2f}, loss rate {truth.rate:.3f} a year")
print(f"fitted                       {fitted.onset_cdf(50):.2f}, loss rate {fitted.rate:.3f} a year\n")

print(f"{len(keep):,} of {N:,} poles still standing, {failed[keep].sum():,} fail in the next ten years\n")
for name, decay in (("published average", pr.DecayModel()), ("fitted to inspections", fitted), ("true decay", truth)):
    c = pr.calibrate(pr.assess(fleet_now, hazard, decay=decay).table.pof_10yr, failed[keep])
    print(f"{name}\n  observed over expected {c.ratio:.2f}, 90% interval {c.ratio_low:.2f} to "
          f"{c.ratio_high:.2f}, ranking AUC {c.auc:.3f}")
    print(c.table[["poles", "mean_predicted", "observed_rate"]].round(4).to_string(index=False), "\n")
