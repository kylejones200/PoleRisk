"""Compare failure probabilities, ageing and replacement lists. Writes results.json and a figure.

python compare.py fleet.csv
"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import polerisk as pr
from cnaim_reference import pof
from common import COSTS, WIND, poles_and_readings, read
from make_fleet import decay_band, make

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def run(f):
    poles, readings = poles_and_readings(f)
    return pr.assess(pr.load_poles(poles, 2026), WIND, readings)


def agreement(a, b):
    """Spearman correlation and shared share of the top tenth, with ties split at random."""
    n, k = len(a), len(a) // 10
    jitter = np.random.default_rng(0).random(n)
    top = [set(np.lexsort((jitter, -np.asarray(x)))[:k]) for x in (a, b)]
    return {"spearman": float(spearmanr(a, b)[0]), "top10": len(top[0] & top[1]) / k}


f = read(sys.argv[1])
fleet = run(f)
ours = fleet.table.pof_1yr.to_numpy()
ofgem, health = pof(f.age, f.decay_band)
shipped, _ = pof(f.age, f.decay_band, as_shipped=True)
out = {"poles": len(f)}

# 1. failure probability by condition
t = pd.DataFrame({"band": f.decay_band, "shell_in": f.shell_in.fillna(99), "polerisk": ours,
                  "ten_year": fleet.table.pof_10yr, "ofgem": ofgem, "shipped": shipped, "span": f.span_ft,
                  "category": f.category, "age": f.age})
print("\nMean yearly failure probability by decay band")
print(t.groupby("band")[["polerisk", "ofgem", "shipped"]].mean().round(5))
print("\nBy span, severe decay only")
print(t[t.band == "Very High"].groupby("span")[["polerisk", "ofgem"]].mean().round(4))
print("\nBy category, severe decay only")
print(t[t.band == "Very High"].groupby("category")[["polerisk", "ofgem"]].mean().round(4))
out["band"] = t.groupby("band")[["polerisk", "ofgem", "shipped"]].mean().to_dict("index")
out["distinct_cnaim_values"] = int(len(np.unique(ofgem.round(12))))
out["shipped_ratio_low_bands_age60plus"] = float(
    (ofgem / shipped)[(f.age >= 60) & f.decay_band.isin(["None", "No Significant Decay/Deterioration"])].mean())

# 2. same pole, same reading, three ages
rows = []
for s in (1.0, 0.90, 0.75, 0.50, 0.35):
    for age in (1, 25, 60):
        rows.append({"age": age, "strength": s})
g = pd.DataFrame(rows)
g = make(len(g)).drop(columns=["age", "strength", "decay_band"]).join(g)
g = g.assign(category="6.6/11kV Poles", length_ft=40.0, pole_class="4", span_ft=200, conductor_count=3,
             decay_band=decay_band(g.strength))
a = run(g).table
g["polerisk_1yr"], g["polerisk_10yr"] = a.pof_1yr, a.pof_10yr
g["ofgem_1yr"] = pof(g.age, g.decay_band)[0]
g["package_1yr"] = pof(g.age, g.decay_band, True)[0]
print("\nSame pole, same reading")
print(g[["strength", "decay_band", "age", "polerisk_1yr", "polerisk_10yr", "ofgem_1yr", "package_1yr"]]
      .round(5).to_string(index=False))
out["ageing"] = g[["strength", "age", "polerisk_1yr", "polerisk_10yr", "ofgem_1yr", "package_1yr"]].to_dict("records")

# 3. ranking on the same dollars
loss = f.consequence_usd.to_numpy(float) + COSTS.replace
ev = fleet.evaluate(COSTS)
best = ev[[c for c in ev if c.startswith("cost_")]].min(axis=1)
benefit = (ev.cost_wait - best).to_numpy()
out["rank"] = {
    "probability only": agreement(ofgem, ours),
    "probability only, ten year": agreement(ofgem, fleet.table.pof_10yr),
    "risk in dollars": agreement(ofgem * loss, ours * loss),
    "risk in dollars, ten year": agreement(ofgem * loss, fleet.table.pof_10yr * loss),
    "CNAIM risk against polerisk net benefit": agreement(ofgem * loss, benefit),
    "package as shipped, ten year risk": agreement(shipped * loss, fleet.table.pof_10yr * loss),
}
for name, cut in (("looser bands", (0.80, 0.60)), ("tighter bands", (0.90, 0.75))):
    alt = pof(f.age, decay_band(f.strength, *cut))[0]
    out["rank"][f"ten year risk, {name}"] = agreement(alt * loss, fleet.table.pof_10yr * loss)
print("\nRanking agreement")
print(pd.DataFrame(out["rank"]).T.round(3))
worst = pd.Series(np.array(["wait", "revisit", "inspect", "treat", "reinforce", "replace"])[
    ev[[f"cost_{x}" for x in ("wait", "revisit", "inspect", "treat", "reinforce", "replace")]].to_numpy().argmin(1)])
k = len(f) // 10
top = np.argsort(-(ofgem * loss), kind="stable")[:k]
out["action_on_cnaim_top10"] = worst.iloc[top].value_counts(normalize=True).round(3).to_dict()
print("\nWhat polerisk would do with CNAIM's riskiest tenth", out["action_on_cnaim_top10"])

# figure, one reference pole, age on x, one panel per reading
ages = np.arange(1, 81)
panels = [(1.00, "No loss found"), (0.75, "75% strength left"), (0.50, "50% strength left")]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, facecolor="white")
ink, soft, blue, orange, aqua = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams["font.family"] = "DejaVu Sans"
for ax, (s, title) in zip(axes, panels):
    h = make(80).assign(age=ages, strength=s, category="6.6/11kV Poles", length_ft=40.0, pole_class="4",
                        conductor_count=3, decay_band=decay_band(np.full(80, s)))
    short, long = (run(h.assign(span_ft=x)).table.pof_1yr for x in (120, 360))
    ax.fill_between(ages, short * 100, long * 100, color=blue, alpha=0.18, lw=0)
    mid = run(h.assign(span_ft=240)).table.pof_1yr
    ax.plot(ages, mid * 100, color=blue, lw=2, label="polerisk, 240 ft span (band is 120 to 360 ft)")
    ax.plot(ages, pof(ages, h.decay_band)[0] * 100, color=orange, lw=2, label="CNAIM as Ofgem wrote it")
    ax.plot(ages, pof(ages, h.decay_band, True)[0] * 100, color=aqua, lw=2, ls=(0, (4, 2)),
            label="CNAIM 2.1.4 R package")
    ax.set_yscale("log")
    ax.set_xlim(1, 80)
    ax.set_title(title, fontsize=11, color=ink, loc="left")
    ax.set_xlabel("Pole age, years", color=soft, fontsize=9)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=soft, labelsize=9, length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
axes[0].set_ylabel("Chance of failure in a year, log scale", color=soft, fontsize=9)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=soft)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("../docs/benchmark_cnaim.png", dpi=160)
json.dump(out, open("results.json", "w"), indent=1)
