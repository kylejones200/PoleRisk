"""A plain trace for one pole, written so an engineer can redo it by hand."""
from __future__ import annotations

import numpy as np

from . import engine, loads, materials
from .hazard import WindHazard


def _spread(t):
    if t.pof_1yr > t.pof_1yr_high:
        return (f"Most poles like this one are far safer than that average. Nearly all of the risk "
                f"comes from the {t.prob_decayed:.0%} chance that decay has started. "
                "An inspection would settle which kind this is.")
    return (f"Given what is known about its condition, the one year chance lies between "
            f"{t.pof_1yr_low:.3%} and {t.pof_1yr_high:.3%} with 90% probability.")


_WORDS = {"wait": "Do nothing", "revisit": "Inspect later, then act", "inspect": "Inspect now, then act",
          "treat": "Treat", "reinforce": "Reinforce", "replace": "Replace"}


def _decision(a, i, costs):
    from .decisions import ACTIONS
    e = a.subset([i]).evaluate(costs).iloc[0]
    names = [n for n in ACTIONS if np.isfinite(e[f"cost_{n}"])]
    best = min(names, key=lambda n: e[f"cost_{n}"])
    out = ["", "## Decision", "",
           f"Over {costs.horizon_years} years the lowest expected cost is to **{_WORDS[best].lower()}**. "
           "This looks at the pole alone. A fleet budget may fund other poles first.", "",
           "| Action | Cash this year | Expected failure cost | Total expected cost |", "|---|---|---|---|"]
    out += [f"| {_WORDS[n]} | ${e[f'cash_{n}']:,.0f} | ${e[f'risk_{n}']:,.0f} | ${e[f'cost_{n}']:,.0f} |"
            for n in names]
    price, value = costs.tiers[e.method], e.value_of_inspection
    change, ceiling = e.chance_inspection_changes_action, e.value_of_perfect_information
    tool = e.method.replace("_", " ")
    out += ["", f"The best inspection for this pole is {tool} at ${price:,.0f}. Its result is worth "
            f"${max(value, 0):,.0f}. Even a perfect inspection could not be worth more than ${ceiling:,.0f}. "
            f"There is a {change:.0%} chance the result changes what should be done."]
    out.append("That is more than it costs, so inspecting beats acting blind." if value > price
               else "That is less than it costs, so an inspection now is not worth the trip.")
    return out


def explain(a, pole_id: str, costs=None) -> str:
    hit = np.flatnonzero((a.poles.pole_id == pole_id).to_numpy())
    if not len(hit):
        raise KeyError(f"no pole {pole_id!r}")
    i = int(hit[0])
    p, t = a.poles.iloc[i], a.table.iloc[i]
    from .fleet import coefficients
    cp, cw = (float(x[0]) for x in coefficients(a.poles.iloc[[i]]))
    m0 = float(materials.moment_capacity_ftlb(p.gl_circ_in, p.fiber_psi))
    hz = a.hazard if isinstance(a.hazard, WindHazard) else a.hazard[p.wind_zone]
    measured = "Record" if np.isfinite(p.original_circumference_in) else "Derived from class load, ANSI O5.1"
    source = "Record" if np.isfinite(p.fiber_strength_psi) else "ANSI O5.1"
    kind = " ".join(x for x in (f"class {p.pole_class}" if isinstance(p.pole_class, str) else "",
                                p.species if isinstance(p.species, str) else "wood pole") if x)
    out = [
        f"# Pole {pole_id}", "",
        f"**{t.pof_1yr:.3%} chance of wind failure in the next year.** "
        f"Over ten years the chance is {t.pof_10yr:.2%}.", "",
        _spread(t), "",
        "| Step | Value | Basis |", "|---|---|---|",
        f"| Pole | {p.length_ft:.0f} ft {kind}, set {p.install_year:.0f} | Record |",
        f"| Height above ground | {p.height_ft:.1f} ft | Length less {p.embedment_ft:.1f} ft embedment |",
        f"| Original groundline circumference | {p.gl_circ_in:.1f} in | {measured} |",
        f"| Fiber strength | {p.fiber_psi:.0f} psi, scatter {p.strength_cov:.0%} | {source} |",
        f"| Original moment capacity | {m0:,.0f} ft-lb | F C^3 / (32 pi^2) |",
        f"| Remaining strength | {t.strength_mean:.0%}, 90% range {t.strength_low:.0%} to {t.strength_high:.0%} "
        "| Decay model, inspections and survival to date |",
        f"| Wind moment on pole | {cp:.3f} V^2 ft-lb | ASCE 7, exposure {p.exposure} |",
        f"| Wind moment on wires | {cw:.3f} V^2 ft-lb | {p.conductor_count:.0f} conductors, {p.span_ft:.0f} ft span |",
    ]
    if p.static_moment_ftlb:
        out.append(f"| Steady moment | {p.static_moment_ftlb:,.0f} ft-lb | Record |")
    out += [
        f"| Gust that breaks it half the time | {t.breaking_gust_mph:.0f} mph | Capacity equals demand, wind square to line |",
        f"| Site gust, 10 and 100 year | {hz.speed(10):.0f} and {hz.speed(100):.0f} mph | Wind hazard supplied |",
    ]
    ins = a.inspections[a.inspections["row"] == i] if len(a.inspections) else a.inspections
    if len(ins):
        out += ["", "## Inspections used", "", "| Year | Method | Strength measured |", "|---|---|---|"]
        out += [f"| {r.year:.0f} | {r.method} | {'no loss found' if r.strength >= 0.999 else f'{r.strength:.0%}'} |"
                for r in ins.itertuples()]
    else:
        out += ["", "No inspection on record. Remaining strength rests on age alone."]
    if p.nesc_district and p.nesc_grade:
        new = "meets" if t.nesc_adequate_new else "**does not meet**"
        out += ["", "## Code check", "",
                f"As built, the pole {new} NESC Rule 250B transverse loading "
                f"for the {p.nesc_district} district at grade {p.nesc_grade}."]
        if len(ins) and bool(t.below_two_thirds):
            out.append("The latest measured strength is **below two thirds of the required strength**, "
                       "the level at which Table 261-1 calls for replacement or rehabilitation.")
        elif len(ins):
            out.append("The latest measured strength is above the two thirds level.")
    out += ["", "## Chance of failure at a given gust", "", "| Gust | At mean remaining strength |", "|---|---|"]
    med = m0 / np.sqrt(1 + p.strength_cov**2) * max(t.strength_mean, 1e-3)
    for v in (60, 80, 100, 120, 150):
        f = engine.failure_given_wind(v, med, cp, cw, p.static_moment_ftlb, cov_strength=p.strength_cov)
        out.append(f"| {v} mph | {float(f):.2%} |")
    if costs is not None:
        if not np.isfinite(p.consequence_usd):
            raise ValueError(f"pole {pole_id} needs consequence_usd before actions can be compared")
        out += _decision(a, i, costs)
    out += ["", f"Load scatter {loads.COV_LOAD:.0%}. Wind direction {a.direction}. "
            "Covers groundline bending under wind. It does not cover ice, guys, foundations, "
            "vehicle strikes or damage above ground."]
    return "\n".join(out) + "\n"
