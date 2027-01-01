import numpy as np
import pandas as pd
import pytest

import polerisk as pr
from polerisk import decay, engine, fleet, loads, materials
from .conftest import records


def seen(strength, year=2024, pole="p60", method="excavate"):
    return pd.DataFrame([dict(pole_id=pole, year=year, method=method, strength_remaining=strength)])


def pof(poles, hazard, ins=None, pole="p60", **k):
    t = pr.assess(poles, hazard, ins, **k).table.set_index("pole_id")
    return t.loc[pole]


def test_gumbel_recovers_inputs():
    true = pr.WindHazard(60, 8)
    h = pr.WindHazard.from_return_periods({t: float(true.speed(t)) for t in (10, 50, 300)})
    assert (h.location, h.scale) == pytest.approx((60, 8), rel=1e-6)


def test_risk_rises_with_age(make, hazard):
    t = pr.assess(make(), hazard).table
    # the few poles damaged from new fail first, hence the small allowance at age 0
    assert (np.diff(t.pof_1yr) > -5e-5).all() and t.pof_1yr.iloc[-1] > 50 * t.pof_1yr.iloc[0]
    assert (t.pof_10yr >= t.pof_1yr).all()


LOADS = pytest.mark.parametrize("change", [dict(span_ft=300), dict(pole_class=6),
                                    dict(conductor_diameter_in=0.9),
                                    dict(equipment_area_ft2=8, equipment_height_ft=28),
                                    dict(static_moment_ftlb=8000)])


@LOADS
def test_more_load_or_less_pole_raises_risk_at_known_condition(make, hazard, change):
    ins = seen(0.6, year=2026)
    assert pof(make(**change), hazard, ins).pof_1yr > pof(make(), hazard, ins).pof_1yr


@LOADS
def test_newly_added_load_raises_risk_without_inspection(make, hazard, change):
    assert pof(make(load_year=2026, **change), hazard).pof_10yr > \
        pof(make(load_year=2026), hazard).pof_10yr


def test_surviving_a_load_for_decades_is_evidence(make, hazard):
    assert pof(make(span_ft=300), hazard).pof_1yr < \
        pof(make(span_ft=300, load_year=2026), hazard).pof_1yr


def test_inspection_moves_risk_the_right_way(make, hazard):
    p = make()
    none, good, bad = (pof(p, hazard, i).pof_10yr for i in (None, seen(1.0), seen(0.5)))
    assert good < none < bad


def test_measured_strength_is_respected(make, hazard):
    t = pof(make(), hazard, seen(0.7, year=2026))
    assert t.strength_mean == pytest.approx(0.7, abs=0.06)
    assert t.strength_low < 0.7 < t.strength_high


def test_better_method_moves_belief_further(make, hazard):
    p = make()
    assert pof(p, hazard, seen(1.0, method="excavate")).pof_1yr < \
        pof(p, hazard, seen(1.0, method="visual")).pof_1yr


def test_old_clean_inspection_is_worth_less(make, hazard):
    p = make()
    assert pof(p, hazard, seen(1.0, year=2024)).pof_1yr < pof(p, hazard, seen(1.0, year=2005)).pof_1yr


def test_shell_measurement_matches_hand_value(make, hazard):
    p = make()
    ins = pd.DataFrame([dict(pole_id="p60", year=2026, method="excavate", shell_in=2.0)])
    a = pr.assess(p, hazard, ins)
    d = p.gl_circ_in[0] / np.pi
    assert a.inspections.strength[0] == pytest.approx(1 - ((d - 4) / d) ** 4)


def test_matches_monte_carlo(hazard):
    """The grid must agree with brute force simulation of the same model."""
    rng = np.random.default_rng(7)
    p = pr.load_poles(records([60], span_ft=300), 2026)
    a = pr.assess(p, hazard)
    n = 300_000
    d = decay.DecayModel()
    onset = (rng.random(n) / d.onset_b1) ** (1 / d.onset_b2)
    _, r, _ = d.nodes()
    rate = rng.choice(np.unique(r), n)
    mean = float(materials.moment_capacity_ftlb(p.gl_circ_in[0], 8000))
    s = np.sqrt(np.log1p(0.169**2))
    r0 = mean * np.exp(-s**2 / 2 + s * rng.standard_normal(n))
    cp, cw = (x[0] for x in fleet.coefficients(p))
    sl = np.sqrt(np.log1p(loads.COV_LOAD**2))
    alive = np.ones(n, bool)
    fails = []
    for year in range(70):
        # strength falls through the year, so use the middle of it
        f = np.clip(1 - rate * np.maximum(year + 0.5 - onset, 0), 0, 1)
        v = np.maximum(hazard.quantile(rng.random(n)), 0)
        th = rng.random(n) * np.pi / 2
        m = v**2 * np.hypot(cp * np.cos(th), cp * np.sin(th) + cw * np.sin(th) ** 2) \
            * np.exp(-sl**2 / 2 + sl * rng.standard_normal(n))
        broke = alive & (m > f * r0)
        if year >= 60:
            fails.append((broke.sum(), alive.sum()))
        alive &= ~broke
    ten = sum(f for f, _ in fails) / fails[0][1]
    assert a.table.pof_10yr[0] == pytest.approx(ten, rel=0.06)


def test_prior_matches_published_decay_statistics():
    d = decay.DecayModel()
    for age in (30, 40, 50, 60):
        share, mean, var = d.population(age)
        assert share == pytest.approx(decay.LI_B1 * age**decay.LI_B2, abs=0.005)
        assert mean == pytest.approx(decay.LI_A1 * age - decay.LI_A2, abs=0.12)
    assert d.population(50)[2] == pytest.approx(0.11, abs=0.02)


def test_outcome_probabilities_sum_to_one():
    p = decay.outcome_probabilities(np.linspace(0, 1, 11), pr.METHODS["excavate"])
    assert np.allclose(p.sum(-1), 1) and (p >= -1e-12).all()


def test_wind_zones_match_single_hazard(hazard):
    df = records()
    df["wind_zone"] = ["a", "b"] * 3
    calm = pr.WindHazard(45, 6)
    p = pr.load_poles(df, 2026)
    both = pr.assess(p, {"a": hazard, "b": calm}).table.pof_1yr
    assert np.allclose(both[::2], pr.assess(p, hazard).table.pof_1yr[::2])
    assert np.allclose(both[1::2], pr.assess(p, calm).table.pof_1yr[1::2])
    with pytest.raises(ValueError, match="no wind hazard"):
        pr.assess(p, {"a": hazard})


def test_bad_records_are_all_reported():
    df = records()
    df.loc[0, "species"] = "balsa"
    df.loc[1, "length_ft"] = np.nan
    df.loc[2, "install_year"] = 2030
    df.loc[4, "pole_id"] = "p50"
    with pytest.raises(pr.PoleDataError) as e:
        pr.load_poles(df, 2026)
    assert set(e.value.issues.column) == {"species", "length_ft", "install_year", "pole_id"}


def test_bad_inspections_are_reported(make, hazard):
    for bad in (seen(1.4), seen(0.5, pole="nope"), seen(0.5, year=1900), seen(np.nan)):
        with pytest.raises(pr.PoleDataError):
            pr.assess(make(), hazard, bad)


def test_two_thirds_flag_needs_a_measurement(make, hazard):
    p = make(span_ft=350)
    assert pr.assess(p, hazard).table.below_two_thirds.isna().all()
    t = pr.assess(p, hazard, seen(0.2)).table.set_index("pole_id")
    assert t.below_two_thirds["p60"] and t.below_two_thirds.drop("p60").isna().all()


def test_failure_given_wind_is_monotone():
    f = engine.failure_given_wind(np.arange(20, 250, 10), 70000, 0.7, 3.0)
    assert (np.diff(f) >= 0).all() and f[0] < 1e-4 and f[-1] > 0.99


def test_explain(make, hazard):
    a = pr.assess(make(), hazard, seen(0.5))
    text = a.explain("p60")
    assert "50%" in text and "76,800" in text
    with pytest.raises(KeyError):
        a.explain("nope")


def test_measured_poles_need_no_ansi_class_or_species(make, hazard):
    """The same pole described both ways gives the same risk."""
    ansi = make()
    df = records().drop(columns=["pole_class", "species"])
    df = df.assign(original_circumference_in=ansi.gl_circ_in, top_circumference_in=21,
                   fiber_strength_psi=8000, fiber_strength_cov=0.169)
    plain = pr.load_poles(df, 2026)
    a, b = pr.assess(ansi, hazard), pr.assess(plain, hazard)
    assert np.allclose(a.table.pof_1yr, b.table.pof_1yr)
    assert "wood pole" in b.explain("p60")
    df.loc[0, "fiber_strength_psi"] = np.nan
    with pytest.raises(pr.PoleDataError):
        pr.load_poles(df, 2026)


@pytest.mark.parametrize("age", [1, 5, 25, 60])
@pytest.mark.parametrize("strength", [0.3, 0.5, 0.7])
def test_a_low_reading_is_believed_at_any_age(make, hazard, age, strength):
    """Young poles cannot have rotted this far, but the pole is still weak."""
    t = pof(make([age]), hazard, seen(strength, 2026, f"p{age}"), f"p{age}")
    assert t.strength_mean == pytest.approx(strength, abs=0.09)


def test_young_and_old_poles_with_the_same_severe_reading_carry_similar_risk(make, hazard):
    young, old = (pof(make([a]), hazard, seen(0.35, 2026, f"p{a}"), f"p{a}").pof_1yr for a in (1, 60))
    assert 0.3 < young / old < 3


@pytest.mark.parametrize("method", sorted(pr.METHODS))
@pytest.mark.parametrize("age", [1, 10, 25, 60, 80])
def test_a_worse_reading_never_lowers_the_risk(make, hazard, method, age):
    """A clean report used to score riskier than a small defect."""
    s = np.r_[np.arange(0.1, 0.99, 0.02), 1.0]
    df = records([age]).loc[[0] * len(s)].assign(pole_id=[f"x{i}" for i in range(len(s))])
    ins = pd.DataFrame({"pole_id": df.pole_id.to_numpy(), "year": 2026, "method": method, "strength_remaining": s})
    t = pr.assess(pr.load_poles(df, 2026), hazard, ins).table
    for c in ("pof_1yr", "pof_10yr"):
        v = t[c].to_numpy()
        # above 95% the curve is flat and failure is all but certain either way
        ok = (v[1:] <= v[:-1] * 1.001 + 1e-9) | (v[:-1] > 0.95)
        assert ok.all(), (c, s[:-1][~ok])
    assert (np.diff(t.strength_mean) >= -1e-3).all()


def test_likelihood_and_outcomes_are_the_same_model():
    """Integrating the likelihood over a bin must give that bin's probability."""
    for m in pr.METHODS.values():
        for r in (0.05, 0.4, 0.83, 1.0):
            p = decay.outcome_probabilities(np.array(r), m)
            x = np.linspace(0.7, 0.8, 2001)
            f = decay.inspection_likelihood(x, r, m)
            assert p[8] == pytest.approx(((f[1:] + f[:-1]) / 2).sum() * (x[1] - x[0]), abs=1e-5)
            assert p[0] == pytest.approx(float(decay.inspection_likelihood(1.0, r, m)), abs=1e-5)
