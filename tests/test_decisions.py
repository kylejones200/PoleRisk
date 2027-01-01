import itertools

import numpy as np
import pandas as pd
import pytest

import polerisk as pr
from polerisk import native
from polerisk.decisions import ACTIONS, optimize
from .conftest import records


def fake(rng, n):
    ev = pd.DataFrame({"pole_id": [str(i) for i in range(n)], "value_of_inspection": 0.0})
    for a, lo, hi in (("inspect", 50, 80), ("treat", 90, 150), ("reinforce", 800, 1200),
                      ("replace", 3000, 6000)):
        ev[f"cash_{a}"] = rng.uniform(lo, hi, n)
    ev["cash_wait"] = ev["cash_revisit"] = 0.0
    for c in ("later_cash_revisit", "later_cash_inspect", "value_of_perfect_information",
              "chance_inspection_changes_action"):
        ev[c] = 0.0
    ev["method"] = "excavate"
    for a in ACTIONS:
        ev[f"cost_{a}"] = rng.uniform(0, 5000, n)
        ev[f"risk_{a}"] = ev[f"cost_{a}"]
    return ev


@pytest.mark.parametrize("seed", range(12))
def test_reported_gap_contains_the_true_optimum(seed):
    rng = np.random.default_rng(seed)
    ev, budget = fake(rng, 5), rng.uniform(200, 9000)
    best = 0.0
    for c in itertools.product(range(6), repeat=5):
        cash = sum(ev[f"cash_{ACTIONS[a]}"][i] for i, a in enumerate(c))
        if cash <= budget:
            best = max(best, sum(ev.cost_wait[i] - ev[f"cost_{ACTIONS[a]}"][i]
                                 for i, a in enumerate(c)))
    p = optimize(ev, budget)
    assert p.spent <= budget + 1e-6
    assert p.net_benefit <= best + 1e-6
    assert best <= p.net_benefit + p.optimality_gap + 1e-6


def test_low_priority_never_jumps_the_queue(make, hazard, costs):
    """A small budget goes to the riskiest poles."""
    a = pr.assess(make(), hazard)
    t = a.plan(150, costs).table
    funded = t[t.cash > 0].pole_id.tolist()
    assert funded and "p80" in funded and "p10" not in funded


def test_benefit_grows_with_budget(make, hazard, costs):
    a = pr.assess(make(), hazard)
    got = [a.plan(b, costs).net_benefit for b in (0, 200, 500, 5000, 50000)]
    assert got[0] >= 0 and (np.diff(got) >= -1e-6).all()


def test_mandatory_poles_come_first(make, hazard, costs):
    p = make(span_ft=350)
    ins = pd.DataFrame([dict(pole_id="p30", year=2025, method="excavate", strength_remaining=0.2)])
    a = pr.assess(p, hazard, ins)
    t = a.plan(1000, costs).table.set_index("pole_id")
    assert t.action["p30"] in ("reinforce", "replace")
    short = a.plan(100, costs)
    assert short.warnings and short.table.set_index("pole_id").action["p30"] in ("wait", "revisit")


def test_information_never_hurts(make, hazard, costs):
    ev = pr.assess(make(), hazard).evaluate(costs)
    assert (ev.value_of_inspection >= -1e-6).all()


def test_inspecting_a_known_bad_pole_is_worth_little(make, hazard, costs):
    p = make()
    ins = pd.DataFrame([dict(pole_id="p80", year=2026, method="sonic", strength_remaining=0.3)])
    before = pr.assess(p, hazard).evaluate(costs).set_index("pole_id").value_of_inspection["p80"]
    after = pr.assess(p, hazard, ins).evaluate(costs).set_index("pole_id").value_of_inspection["p80"]
    assert after < 0.1 * before


def test_plan_needs_consequences(hazard, costs):
    p = pr.load_poles(records(consequence_usd=np.nan), 2026)
    with pytest.raises(ValueError, match="consequence_usd"):
        pr.assess(p, hazard).plan(1000, costs)


def test_treatment_longer_horizon(make, hazard):
    c = pr.Costs(60, 90, 900, 4500, horizon_years=20, treat_life=10)
    ev = pr.assess(make(), hazard).evaluate(c)
    assert (ev.risk_treat <= ev.risk_wait + 1e-9).all()


TIERS = {"visual": 20, "resistograph": 120, "sonic": 400}


def evaluated(poles, hazard, **k):
    return pr.assess(poles, hazard).evaluate(pr.Costs(k.pop("inspect", TIERS), 90, 900, 4500, **k))


def test_no_inspection_beats_perfect_information(make, hazard):
    ev = evaluated(make(), hazard)
    assert (ev.value_of_inspection <= ev.value_of_perfect_information + 1e-6).all()
    assert ev.chance_inspection_changes_action.between(-1e-9, 1 + 1e-9).all()


def test_more_tiers_never_cost_more(make, hazard):
    many = evaluated(make(), hazard)
    for k, v in TIERS.items():
        assert (many.cost_inspect <= evaluated(make(), hazard, inspect={k: v}).cost_inspect + 1e-6).all()


def test_precise_tool_is_reserved_for_high_stakes(make, hazard):
    """Until the stakes are so high that fixing the pole beats any inspection."""
    low = evaluated(make(consequence_usd=1_000), hazard).set_index("pole_id").method["p50"]
    high = evaluated(make(consequence_usd=200_000), hazard).set_index("pole_id").method["p50"]
    assert TIERS[high] > TIERS[low]


def test_second_stage_only_adds_value(make, hazard):
    one, two = evaluated(make(), hazard, revisit_year=0), evaluated(make(), hazard, revisit_year=3)
    assert (two.cost_inspect <= one.cost_inspect + 1e-6).all()
    assert np.isinf(one.cost_revisit).all() and np.isfinite(two.cost_revisit).all()


def test_no_value_when_nothing_can_change(make, hazard):
    """An inspection that cannot alter the action is worth nothing."""
    ev = evaluated(make([0]), hazard, revisit_year=0)
    assert ev.chance_inspection_changes_action[0] < 1e-3 and ev.value_of_inspection[0] < 1


def test_bad_costs():
    for k in (dict(inspect={}), dict(inspect=60, revisit_year=10)):
        with pytest.raises(ValueError):
            pr.Costs(treat=90, reinforce=900, replace=4500, **k)


def test_explanation_matches_the_evaluation(make, hazard):
    c = pr.Costs(TIERS, 90, 900, 4500)
    ins = pd.DataFrame([dict(pole_id="p50", year=2020, method="visual", strength_remaining=0.8)])
    a = pr.assess(make(), hazard, ins)
    ev = a.evaluate(c).set_index("pole_id").loc["p50"]
    text = a.explain("p50", c)
    assert f"${ev.cost_inspect:,.0f}" in text and f"${ev.value_of_perfect_information:,.0f}" in text


def test_own_inspection_audit_replaces_the_defaults(make, hazard):
    c = pr.Costs({"house_drill": 100}, 90, 900, 4500)
    with pytest.raises(ValueError, match="house_drill"):
        pr.assess(make(), hazard).evaluate(c)
    worth = {}
    for name, m in (("sharp", pr.InspectionMethod(0.05, 0.01)), ("blunt", pr.InspectionMethod(0.5, 0.5))):
        both = [pr.assess(make(), hazard, methods={"house_drill": m}, backend=b).evaluate(c)
                for b in (["rust", "python"] if native.available() else ["python"])]
        assert np.allclose(both[0].value_of_inspection, both[-1].value_of_inspection, rtol=5e-3, atol=0.1)
        worth[name] = both[0].value_of_inspection.sum()
    assert worth["sharp"] > worth["blunt"]
    assert "house_drill" not in pr.METHODS
