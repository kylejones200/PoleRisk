"""Plan a year of work on a 400 pole example fleet. The fleet is made up."""
from pathlib import Path

import polerisk as pr

here = Path(__file__).parent

poles = pr.load_poles(here / "poles.csv", as_of_year=2026)
wind = pr.WindHazard.from_return_periods({10: 76, 50: 90, 100: 96})  # mph at your site

fleet = pr.assess(poles, wind, inspections=here / "inspections.csv")

costs = pr.Costs(
    inspect={"visual": 20, "resistograph": 120, "sonic": 400},
    treat=90,
    reinforce=900,
    replace=4500,
)
plan = fleet.plan(budget=25_000, costs=costs)

print(plan.summary().round(2).to_string())
print(plan.table.head(5)[["pole_id", "action", "cash", "risk_before", "risk_after"]].round(0).to_string())
print(fleet.explain(plan.table.pole_id[0], costs))
