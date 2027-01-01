import pandas as pd
import pytest

import polerisk as pr


@pytest.fixture
def hazard():
    return pr.WindHazard.from_return_periods({10: 76, 50: 90, 100: 96})


@pytest.fixture
def costs():
    return pr.Costs(inspect=60, treat=90, reinforce=900, replace=4500)


def records(ages=(0, 10, 30, 50, 60, 80), **kw):
    base = dict(length_ft=40, pole_class=4, species="southern pine", span_ft=200,
                conductor_count=3, conductor_diameter_in=0.56, consequence_usd=20000,
                nesc_district="medium", nesc_grade="C")
    base.update(kw)
    return pd.DataFrame([{"pole_id": f"p{a}", "install_year": 2026 - a, **base} for a in ages])


@pytest.fixture
def make():
    return lambda *a, **k: pr.load_poles(records(*a, **k), 2026)
