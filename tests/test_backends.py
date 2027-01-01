"""The Rust core and the Python reference were written separately and must agree."""
import numpy as np
import pandas as pd
import pytest

import polerisk as pr
from polerisk import native

pytestmark = pytest.mark.skipif(not native.available(), reason="Rust core not built")


@pytest.fixture(scope="module")
def fleet():
    rng = np.random.default_rng(11)
    n = 300
    df = pd.DataFrame({
        "pole_id": np.arange(n), "length_ft": rng.choice([35, 40, 45, 50], n),
        "pole_class": rng.choice(["2", "3", "4", "5"], n),
        "species": rng.choice(["SYP", "WRC", "DF"], n), "install_year": rng.integers(1940, 2027, n),
        "span_ft": rng.uniform(80, 350, n), "conductor_count": rng.integers(1, 5, n),
        "conductor_diameter_in": rng.uniform(0.2, 0.9, n), "severity": rng.uniform(0.6, 1.8, n),
        "static_moment_ftlb": np.where(rng.random(n) < 0.3, rng.uniform(0, 9000, n), 0),
        "consequence_usd": rng.uniform(2e3, 2e5, n), "wind_zone": rng.choice(["a", "b"], n)})
    df["load_year"] = np.where(rng.random(n) < 0.3, 2022, df.install_year).clip(df.install_year)
    poles = pr.load_poles(df, 2026)
    k = rng.choice(np.flatnonzero(df.install_year < 2010), 80, replace=False)
    ins = pd.DataFrame({"pole_id": np.r_[k, k[:20]], "year": np.r_[np.full(80, 2023), np.full(20, 2012)],
                        "method": rng.choice(["excavate", "sound_bore", "visual"], 100),
                        "strength_remaining": np.minimum(rng.uniform(0.3, 1.3, 100), 1)})
    hz = {"a": pr.WindHazard(57, 8.5), "b": pr.WindHazard(65, 11)}
    return [pr.assess(poles, hz, ins, backend=b) for b in ("rust", "python")]


def test_assessments_agree(fleet):
    r, p = (a.table for a in fleet)
    for c in native.ASSESS_COLUMNS:
        # quantiles pick a grid node, so a tie may fall either side
        ok = np.isclose(r[c], p[c], rtol=1e-3, atol=1e-9)
        assert ok.mean() > (0.97 if c.endswith(("low", "high")) else 0.9999), c


@pytest.mark.parametrize("c", [
    pr.Costs(60, 90, 900, 4500, horizon_years=14, treat_life=8),
    pr.Costs({"visual": 20, "resistograph": 120, "sonic": 400}, 90, 900, 4500),
    pr.Costs(60, 90, 900, 4500, revisit_year=0, discount_rate=0)])
def test_plans_agree(fleet, c):
    r, p = (a.evaluate(c) for a in fleet)
    for col in native.EVALUATE_COLUMNS:
        if col == "method":
            assert (r[col] == p[col]).mean() > 0.98
        elif col.startswith(("cost", "value", "risk_w", "risk_t", "risk_r")):
            fin = np.isfinite(p[col])
            assert np.allclose(r[col][fin], p[col][fin], rtol=2e-3, atol=0.1), col
        else:  # a near tie can switch the follow-up action
            assert np.isclose(r[col], p[col], rtol=1e-2, atol=0.5).mean() > 0.97, col
    r, p = (a.plan(20000, c) for a in fleet)
    assert r.net_benefit == pytest.approx(p.net_benefit, rel=1e-3)


def test_evidence_agrees(fleet):
    d = pr.DecayModel(rate=0.05)
    r, p = (a.evidence(d) for a in fleet)
    assert r == pytest.approx(p, rel=1e-4)


def test_arrow_input(fleet):
    pa = pytest.importorskip("pyarrow")
    from .conftest import records
    t = pr.load_poles(pa.Table.from_pandas(records()), 2026)
    assert len(t) == 6
