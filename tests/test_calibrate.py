import numpy as np
import pandas as pd
import pytest

import polerisk as pr
from polerisk import fleet
from .conftest import records


def test_honest_predictions_pass_and_inflated_ones_fail():
    rng = np.random.default_rng(1)
    p = rng.beta(0.3, 40, 60000)
    y = rng.random(60000) < p
    good, bad = pr.calibrate(p, y), pr.calibrate(np.minimum(3 * p, 1), y)
    assert good.consistent and good.ratio == pytest.approx(1, abs=0.15)
    assert not bad.consistent and bad.auc == pytest.approx(good.auc, abs=0.01)
    assert good.table.observed.sum() == y.sum() == good.observed


def test_few_failures_move_the_multiplier_little():
    assert pr.hazard_multiplier(1, 3)[0] < pr.hazard_multiplier(100, 300)[0]
    assert pr.hazard_multiplier(50, 50)[0] == pytest.approx(1)


def test_fit_decay_recovers_a_harsher_site(hazard):
    """Poles are drawn from those still standing, which is what makes this hard."""
    rng = np.random.default_rng(3)
    true = pr.DecayModel(onset_b1=0.00013 * 1.5**1.846, rate=0.055)
    n = 4000
    df = records([0]).loc[[0] * n].assign(pole_id=np.arange(n), install_year=2026 - rng.integers(10, 61, n))
    poles = pr.load_poles(df, 2026)
    # sample each pole's strength from the true model's own belief about survivors
    strength = np.empty(n)
    for idx, st, _ in fleet._blocks(pr.assess(poles, hazard, decay=true, backend="python")):
        w, r = st.weight.sum(axis=2), st.fraction()
        for k, i in enumerate(idx):
            strength[i] = rng.choice(r[k], p=w[k] / w[k].sum())
    m = pr.METHODS["excavate"]
    seen = strength + m.sd * rng.standard_normal(n)
    # half of misses overlook everything, the rest understate the loss
    believed = np.where(rng.random(n) < 0.5, 1.0, strength + (1 - strength) * rng.random(n))
    as_missed = believed + m.sd * rng.standard_normal(n)
    seen = np.clip(np.where(rng.random(n) < m.miss, as_missed, seen), 0, 1)
    ins = pd.DataFrame({"pole_id": np.arange(n), "year": 2026, "method": "excavate", "strength_remaining": seen})
    a = pr.assess(poles, hazard, ins)
    fit = pr.fit_decay(a)
    assert fit.onset_cdf(40) == pytest.approx(true.onset_cdf(40), rel=0.15)
    assert fit.rate == pytest.approx(true.rate, rel=0.15)


def test_input_checks(make, hazard):
    with pytest.raises(ValueError):
        pr.calibrate([0.1, 2.0], [0, 1])
    with pytest.raises(ValueError):
        pr.fit_decay(pr.assess(make(), hazard))
