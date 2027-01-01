"""Hands a fleet to the compiled Rust core."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import engine
from .decisions import EVALUATE_COLUMNS
from .loads import COV_LOAD

try:
    from . import _core
except ImportError:  # source checkout without a build
    _core = None

ASSESS_COLUMNS = ["pof_1yr", "pof_1yr_low", "pof_1yr_high", "pof_10yr", "strength_mean",
                  "strength_low", "strength_high", "prob_decayed"]


def available() -> bool:
    return _core is not None


def pack(pole_matrix, zone, winds, inspections, decay, direction, methods):
    x, wz = np.polynomial.hermite_e.hermegauss(engine.N_STRENGTH)
    onset, rate, start, w = decay.grid()
    keep = w > 0
    if len(inspections):
        r = np.c_[inspections["row"], inspections.age, inspections.strength,
                  [methods[m].sd for m in inspections.method],
                  [methods[m].miss for m in inspections.method]].astype(float)
    else:
        r = np.zeros((0, 5))
    theta = engine._THETA if direction == "uniform" else np.array([np.pi / 2])
    return SimpleNamespace(
        poles=np.ascontiguousarray(pole_matrix, float), zone=np.asarray(zone, np.int64),
        readings=r, winds=[tuple(a.tolist() for a in h.nodes()) for h in winds],
        onset=onset[keep].tolist(), rate=rate[keep].tolist(), start=start[keep].tolist(), weight=w[keep].tolist(),
        z=x.tolist(), wz=(wz / wz.sum()).tolist(), theta=theta.tolist(), cov_load=COV_LOAD)


def assess(fleet):
    return _core.assess(fleet).reshape(-1, len(ASSESS_COLUMNS))


def evidence(fleet):
    return _core.evidence(fleet)


def evaluate(fleet, consequence, c, methods):
    emergency = c.replace if c.emergency_replace is None else c.emergency_replace
    terms = [c.horizon_years, c.revisit_year, c.discount_rate, c.treat_life, c.reinforce_strength, emergency]
    tiers = [(float(price), methods[k].sd, methods[k].miss) for k, price in c.tiers.items()]
    return _core.evaluate(
        fleet, list(map(float, consequence)), list(map(float, terms)), tiers,
        c.charges().tolist(), c.charges(c.revisit_year).tolist(), c.cash.tolist(),
    ).reshape(-1, len(EVALUATE_COLUMNS))
