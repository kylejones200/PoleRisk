"""Test predictions against history, and fit the model to a utility's own data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, gamma

from .decay import DecayModel


@dataclass
class Calibration:
    """Predicted against observed failures."""

    table: pd.DataFrame
    expected: float
    observed: int
    #: Observed over expected, with a 90 percent interval.
    ratio: float
    ratio_low: float
    ratio_high: float
    #: Chance that a random failed pole was ranked above a random survivor.
    auc: float

    @property
    def consistent(self) -> bool:
        """True when a ratio of 1 lies inside the interval."""
        return self.ratio_low <= 1.0 <= self.ratio_high


def poisson_interval(k, level=0.90):
    """Exact Garwood interval for a Poisson mean."""
    k = np.asarray(k, float)
    a = (1 - level) / 2
    lo = np.where(k > 0, chi2.ppf(a, 2 * np.maximum(k, 1e-9)) / 2, 0.0)
    return lo, chi2.ppf(1 - a, 2 * (k + 1)) / 2


def calibrate(predicted, failed, bins=10) -> Calibration:
    """Compare predicted failure probabilities with what happened.

    Use predictions made with data available before the failures. ``predicted``
    must cover the same length of time as the ``failed`` flags.
    """
    p = np.asarray(predicted, float)
    y = np.asarray(failed).astype(int)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("predicted and failed must be one dimensional and equally long")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("predicted must hold probabilities")
    order = np.argsort(p, kind="stable")
    # bins hold equal expected failures, so rare high risk poles are not averaged away
    c = np.cumsum(p[order])
    b = np.minimum((c / c[-1] * bins).astype(int), bins - 1)
    t = pd.DataFrame({"b": b, "p": p[order], "y": y[order]}).groupby("b").agg(
        poles=("p", "size"), mean_predicted=("p", "mean"), expected=("p", "sum"),
        observed=("y", "sum")).reset_index(drop=True)
    lo, hi = poisson_interval(t.observed)
    t["observed_rate"] = t.observed / t.poles
    t["rate_low"], t["rate_high"] = lo / t.poles, hi / t.poles
    k, e = int(y.sum()), float(p.sum())
    lo, hi = poisson_interval(k)
    n1, n0 = k, len(y) - k
    auc = np.nan
    if n1 and n0:
        rank = pd.Series(p).rank().to_numpy()
        auc = float((rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return Calibration(t, e, k, k / e, float(lo) / e, float(hi) / e, auc)


def hazard_multiplier(expected: float, observed: int, prior_strength: float = 5.0):
    """Shrunken multiplier for predicted hazard, with a 90 percent interval.

    ``prior_strength`` is how many failures' worth of trust the model starts
    with. Few observed failures move the answer little.
    """
    post = gamma(prior_strength + observed, scale=1 / (prior_strength + expected))
    return float(post.mean()), float(post.ppf(0.05)), float(post.ppf(0.95))


def fit_decay(assessment, weight: float = 1.0) -> DecayModel:
    """Learn decay timing and loss rate from a fleet's own inspections.

    Poles that decayed fastest have already fallen or been pulled, so the poles
    left to inspect look healthier than the decay process really is. The fit
    corrects for that by asking how likely the readings are among poles that
    would still be standing under their own load and wind climate.

    Parameters
    ----------
    assessment : output of :func:`polerisk.assess` with inspections. They should
        come from a program that did not pick poles on condition.
    weight : pull towards the decay model used in the assessment. Set to 0 for
        a pure likelihood fit.
    """
    rows = np.unique(assessment.inspections["row"].to_numpy(int)) if len(assessment.inspections) else []
    if len(rows) < 30:
        raise ValueError("need inspections on at least 30 poles")
    a, prior = assessment.subset(rows), assessment.decay

    def model(x):
        severity, rate = np.exp(x)
        return DecayModel(prior.onset_b1 * severity**prior.onset_b2, prior.onset_b2,
                          prior.rate * rate, prior.rate_cov, prior.early_damage)

    def loss(x):
        if np.abs(x).max() > 2.0:       # more than seven times the prior either way
            return 1e12
        return -a.evidence(model(x)) + weight * 0.5 * np.sum((x / 0.5) ** 2)

    best = minimize(loss, [0.0, 0.0], method="Nelder-Mead",
                    options={"xatol": 5e-3, "fatol": 0.05, "initial_simplex": [[0, 0], [0.3, 0], [0, 0.3]]})
    return model(best.x)
