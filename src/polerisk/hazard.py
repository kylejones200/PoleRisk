"""Annual maximum wind speed at a site."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindHazard:
    """Gumbel distribution of the annual maximum 3 second gust in mph at 33 ft.

    There is deliberately no default. Wind climate drives the answer, so the
    caller has to state it. Read two or more return period speeds for the site
    from the ASCE 7 hazard tool and pass them to :meth:`from_return_periods`.
    """

    location: float
    scale: float

    def __post_init__(self):
        if not (np.isfinite(self.location) and np.isfinite(self.scale) and self.scale > 0):
            raise ValueError("Gumbel scale must be positive and both parameters finite")

    @classmethod
    def from_return_periods(cls, speeds: dict[float, float]) -> "WindHazard":
        """Fit from ``{return_period_years: gust_mph}``."""
        if len(speeds) < 2:
            raise ValueError("need at least two return periods")
        t = np.array(sorted(speeds), float)
        v = np.array([speeds[k] for k in sorted(speeds)], float)
        if (t <= 1).any() or (np.diff(v) <= 0).any():
            raise ValueError("return periods must exceed 1 year and speeds must increase")
        scale, location = np.polyfit(-np.log(-np.log1p(-1.0 / t)), v, 1)
        return cls(float(location), float(scale))

    def cdf(self, v):
        return np.exp(-np.exp(-(np.asarray(v, float) - self.location) / self.scale))

    def quantile(self, p):
        return self.location - self.scale * np.log(-np.log(np.asarray(p, float)))

    def speed(self, return_period_years):
        return self.quantile(1.0 - 1.0 / np.asarray(return_period_years, float))

    def nodes(self, n=48):
        """Quadrature speeds and probabilities covering the annual maximum."""
        lo, hi = max(float(self.quantile(1e-4)), 0.0), float(self.quantile(1 - 1e-7))
        edges = np.linspace(lo, hi, n + 1)
        p = np.diff(self.cdf(edges))
        return 0.5 * (edges[1:] + edges[:-1]), p / p.sum()
