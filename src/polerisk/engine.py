"""Failure probability. Combines strength, wind, decay and inspection evidence.

The unknowns that stay with a pole for life are its original strength, its
decay onset age and its loss rate. They sit on a fixed quadrature grid, so
results are deterministic. Wind and load coefficients are redrawn every year.

Weights on the grid are updated by two facts. The first is what inspectors
measured. The second is that the pole is still standing, which rules out many
of the weakest combinations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .decay import DecayModel
from .loads import COV_LOAD

N_R = 81
N_STRENGTH = 5
_THETA = (np.arange(4) + 0.5) / 4 * np.pi / 2
MAX_HAZARD = 20.0


def failure_given_wind(v, median_moment, cp, cw, static=0.0, theta=np.pi / 2,
                       cov_strength=0.169, cov_load=COV_LOAD):
    """Probability that wind at ``v`` mph breaks a pole at groundline."""
    v = np.asarray(v, float)
    demand = v**2 * np.hypot(cp * np.cos(theta), cp * np.sin(theta) + cw * np.sin(theta) ** 2)
    demand = demand / np.sqrt(1 + cov_load**2) + static
    s = np.sqrt(np.log1p(cov_strength**2) + np.log1p(cov_load**2))
    with np.errstate(divide="ignore"):
        return ndtr((np.log(demand) - np.log(median_moment)) / s)


@dataclass
class State:
    """Grid state for a block of poles. Arrays are (poles, decay nodes, strength nodes)."""

    onset: np.ndarray
    rate: np.ndarray
    start: np.ndarray      # strength fraction before decay, 1 unless damaged
    weight: np.ndarray
    age: np.ndarray
    table: np.ndarray      # hazard by (pole, strength node, r)
    cumulative: np.ndarray  # integral of the table from r = 0
    #: log chance of the inspection readings, given that the pole still stands
    ln_evidence: np.ndarray | None = None

    def fraction(self, years=0.0):
        """Remaining strength fraction, ``years`` from now, by decay node."""
        t = self.age[:, None] + years
        return np.clip(self.start - self.rate * np.maximum(t - self.onset, 0), 0, 1)

    def _look(self, arr, r):
        x = np.asarray(r) * (N_R - 1)
        i = np.minimum(x.astype(np.int32), N_R - 2)
        f = x - i
        idx = i[:, :, None]
        a = np.take_along_axis(arr, idx, axis=1)
        b = np.take_along_axis(arr, idx + 1, axis=1)
        return a + (b - a) * f[:, :, None]

    def hazard(self, r):
        """Yearly hazard at strength fraction ``r`` (poles, decay nodes)."""
        return self._look(self.table, r)

    def exposure(self, age, onset=None):
        """Cumulative hazard from installation to ``age``."""
        onset = self.onset if onset is None else onset
        t = age[:, None] if np.ndim(age) == 1 else age
        since = np.maximum(t - onset, 0)
        r = np.clip(self.start - self.rate * since, 0, 1)
        sound = np.minimum(t, onset)[:, :, None] * self._look(self.table, self.start)
        fading = (self._look(self.cumulative, self.start) - self._look(self.cumulative, r)) / self.rate[:, :, None]
        spent = np.maximum(since - self.start / self.rate, 0)[:, :, None] * self.table[:, :1, :]
        return sound + fading + spent


def hazard_table(mean_moment, cov_strength, cp, cw, static, v, pv, direction="uniform"):
    """Yearly hazard on a grid of remaining strength, by original strength node.

    Returns an array (poles, r grid, strength nodes) and the node weights.
    """
    x, wz = np.polynomial.hermite_e.hermegauss(N_STRENGTH)
    wz = wz / wz.sum()
    s_r = np.sqrt(np.log1p(cov_strength**2))[:, None]
    ln_r0 = np.log(mean_moment)[:, None] - 0.5 * s_r**2 + s_r * x
    s_l = np.sqrt(np.log1p(COV_LOAD**2))
    theta = _THETA if direction == "uniform" else np.array([np.pi / 2])
    r = np.maximum(np.linspace(0, 1, N_R), 1e-3)
    out = np.zeros((len(mean_moment), N_R, N_STRENGTH))
    for th in theta:
        unit = np.hypot(cp * np.cos(th), cp * np.sin(th) + cw * np.sin(th) ** 2)
        d = unit[:, None] * v**2 / np.sqrt(1 + COV_LOAD**2) + static[:, None]
        ln_d = np.log(np.maximum(d, 1e-12))
        # strength enters only through ln(r) + ln(R0), so evaluate on one shared axis
        z = (ln_d[:, None, None, :] - np.log(r)[None, :, None, None]
             - ln_r0[:, None, :, None]) / s_l
        out += ndtr(z) @ pv
    p = np.clip(out / len(theta), 0, 1)
    return np.minimum(-np.log1p(-np.minimum(p, 1 - 1e-12)), MAX_HAZARD), wz


def build_state(age, mean_moment, cov_strength, cp, cw, static, hazard, decay: DecayModel,
                severity, direction="uniform", log_likelihood=None, evidence_age=None):
    """Prior grid for a block of poles, conditioned on each pole standing today.

    ``log_likelihood(onset, rate, start)`` may add inspection evidence. Survival counts
    as evidence only after ``evidence_age``, when the present load went on.
    """
    v, pv = hazard.nodes()
    table, wz = hazard_table(mean_moment, cov_strength, cp, cw, static, v, pv, direction)
    step = 1.0 / (N_R - 1)
    cum = np.zeros_like(table)
    cum[:, 1:] = np.cumsum(0.5 * (table[:, 1:] + table[:, :-1]) * step, axis=1)
    o, r, a, w = decay.grid()
    onset = o[None, :] / severity[:, None]
    rate = r[None, :] * severity[:, None]
    start = np.broadcast_to(a, onset.shape)
    st = State(onset, rate, start, None, age, table, cum)
    logw = np.log(w)[None, :, None] + np.log(wz)[None, None, :] - st.exposure(age)
    if evidence_age is not None:
        logw = logw + st.exposure(evidence_age)
    if log_likelihood is not None:
        seen = log_likelihood(onset, rate, start)[:, :, None]
        st.ln_evidence = (np.log(np.exp(logw + seen).sum(axis=(1, 2)))
                          - np.log(np.exp(logw).sum(axis=(1, 2))))
        logw = logw + seen
    logw -= logw.max(axis=(1, 2), keepdims=True)
    weight = np.exp(logw)
    st.weight = weight / weight.sum(axis=(1, 2), keepdims=True)
    return st


def weighted_quantile(values, weights, q):
    """Row-wise weighted quantiles of 2-D arrays."""
    order = np.argsort(values, axis=1)
    v = np.take_along_axis(values, order, 1)
    c = np.cumsum(np.take_along_axis(weights, order, 1), 1)
    c = c / c[:, -1:]
    return np.stack([np.take_along_axis(v, np.argmax(c >= qi, axis=1)[:, None], 1)[:, 0]
                     for qi in q], axis=1)
