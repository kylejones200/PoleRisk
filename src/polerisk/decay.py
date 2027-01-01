"""How groundline strength is lost with age, and how inspections update it.

Each pole follows one path. Decay starts at a random onset age and then
removes strength at a steady rate that varies from pole to pole.

The prior reproduces the cross sectional statistics that Li et al. (2005)
fitted to inspected poles, as quoted by Darestani and Shafieezadeh (2019).

    share of poles decayed at age t         0.00013 t^1.846
    mean strength loss of decayed poles     0.014418 t - 0.10683

Those curves describe a population at one moment. They do not say how a single
pole changes from one inspection to the next, which is what updating needs. If
onset ages follow the first curve, one mean loss rate per year recovers the
second. ``fit_rate_to_li`` finds that rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

LI_B1, LI_B2 = 0.00013, 1.846
LI_A1, LI_A2 = 0.014418, 0.10683


@dataclass(frozen=True)
class InspectionMethod:
    """Error model for a remaining strength measurement.

    ``sd`` is the standard error on the strength fraction. ``miss`` is the
    chance that the crew overlooks some or all of the decay. The bundled values are
    working assumptions. Replace them with your own re-inspection audit.
    """

    sd: float
    miss: float

    def __post_init__(self):
        if not self.sd > 0 or not 0 <= self.miss < 1:
            raise ValueError("sd must be positive and miss must be from 0 up to 1")


# Each sd is a reading error at the section edge (0.6, 0.25 and 0.10 in) turned into
# strength. On a 10.5 in pole, an error of e inches shifts strength by about 6 e / 10.5.
METHODS = {
    "visual": InspectionMethod(0.34, 0.40),
    "sound_bore": InspectionMethod(0.34, 0.10),
    "resistograph": InspectionMethod(0.14, 0.03),
    "excavate": InspectionMethod(0.06, 0.03),
    "sonic": InspectionMethod(0.06, 0.03),
}


@dataclass(frozen=True)
class DecayModel:
    """Prior for decay onset age and yearly strength loss.

    ``severity`` speeds up (above 1) or slows down (below 1) the whole clock
    for a site, which is where soil moisture, climate zone and treatment enter.
    """

    onset_b1: float = LI_B1
    onset_b2: float = LI_B2
    rate: float = 0.0415
    rate_cov: float = 0.30
    #: Share of poles weakened for reasons other than decay, such as a strike,
    #: woodpeckers or a manufacturing flaw. It is an assumption. Its job is to let
    #: the model believe a low reading on a pole too young to have rotted that far.
    #: The cause is unknown, so these poles are assumed to keep losing strength.
    early_damage: float = 1e-4

    def onset_cdf(self, t):
        return np.clip(self.onset_b1 * np.maximum(np.asarray(t, float), 0) ** self.onset_b2, 0, 1)

    @property
    def last_onset(self):
        return (1.0 / self.onset_b1) ** (1.0 / self.onset_b2)

    def nodes(self, n_onset=48, n_rate=4):
        """Quadrature grid. Returns onset ages, loss rates and prior weights."""
        # Finer spacing at young ages, where bins matter most to in-service poles.
        edges = self.last_onset * np.linspace(0, 1, n_onset + 1) ** 1.25
        w_on = np.diff(self.onset_cdf(edges))
        onset = 0.5 * (edges[1:] + edges[:-1])
        s = np.sqrt(np.log1p(self.rate_cov**2))
        q = ndtri((np.arange(n_rate) + 0.5) / n_rate)
        if n_rate > 1:
            q = q / np.sqrt(np.mean(q**2))
        rate = np.exp(s * q)
        rate = self.rate * rate / rate.mean()
        o, r = np.meshgrid(onset, rate, indexing="ij")
        w = np.repeat(w_on / w_on.sum() / n_rate, n_rate)
        return o.ravel(), r.ravel(), w

    def grid(self, n_damage=12):
        """Decay nodes plus damaged poles. Returns onset, rate, starting strength and weight."""
        o, r, w = self.nodes()
        if not self.early_damage > 0:
            return o, r, np.ones_like(o), w
        start = (np.arange(n_damage) + 0.5) / n_damage
        return (np.r_[o, np.zeros(n_damage)], np.r_[r, np.full(n_damage, self.rate)], np.r_[np.ones_like(o), start],
                np.r_[w * (1 - self.early_damage), np.full(n_damage, self.early_damage / n_damage)])

    def population(self, age, fine=400):
        """Share decayed, and mean and variance of loss among decayed poles."""
        o, r, w = self.nodes(fine, 9)
        loss = np.clip(r * (age - o), 0, 1)
        d = o < age
        wd = w[d] / w[d].sum()
        m = float(wd @ loss[d])
        return float(w[d].sum()), m, float(wd @ (loss[d] - m) ** 2)


def fit_rate_to_li(ages=(20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70), rate_cov=0.30):
    """Mean loss rate that best recovers Li's mean loss among decayed poles."""
    grid = np.linspace(0.02, 0.06, 81)
    target = LI_A1 * np.asarray(ages, float) - LI_A2
    err = [sum((DecayModel(rate=g, rate_cov=rate_cov).population(a, 150)[1] - t) ** 2
               for a, t in zip(ages, target)) for g in grid]
    return float(grid[int(np.argmin(err))])


#: Share of misses where the crew overlooks all of the decay. In the rest it
#: finds some and understates the loss, by any amount with equal chance.
TOTAL_MISS = 0.5


def _psi(x):
    """Integral of the standard normal distribution function."""
    return x * ndtr(x) + np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def _mix(seen, sound, partial, miss):
    return (1 - miss) * seen + miss * (TOTAL_MISS * sound + (1 - TOTAL_MISS) * partial)


def inspection_likelihood(measured, true_fraction, method: InspectionMethod):
    """Likelihood of a measured strength fraction given the true one.

    A reading of 1 means no loss was found. Lower readings are normal around
    the truth. A crew that misses decay either reports the pole as it would a
    sound one, or finds part of the loss and understates it. Both matter. If a
    miss always produced a clean report, finding a little decay would count as
    proof that nothing worse was hidden, and a clean report would look riskier
    than a minor defect.

    A small floor keeps one odd reading from ruling out everything.
    """
    r = np.asarray(true_fraction, float)
    m = np.asarray(measured, float)
    sd, clean = method.sd, m >= 0.999
    gap = np.maximum(1 - r, 1e-6)

    def report(truth):
        dens = np.exp(-0.5 * ((m - truth) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        return np.where(clean, ndtr((truth - 1.0) / sd), dens)

    partial = np.where(clean, sd * (_psi(0.0) - _psi(-gap / sd)) / gap,
                       (ndtr((m - 1 + gap) / sd) - ndtr((m - 1) / sd)) / gap)
    return _mix(report(r), report(1.0), partial, method.miss) + 1e-6


def outcome_probabilities(true_fraction, method: InspectionMethod, n_bins=10):
    """Probability of each inspection outcome. Outcome 0 is a sound report."""
    edges = np.linspace(0, 1, n_bins + 1)
    r = np.asarray(true_fraction, float)[..., None]
    gap, sd = np.maximum(1 - r, 1e-6), method.sd
    below = _mix(ndtr((edges - r) / sd), ndtr((edges - 1) / sd),
                 sd * (_psi((edges - 1 + gap) / sd) - _psi((edges - 1) / sd)) / gap, method.miss)
    below[..., 0] = 0.0
    bins = np.diff(below, axis=-1)
    return np.concatenate([1.0 - bins.sum(-1, keepdims=True), bins], axis=-1)
