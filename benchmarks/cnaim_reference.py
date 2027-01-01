"""CNAIM v2.1 wood pole failure probability, vectorised.

``as_shipped=True`` reproduces CNAIM 2.1.4 for R exactly, including two places
where its pole function departs from the Ofgem text. ``False`` follows the text.

1. A lone condition factor at or below 1 is combined with a missing second
   factor taken as zero, so a neutral 1.0 becomes 0.33.
2. A health score at or below 4 should be treated as 4 in the probability curve.
"""
import numpy as np

LIFE, K, C, LIMIT = 55.0, 0.000285, 1.087, 4.0
BANDS = ["None", "No Significant Decay/Deterioration", "High", "Very High", "Default"]
FACTOR = np.array([0.8, 1.0, 1.4, 1.8, 1.0])
CAP = np.array([5.4, 6.4, 10.0, 10.0, 10.0])
COLLAR = np.array([0.5, 0.5, 5.5, 8.0, 0.5])


def pof(age, band, as_shipped=False):
    """Yearly failure probability and health score, with observed conditions at default."""
    index = {b: i for i, b in enumerate(BANDS)}
    b = np.array([index[x] for x in band])
    factor = FACTOR[b]
    if as_shipped:
        factor = np.where(factor > 1, factor, factor - 1 / 1.5)
    initial = np.minimum(5.5, 0.5 * np.exp(np.log(11.0) / LIFE * np.asarray(age, float)))
    h = np.clip(np.maximum(np.minimum(initial * factor, CAP[b]), COLLAR[b]), 0.5, 10)
    x = C * (h if as_shipped else np.maximum(h, LIMIT))
    return K * (1 + x + x**2 / 2 + x**3 / 6), h
