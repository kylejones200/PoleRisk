"""One synthetic fleet for both engines. Usage: python make_fleet.py 100000 fleet.csv

Every axis is drawn independently, so conditions appear at every age. That is
what makes the two models comparable, and it is not what a real fleet looks like.
"""
import sys

import numpy as np
import pandas as pd

from polerisk import materials as m

SHELL_IN = [np.nan, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0]      # nan means solid, no void found
#            category      length  class  conductors
KIND = {"LV Poles": (35, "5", 2), "6.6/11kV Poles": (40, "4", 3), "20kV Poles": (40, "4", 3),
        "33kV Pole": (45, "3", 4), "66kV Pole": (50, "2", 4)}
NO_LOSS, MINOR, ACCEPTABLE = 0.99, 0.85, 2 / 3


def decay_band(strength, minor=MINOR, acceptable=ACCEPTABLE):
    """CNAIM's four decay words, from remaining strength. The cut points are our choice."""
    return np.select([strength >= NO_LOSS, strength >= minor, strength >= acceptable],
                     ["None", "No Significant Decay/Deterioration", "High"], "Very High")


def make(n, seed=7):
    r = np.random.default_rng(seed)
    cat = r.choice(list(KIND), n)
    length, cls, count = (np.array([KIND[c][i] for c in cat]) for i in range(3))
    length = length.astype(float)
    circ = m.nominal_groundline_circumference_in(length, np.array([m.CLASS_LOAD_LB[c] for c in cls]), 8000.0)
    shell = r.choice(SHELL_IN, n)
    strength = m.remaining_strength(circ, None, np.where(np.isnan(shell), circ, shell))
    return pd.DataFrame({
        "pole_id": np.arange(n), "category": cat, "age": r.integers(1, 81, n), "shell_in": shell,
        "strength": np.round(strength, 4), "decay_band": decay_band(strength),
        "altitude_m": r.choice([50, 150, 250, 400], n), "coast_km": r.choice([0.5, 3, 8, 15, 40], n),
        "corrosion": r.integers(1, 6, n), "length_ft": length, "pole_class": cls, "species": "southern pine",
        "span_ft": r.choice([120, 200, 280, 360], n), "conductor_count": count.astype(int),
        "conductor_diameter_in": 0.563,
        "consequence_usd": r.choice([5_000, 20_000, 80_000, 300_000], n, p=[0.4, 0.35, 0.2, 0.05])})


if __name__ == "__main__":
    make(int(sys.argv[1])).to_csv(sys.argv[2], index=False)
