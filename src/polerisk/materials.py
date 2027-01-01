"""Wood pole classes, species strengths and nominal geometry.

Units are US customary (feet, inches, pounds, psi).

Sources
-------
ANSI O5.1 designated fiber strengths and dimension tables.
USDA RUS Bulletin 1724E-150 for the groundline moment capacity equation.
Darestani and Shafieezadeh (2019) for the Southern Pine coefficient of variation.
"""
from __future__ import annotations

import math

import numpy as np

# M [ft-lb] = K * F [psi] * C^3 [in^3], from S = C^3 / (32 pi^2)
K_MOMENT = 1.0 / (32.0 * math.pi**2 * 12.0)

#: Horizontal load in pounds, applied 2 ft below the tip, that defines each class.
CLASS_LOAD_LB = {
    "H6": 11400, "H5": 10000, "H4": 8700, "H3": 7500, "H2": 6400, "H1": 5400,
    "1": 4500, "2": 3700, "3": 3000, "4": 2400, "5": 1900, "6": 1500, "7": 1200,
}

#: Minimum circumference at the top in inches.
CLASS_TOP_CIRCUMFERENCE_IN = {
    "H6": 39, "H5": 37, "H4": 35, "H3": 33, "H2": 31, "H1": 29,
    "1": 27, "2": 25, "3": 23, "4": 21, "5": 19, "6": 17, "7": 15,
}

#: Species -> (designated fiber strength psi, coefficient of variation).
#: 0.169 is published for Southern Pine. 0.20 is the default elsewhere.
SPECIES = {
    "southern pine": (8000, 0.169),
    "douglas fir": (8000, 0.20),
    "western larch": (8400, 0.20),
    "alaska yellow cedar": (7400, 0.20),
    "lodgepole pine": (6600, 0.20),
    "jack pine": (6600, 0.20),
    "red pine": (6600, 0.20),
    "radiata pine": (6600, 0.20),
    "western fir": (6600, 0.20),
    "western red cedar": (6000, 0.20),
    "ponderosa pine": (6000, 0.20),
    "northern white cedar": (4000, 0.20),
}

_ALIASES = {
    "syp": "southern pine", "sp": "southern pine",
    "southern yellow pine": "southern pine",
    "df": "douglas fir", "doug fir": "douglas fir",
    "wrc": "western red cedar", "western redcedar": "western red cedar",
    "lp": "lodgepole pine", "nwc": "northern white cedar",
}


def species_key(name: str) -> str:
    """Resolve a species name or common abbreviation, or raise ``ValueError``."""
    key = " ".join(str(name).lower().replace("-", " ").replace("_", " ").split())
    key = _ALIASES.get(key, key)
    if key not in SPECIES:
        raise ValueError(f"unknown species {name!r}, expected one of {sorted(SPECIES)}")
    return key


def class_key(name) -> str:
    """Normalise a pole class such as ``4``, ``4.0``, ``'Class 4'`` or ``'h1'``."""
    key = str(name).upper().replace("CLASS", "").strip()
    if key.endswith(".0"):
        key = key[:-2]
    if key not in CLASS_LOAD_LB:
        raise ValueError(f"unknown pole class {name!r}, expected one of {list(CLASS_LOAD_LB)}")
    return key


def embedment_ft(length_ft):
    """ANSI O5.1 groundline distance from the butt."""
    return np.interp(length_ft, [20, 25, 30, 35, 40, 130], [4.0, 5.0, 5.5, 6.0, 6.0, 15.0])


def nominal_groundline_circumference_in(length_ft, class_load_lb, fiber_psi, embed_ft=None):
    """Circumference a pole needs at groundline to carry its class load.

    ANSI sizes poles so that the class load, applied 2 ft from the tip, brings
    the groundline to the designated fiber strength. Inverting that rule gives
    the size for any species. The test suite compares it with the ANSI table.
    """
    embed = embedment_ft(length_ft) if embed_ft is None else embed_ft
    moment = np.asarray(class_load_lb, float) * (np.asarray(length_ft, float) - 2.0 - embed)
    return np.cbrt(moment / (K_MOMENT * np.asarray(fiber_psi, float)))


def moment_capacity_ftlb(circumference_in, fiber_psi):
    """Groundline bending capacity of a solid round section in ft-lb."""
    return K_MOMENT * np.asarray(fiber_psi, float) * np.asarray(circumference_in, float) ** 3


def remaining_strength(original_circumference_in, measured_circumference_in=None, shell_in=None):
    """Fraction of original bending strength left at groundline.

    Shell rot shrinks the measured (sound) circumference. Heart rot leaves an
    outer shell of thickness ``shell_in`` around a void, taken as concentric.
    """
    d0 = np.asarray(original_circumference_in, float) / math.pi
    d = d0 if measured_circumference_in is None else (
        np.asarray(measured_circumference_in, float) / math.pi)
    d = np.minimum(d, d0)
    void = 0.0 if shell_in is None else np.clip(d - 2.0 * np.asarray(shell_in, float), 0.0, d)
    return (d**4 - void**4) / (d * d0**3)
