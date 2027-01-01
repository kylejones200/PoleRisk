"""Compare fragility with Darestani and Shafieezadeh (2019), Table 12 case.

Southern Pine, 50 ft above ground, 2 m2 of conductor area, 50 years old,
150 mph wind square to the line. Published probabilities are for classes 1 to 7.
"""
import numpy as np

from polerisk import engine, loads, materials as m
from polerisk.decay import DecayModel

PUBLISHED = {"1": 0.15, "2": 0.24, "3": 0.35, "4": 0.48, "5": 0.62, "6": 0.75, "7": 0.82}
HEIGHT, AREA, AGE, V = 50.0, 2 * 10.7639, 50, 150.0


def paper_strength_psi(circ_in):
    """Size dependent mean strength from Wolfe et al. (2001) as used in the paper."""
    pa = 1.319 * 1.1 * 0.91 * 3.482e7 * (circ_in * 0.0254) ** -0.320
    return pa / 6894.76


def run(strength):
    onset, rate, w = DecayModel().nodes()
    frac = np.clip(1 - rate * np.maximum(AGE - onset, 0), 1e-3, 1)
    length = np.interp(HEIGHT, [54, 67.5], [60, 75]) if HEIGHT > 54 else (HEIGHT + 2) / 0.9
    out = {}
    for c in PUBLISHED:
        gl = float(m.nominal_groundline_circumference_in(length, m.CLASS_LOAD_LB[c], 8000))
        psi = paper_strength_psi(gl) if strength == "paper" else 8000
        # all conductor area at the top, one foot of "span" per foot of diameter
        cp, cw = loads.wind_moment_coefficients(HEIGHT, m.CLASS_TOP_CIRCUMFERENCE_IN[c], gl, AREA,
                                                [(12.0, HEIGHT)])
        med = m.moment_capacity_ftlb(gl, psi) * frac / np.sqrt(1 + 0.169**2)
        out[c] = float(w @ engine.failure_given_wind(V, med, cp[0], cw[0]))
    return out


if __name__ == "__main__":
    a, b = run("paper"), run("ansi")
    print("class  published  same strength model  ANSI strength (package default)")
    for c, p in PUBLISHED.items():
        print(f"{c:>5}  {p:9.2f}  {a[c]:19.2f}  {b[c]:14.2f}")
