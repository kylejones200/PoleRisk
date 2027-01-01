"""Bending demand at groundline from wind, and the NESC district load check."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import CLASS_TOP_CIRCUMFERENCE_IN, K_MOMENT

Q = 0.00256                 # psf per mph^2
GUST = 0.85                 # ASCE 7 rigid structure gust factor
CF_POLE = 0.90              # Ellingwood and Tekie (1999)
CF_WIRE = 1.00
# Combined scatter of gust (0.11), drag (0.12) and exposure (0.16) coefficients.
COV_LOAD = float(np.sqrt(0.11**2 + 0.12**2 + 0.16**2))

_EXPOSURE = {"B": (7.0, 1200.0), "C": (9.5, 900.0), "D": (11.5, 700.0)}

#: District -> (wind pressure psf, radial ice in), NESC Rule 250B.
DISTRICTS = {"heavy": (4.0, 0.50), "medium": (4.0, 0.25), "light": (9.0, 0.0)}
#: Grade -> (transverse wind load factor, wood strength factor), Rule 250B.
GRADES = {"B": (2.50, 0.65), "C": (1.75, 0.85), "C-crossing": (2.20, 0.85)}


def kz(z_ft, exposure="C"):
    """ASCE 7 velocity pressure exposure coefficient."""
    alpha, zg = _EXPOSURE[exposure]
    return 2.01 * (np.maximum(np.asarray(z_ft, float), 15.0) / zg) ** (2.0 / alpha)


def wind_moment_coefficients(height_ft, top_circ_in, gl_circ_in, span_ft, wires,
                             exposure="C", equipment=None):
    """Groundline moment per mph^2 on the pole and on the wires.

    Parameters
    ----------
    wires : sequence of (diameter_in, height_ft) arrays
    equipment : optional (projected_area_ft2, height_ft)

    Returns
    -------
    pole, wire : arrays in ft-lb per mph^2, for wind square to the line
    """
    h = np.atleast_1d(np.asarray(height_ft, float))
    x = (np.arange(24) + 0.5) / 24.0
    z = h[:, None] * x
    top, gl = (np.atleast_1d(np.asarray(a, float))[:, None] for a in (top_circ_in, gl_circ_in))
    diameter_ft = (gl + (top - gl) * x) / np.pi / 12.0
    pole = Q * GUST * CF_POLE * (kz(z, exposure) * diameter_ft * z).mean(axis=1) * h
    if equipment is not None:
        area, zh = (np.asarray(a, float) for a in equipment)
        pole = pole + Q * GUST * CF_WIRE * kz(zh, exposure) * area * zh
    wire = np.zeros_like(h)
    for diameter_in, zh in wires:
        wire = wire + (Q * GUST * CF_WIRE * kz(zh, exposure)
                       * np.asarray(diameter_in, float) / 12.0
                       * np.asarray(span_ft, float) * np.asarray(zh, float))
    return pole, wire


def pole_wind_moment_ftlb(pressure_psf, height_ft, top_circ_in, gl_circ_in):
    """RUS Bulletin 1724E-150 equation 4.3 without the load factor."""
    return (pressure_psf * (2 * np.asarray(top_circ_in, float) + gl_circ_in)
            / (72 * np.pi) * np.asarray(height_ft, float) ** 2)


@dataclass(frozen=True)
class CodeCheck:
    """Result of the NESC Rule 250B transverse check at groundline."""

    demand_ftlb: float
    required_ftlb: float
    nominal_ftlb: float
    remaining_ftlb: float
    adequate_when_new: bool
    below_two_thirds: bool

    @property
    def utilization_new(self):
        return self.required_ftlb / self.nominal_ftlb

    @property
    def utilization_now(self):
        return self.required_ftlb / np.maximum(self.remaining_ftlb, 1e-9)


def code_check(height_ft, pole_class_top_in, gl_circ_in, fiber_psi, span_ft, wires,
               strength_fraction=1.0, district="heavy", grade="C", static_moment_ftlb=0.0):
    """Check a pole against NESC Rule 250B transverse district loading.

    ``required`` is the nominal strength the pole needs, that is the factored
    demand over the strength factor. Table 261-1 footnote 2 calls for
    replacement or rehabilitation once strength falls to two thirds of it.
    """
    psf, ice = DISTRICTS[district]
    lf, sf = GRADES[grade]
    demand = pole_wind_moment_ftlb(psf, height_ft, pole_class_top_in, gl_circ_in)
    for d, zh in wires:
        wet = np.where(np.asarray(d, float) > 0, np.asarray(d, float) + 2 * ice, 0.0)
        demand = demand + psf * wet / 12.0 * np.asarray(span_ft, float) * np.asarray(zh, float)
    demand = demand + np.abs(static_moment_ftlb)
    nominal = K_MOMENT * np.asarray(fiber_psi, float) * np.asarray(gl_circ_in, float) ** 3
    required = demand * lf / sf
    remaining = nominal * np.asarray(strength_fraction, float)
    return CodeCheck(demand, required, nominal, remaining,
                     nominal >= required, remaining <= required * 2.0 / 3.0)


__all__ = ["kz", "wind_moment_coefficients", "pole_wind_moment_ftlb", "code_check",
           "CodeCheck", "DISTRICTS", "GRADES", "CLASS_TOP_CIRCUMFERENCE_IN"]
