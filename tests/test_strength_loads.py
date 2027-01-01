import numpy as np
import pytest

from polerisk import loads, materials as m

# ANSI O5.1 Table 8, 8000 psi. Lengths where groundline is 6 ft from the butt.
ANSI = {(35, "1"): 39.0, (35, "3"): 34.0, (35, "4"): 31.5, (35, "5"): 29.0, (35, "6"): 27.0,
        (40, "H1"): 43.5, (40, "1"): 41.0, (40, "2"): 38.5, (40, "3"): 36.0, (40, "4"): 33.5,
        (40, "5"): 31.0, (40, "6"): 28.5}


@pytest.mark.parametrize("key,table", ANSI.items())
def test_circumference_matches_ansi_table(key, table):
    length, cls = key
    c = m.nominal_groundline_circumference_in(length, m.CLASS_LOAD_LB[cls], 8000)
    assert c == pytest.approx(table, abs=0.6)


def test_usda_worked_example():
    # RUS Bulletin 1724E-150, 35 ft class 5 southern pine, heavy district, grade C crossing
    assert 0.85 * m.moment_capacity_ftlb(29.0, 8000) == pytest.approx(43783, rel=1e-3)
    assert 2.20 * loads.pole_wind_moment_ftlb(4.0, 29, 19, 29) == pytest.approx(2192, rel=1e-3)


@pytest.mark.parametrize("circ,fiber,expect", [(31.0, 6600, 44200), (28.5, 8400, 43700),
                                               (32.0, 6000, 44200)])
def test_usda_permitted_moments(circ, fiber, expect):
    assert 0.85 * m.moment_capacity_ftlb(circ, fiber) == pytest.approx(expect, rel=3e-3)


def test_remaining_strength_limits():
    assert m.remaining_strength(33.0) == pytest.approx(1.0)
    assert m.remaining_strength(33.0, 33.0 * 0.5) == pytest.approx(0.125)
    assert m.remaining_strength(33.0, None, 0.0) == pytest.approx(0.0)
    # a hollow core costs little until the shell gets thin
    assert m.remaining_strength(33.0, None, 33 / np.pi / 4) == pytest.approx(1 - 0.5**4)


def test_two_thirds_rule_uses_required_strength():
    base = dict(height_ft=34, pole_class_top_in=21, gl_circ_in=33.1, fiber_psi=8000,
                span_ft=250, wires=[(0.5, 33)] * 3, district="heavy", grade="C")
    c = loads.code_check(**base)
    edge = c.required_ftlb / c.nominal_ftlb * 2 / 3
    assert loads.code_check(**base, strength_fraction=edge * 0.99).below_two_thirds
    assert not loads.code_check(**base, strength_fraction=edge * 1.01).below_two_thirds


def test_ice_and_grade_raise_demand():
    k = dict(height_ft=34, pole_class_top_in=21, gl_circ_in=33.1, fiber_psi=8000, span_ft=250,
             wires=[(0.5, 33)])
    assert loads.code_check(**k, district="heavy").demand_ftlb > \
        loads.code_check(**k, district="medium").demand_ftlb
    assert loads.code_check(**k, grade="B").required_ftlb > loads.code_check(**k).required_ftlb


def test_names():
    assert m.species_key("SYP") == "southern pine"
    assert m.class_key(4.0) == "4" and m.class_key("class h1") == "H1"
    with pytest.raises(ValueError):
        m.species_key("balsa")
