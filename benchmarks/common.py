"""Inputs shared by the benchmark scripts."""
import pandas as pd

import polerisk as pr

WIND = pr.WindHazard.from_return_periods({10: 76, 50: 90, 100: 96})
COSTS = pr.Costs({"visual": 20, "resistograph": 120, "sonic": 400}, 90, 900, 4500)


def read(path):
    # "None" is one of CNAIM's decay words, so it must not be read as missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def poles_and_readings(f, year=2026):
    """Split the shared fleet into polerisk's pole and inspection tables."""
    poles = f[["pole_id", "length_ft", "pole_class", "species", "span_ft", "conductor_count",
               "conductor_diameter_in", "consequence_usd"]].assign(install_year=year - f.age)
    readings = pd.DataFrame({"pole_id": f.pole_id, "year": year, "method": "excavate",
                             "strength_remaining": f.strength})
    return poles, readings
