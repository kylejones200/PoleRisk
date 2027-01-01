"""Time one engine on one fleet in a clean process.

python speed.py polerisk fleet.csv       uses RAYON_NUM_THREADS
python speed.py reference fleet.csv
"""
import resource
import sys
import time

import pandas as pd

import polerisk as pr
from common import COSTS, WIND, poles_and_readings, read

engine, path = sys.argv[1:3]
f = read(path)
if engine == "reference":
    from cnaim_reference import pof
    t = time.perf_counter()
    pof(f.age, f.decay_band)
    print(f"reference poles={len(f)} seconds={time.perf_counter() - t:.4f}")
else:
    poles, readings = poles_and_readings(f)
    del f
    t0 = time.perf_counter()
    fleet = pr.assess(pr.load_poles(poles, 2026), WIND, readings)
    t1 = time.perf_counter()
    plan = fleet.plan(50 * len(poles), COSTS)
    t2 = time.perf_counter()
    print(f"polerisk poles={len(poles)} assess={t1 - t0:.2f} plan={t2 - t1:.2f}", end=" ")
    assert isinstance(plan.table, pd.DataFrame)
print(f"peak_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}")
