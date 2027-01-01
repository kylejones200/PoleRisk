"""Public workflow. Load poles, assess them, plan work, explain any number."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import decisions, engine, loads, materials, native
from .decay import METHODS, DecayModel, InspectionMethod, inspection_likelihood
from .hazard import WindHazard

REQUIRED = ["pole_id", "length_ft", "pole_class", "species", "install_year", "span_ft",
            "conductor_count", "conductor_diameter_in"]
OPTIONAL = {
    "conductor_height_ft": np.nan,      # defaults to 1 ft below the top
    "comm_diameter_in": 0.0, "comm_height_ft": np.nan,
    "equipment_area_ft2": 0.0, "equipment_height_ft": np.nan,
    "static_moment_ftlb": 0.0, "embedment_ft": np.nan,
    "original_circumference_in": np.nan,
    "top_circumference_in": np.nan, "fiber_strength_psi": np.nan, "fiber_strength_cov": np.nan,
    "load_year": np.nan,                # defaults to install_year
    "severity": 1.0, "consequence_usd": np.nan,
    "nesc_district": None, "nesc_grade": None, "exposure": "C", "wind_zone": None,
}
INSPECTION = ["pole_id", "year", "method"]


class PoleDataError(ValueError):
    """Raised when pole records cannot support an assessment.

    ``issues`` holds one row per problem so a bad file can be fixed in one pass.
    """

    def __init__(self, issues: pd.DataFrame):
        self.issues = issues
        head = "\n".join(f"  {r.pole_id} {r.column} {r.problem}"
                         for r in issues.head(10).itertuples())
        super().__init__(f"{len(issues)} problems in the pole records\n{head}")


def _frame(source):
    if isinstance(source, (str, Path)):
        path = str(source)
        return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if hasattr(source, "to_pandas"):        # Arrow table or Polars frame
        return source.to_pandas()
    if hasattr(source, "toPandas"):         # Spark frame
        return source.toPandas()
    return source.copy()


def load_poles(source, as_of_year: int) -> pd.DataFrame:
    """Read and check pole records.

    ``source`` is a CSV or Parquet path, or a pandas, Arrow, Polars or Spark table.

    Nothing is guessed. A record that is missing a required value or holds an
    impossible one raises :class:`PoleDataError`, listing every problem found.
    """
    df = _frame(source)
    df = df.reset_index(drop=True)
    missing = [c for c in REQUIRED if c not in df]
    # measured size and strength stand in for an ANSI class and species
    if "species" in missing and {"fiber_strength_psi", "fiber_strength_cov"} <= set(df):
        df["species"] = None
    if "pole_class" in missing and {"original_circumference_in", "top_circumference_in"} <= set(df):
        df["pole_class"] = None
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"missing required columns {missing}")
    for c, default in OPTIONAL.items():
        if c not in df:
            df[c] = default
        elif isinstance(default, float) and not np.isnan(default):
            df[c] = df[c].fillna(default)
    issues = []

    def flag(mask, column, problem):
        for pid in df.loc[np.asarray(mask, bool), "pole_id"]:
            issues.append((pid, column, problem))

    df["pole_id"] = df["pole_id"].astype(str)
    flag(df.pole_id.duplicated(), "pole_id", "is duplicated")
    sizes = ("original_circumference_in", "top_circumference_in")
    strengths = ("fiber_strength_psi", "fiber_strength_cov")
    for col in sizes + strengths:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        flag(df[col] <= 0, col, "must be positive")
    for col, fn, stand_in in (("species", materials.species_key, strengths),
                              ("pole_class", materials.class_key, sizes)):
        given = df[list(stand_in)].notna().all(axis=1)
        lookup, bad = {}, set()
        for val in df[col].dropna().unique():
            try:
                lookup[val] = fn(val)
            except ValueError:
                bad.add(val)
        flag((df[col].isin(bad) | df[col].isna()) & ~given, col, "is not recognised")
        df[col] = df[col].map(lambda x, m=lookup: m.get(x))
    limits = {"length_ft": (20, 130), "install_year": (1880, as_of_year), "span_ft": (0, 2000),
              "conductor_count": (0, 24), "conductor_diameter_in": (0, 3), "severity": (0.1, 10),
              "comm_diameter_in": (0, 12), "equipment_area_ft2": (0, 200),
              "static_moment_ftlb": (0, 1e6)}
    for col, (lo, hi) in limits.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        flag(~df[col].between(lo, hi), col, f"is missing or outside {lo} to {hi}")
    for col, ok in (("nesc_district", loads.DISTRICTS), ("nesc_grade", loads.GRADES)):
        flag(df[col].notna() & ~df[col].isin(list(ok)), col, f"must be one of {list(ok)}")
    flag(~df["exposure"].isin(["B", "C", "D"]), "exposure", "must be B, C or D")
    if issues:
        raise PoleDataError(pd.DataFrame(issues, columns=["pole_id", "column", "problem"]))

    embed = df.embedment_ft.fillna(pd.Series(materials.embedment_ft(df.length_ft), df.index))
    df["embedment_ft"] = embed
    df["height_ft"] = df.length_ft - embed
    df["age"] = float(as_of_year) - df.install_year
    df["fiber_psi"] = df.fiber_strength_psi.fillna(
        df.species.map({k: v[0] for k, v in materials.SPECIES.items()}).astype(float))
    df["strength_cov"] = df.fiber_strength_cov.fillna(
        df.species.map({k: v[1] for k, v in materials.SPECIES.items()}).astype(float))
    df["top_circ_in"] = df.top_circumference_in.fillna(
        df.pole_class.map(materials.CLASS_TOP_CIRCUMFERENCE_IN).astype(float))
    nominal = materials.nominal_groundline_circumference_in(
        df.length_ft, df.pole_class.map(materials.CLASS_LOAD_LB).astype(float), df.fiber_psi, embed)
    df["gl_circ_in"] = df.original_circumference_in.fillna(pd.Series(nominal, df.index))
    df["conductor_height_ft"] = df.conductor_height_ft.fillna(df.height_ft - 1.0)
    df["comm_height_ft"] = df.comm_height_ft.fillna(0.0)
    df["equipment_height_ft"] = df.equipment_height_ft.fillna(0.0)
    df["load_year"] = pd.to_numeric(df.load_year, errors="coerce").fillna(df.install_year)
    flag((df.load_year < df.install_year) | (df.load_year > as_of_year), "load_year",
         "is outside the pole's life")
    for c in ("conductor_height_ft", "comm_height_ft", "equipment_height_ft"):
        flag(df[c] > df.height_ft + 10, c, "is more than 10 ft above the pole top")
    flag((df.comm_diameter_in > 0) & (df.comm_height_ft <= 0), "comm_height_ft", "is required")
    flag((df.equipment_area_ft2 > 0) & (df.equipment_height_ft <= 0),
         "equipment_height_ft", "is required")
    if issues:
        raise PoleDataError(pd.DataFrame(issues, columns=["pole_id", "column", "problem"]))
    df.attrs["as_of_year"] = int(as_of_year)
    return df


def _prepare_inspections(inspections, poles, as_of_year, methods):
    if inspections is None:
        return pd.DataFrame(columns=["row", "age", "method", "strength", "year"])
    ins = _frame(inspections).reset_index(drop=True)
    missing = [c for c in INSPECTION if c not in ins]
    if missing:
        raise ValueError(f"inspections are missing columns {missing}")
    for c in ("strength_remaining", "measured_circumference_in", "shell_in"):
        ins[c] = pd.to_numeric(ins[c], errors="coerce") if c in ins else np.nan
    ins["pole_id"] = ins.pole_id.astype(str)
    row = pd.Series(np.arange(len(poles)), index=poles.pole_id)
    issues = []

    def flag(mask, column, problem):
        for pid in ins.loc[np.asarray(mask, bool), "pole_id"]:
            issues.append((pid, column, problem))

    flag(~ins.pole_id.isin(row.index), "pole_id", "has an inspection but no pole record")
    flag(~ins.method.isin(list(methods)), "method", f"must be one of {list(methods)}")
    flag(ins.strength_remaining.notna() & ~ins.strength_remaining.between(0, 1),
         "strength_remaining", "must be a fraction from 0 to 1")
    nothing = ins[["strength_remaining", "measured_circumference_in", "shell_in"]].isna().all(axis=1)
    flag(nothing, "strength_remaining", "has no measurement")
    if not issues:
        ins["row"] = ins.pole_id.map(row).astype(int)
        inst = poles.install_year.to_numpy()[ins.row]
        flag((ins.year < inst) | (ins.year > as_of_year), "year", "is outside the pole's life")
    if issues:
        raise PoleDataError(pd.DataFrame(issues, columns=["pole_id", "column", "problem"]))
    c0 = poles.gl_circ_in.to_numpy()[ins.row]
    circ = ins.measured_circumference_in.fillna(pd.Series(c0, ins.index)).to_numpy()
    solid = circ / (2 * np.pi)
    shell = np.where(ins.shell_in.isna(), solid, ins.shell_in)
    derived = materials.remaining_strength(c0, circ, shell)
    ins["strength"] = ins.strength_remaining.fillna(pd.Series(derived, ins.index))
    ins["age"] = ins.year - inst
    return ins.sort_values(["row", "year"]).reset_index(drop=True)


@dataclass
class Assessment:
    """Failure probabilities with everything needed to reproduce them."""

    table: pd.DataFrame
    poles: pd.DataFrame
    inspections: pd.DataFrame
    hazard: object
    decay: DecayModel
    direction: str
    backend: str = "rust"
    #: Error model of each inspection method, bundled defaults plus any overrides.
    methods: dict = field(default_factory=lambda: dict(METHODS))

    def plan(self, budget: float, costs: decisions.Costs) -> decisions.Plan:
        """Choose wait, inspect, treat, reinforce or replace for every pole."""
        cons = self.poles.consequence_usd
        if cons.isna().any():
            raise ValueError("every pole needs consequence_usd before work can be planned")
        ev = self.evaluate(costs)
        return decisions.optimize(ev, budget, self.table.below_two_thirds.fillna(False).astype(bool))

    def evaluate(self, costs: decisions.Costs) -> pd.DataFrame:
        """Expected cost, cash and residual risk of every action on every pole."""
        unknown = set(costs.tiers) - set(self.methods)
        if unknown:
            raise ValueError(f"no error model for inspection methods {sorted(unknown)}")
        cols = decisions.EVALUATE_COLUMNS
        if self.backend == "rust":
            ev = pd.DataFrame(native.evaluate(_pack(self), self.poles.consequence_usd, costs, self.methods), columns=cols)
        else:
            parts = []
            for idx, st, p in _blocks(self):
                new = _state(p.assign(age=0.0, load_year=p.install_year), None, _zone_hazard(self, p),
                             self.decay, self.direction)
                parts.append(pd.DataFrame(decisions.evaluate_block(
                    st, new, p.consequence_usd.to_numpy(float), costs, self.methods), columns=cols, index=idx))
            ev = pd.concat(parts).sort_index()
        ev["method"] = np.array(list(costs.tiers))[ev["method"].astype(int)]
        ev.insert(0, "pole_id", self.poles.pole_id.to_numpy())
        return ev

    def explain(self, pole_id, costs: decisions.Costs | None = None) -> str:
        """Markdown trace from inputs to result for one pole.

        Give ``costs`` to add the case for and against each action.
        """
        from .report import explain
        return explain(self, str(pole_id), costs)

    def evidence(self, decay: DecayModel) -> float:
        """Log likelihood of all inspections under another decay model."""
        a = Assessment(None, self.poles, self.inspections, self.hazard, decay, self.direction, self.backend,
                       self.methods)
        if self.backend == "rust":
            return float(native.evidence(_pack(a)).sum())
        return float(sum(st.ln_evidence.sum() for _, st, _ in _blocks(a) if st.ln_evidence is not None))

    def subset(self, rows) -> "Assessment":
        """The same assessment for some of the poles, by row position."""
        rows = np.asarray(rows)
        poles = self.poles.iloc[rows].reset_index(drop=True)
        poles.attrs.update(self.poles.attrs)
        ins = self.inspections
        if len(ins):
            ins = ins[ins["row"].isin(rows)].copy()
            ins["row"] = ins["row"].map({int(r): i for i, r in enumerate(rows)}).astype(int)
            ins = ins.sort_values(["row", "year"]).reset_index(drop=True)
        return Assessment(self.table.iloc[rows].reset_index(drop=True), poles, ins, self.hazard,
                          self.decay, self.direction, self.backend,
                       self.methods)


def _zone_hazard(a, p):
    if isinstance(a.hazard, WindHazard):
        return a.hazard
    return a.hazard[p.wind_zone.iloc[0]]


def _wires(p):
    d = np.where(p.conductor_count > 0, p.conductor_diameter_in, 0.0)
    return [(d * p.conductor_count.to_numpy(float), p.conductor_height_ft.to_numpy(float)),
            (p.comm_diameter_in.to_numpy(float), p.comm_height_ft.to_numpy(float))]


def coefficients(p):
    """Wind moment coefficients for poles that may differ in exposure."""
    cp, cw = np.zeros(len(p)), np.zeros(len(p))
    for e in p.exposure.unique():
        m = (p.exposure == e).to_numpy()
        q = p[m]
        cp[m], cw[m] = loads.wind_moment_coefficients(
            q.height_ft, q.top_circ_in, q.gl_circ_in, q.span_ft.to_numpy(float), _wires(q), e,
            (q.equipment_area_ft2, q.equipment_height_ft))
    return cp, cw


def _state(p, ins, hazard, decay, direction, methods=METHODS):
    cp, cw = coefficients(p)
    mean = materials.moment_capacity_ftlb(p.gl_circ_in, p.fiber_psi)

    def loglik(onset, rate, start):
        out = np.zeros(onset.shape)
        for r in ins.itertuples():
            true = np.clip(start[r.local] - rate[r.local] * np.maximum(r.age - onset[r.local], 0), 0, 1)
            out[r.local] += np.log(inspection_likelihood(r.strength, true, methods[r.method]))
        return out

    return engine.build_state(
        p.age.to_numpy(float), np.asarray(mean, float), p.strength_cov.to_numpy(float), cp, cw,
        p.static_moment_ftlb.to_numpy(float), hazard, decay, p.severity.to_numpy(float),
        direction, loglik if ins is not None and len(ins) else None,
        _evidence_age(p))


def _evidence_age(p):
    """Age when the present load went on.

    A pole standing today has survived at least the past year under it.
    """
    age = p.age.to_numpy(float)
    return np.clip((p.load_year - p.install_year).to_numpy(float), 0, np.maximum(age - 1, 0))


def _pack(a):
    p = a.poles
    cp, cw = coefficients(p)
    m = np.c_[p.age, _evidence_age(p), materials.moment_capacity_ftlb(p.gl_circ_in, p.fiber_psi),
              p.strength_cov, cp, cw, p.static_moment_ftlb, p.severity]
    if isinstance(a.hazard, WindHazard):
        winds, zone = [a.hazard], np.zeros(len(p))
    else:
        names = list(a.hazard)
        winds, zone = list(a.hazard.values()), p.wind_zone.map({z: i for i, z in enumerate(names)})
    return native.pack(m, zone, winds, a.inspections, a.decay, a.direction, a.methods)


def _blocks(a, size=256):
    poles = a.poles
    if isinstance(a.hazard, WindHazard):
        groups = [np.arange(len(poles))]
    else:
        groups = [np.flatnonzero((poles.wind_zone == z).to_numpy()) for z in poles.wind_zone.unique()]
    ins_row = a.inspections["row"].to_numpy(int) if len(a.inspections) else np.array([], int)
    for g in groups:
        for s in range(0, len(g), size):
            idx = g[s:s + size]
            p = poles.iloc[idx]
            local = pd.Series(np.arange(len(idx)), index=idx)
            sub = a.inspections[np.isin(ins_row, idx)]
            if len(sub):
                sub = sub.assign(local=sub["row"].map(local).astype(int))
            yield idx, _state(p, sub, _zone_hazard(a, p), a.decay, a.direction, a.methods), p


def assess(poles: pd.DataFrame, hazard, inspections=None, decay: DecayModel | None = None,
           direction: str = "uniform", backend: str | None = None,
           methods: dict[str, InspectionMethod] | None = None) -> Assessment:
    """Annual and ten year failure probability for each pole.

    Parameters
    ----------
    poles : output of :func:`load_poles`
    hazard : a :class:`WindHazard`, or a dict keyed by the ``wind_zone`` column
    inspections : optional table with ``pole_id``, ``year``, ``method`` and one of
        ``strength_remaining``, ``measured_circumference_in`` or ``shell_in``
    decay : decay prior, ideally one fitted with :func:`polerisk.fit_decay`
    direction : ``"uniform"`` averages wind over all directions,
        ``"perpendicular"`` always blows it square to the line
    backend : ``"rust"`` or ``"python"``, by default the fastest one installed
    methods : your own inspection error models by name, replacing or adding to ``METHODS``
    """
    if "as_of_year" not in poles.attrs:
        raise ValueError("pass poles through load_poles first")
    if direction not in ("uniform", "perpendicular"):
        raise ValueError("direction must be 'uniform' or 'perpendicular'")
    backend = backend or ("rust" if native.available() else "python")
    if backend not in ("rust", "python") or (backend == "rust" and not native.available()):
        raise ValueError(f"backend {backend!r} is not available")
    if not isinstance(hazard, WindHazard):
        lost = set(poles.wind_zone.unique()) - set(hazard)
        if lost:
            raise ValueError(f"no wind hazard given for zones {sorted(map(str, lost))}")
    methods = {**METHODS, **(methods or {})}
    for name, m in methods.items():
        if not isinstance(m, InspectionMethod):
            raise ValueError(f"method {name!r} must be an InspectionMethod")
    ins = _prepare_inspections(inspections, poles, poles.attrs["as_of_year"], methods)
    a = Assessment(None, poles, ins, hazard, decay or DecayModel(), direction, backend, methods)
    if backend == "rust":
        t = pd.DataFrame(native.assess(_pack(a)), columns=native.ASSESS_COLUMNS)
    else:
        t = pd.concat([pd.DataFrame(_summarise(st), index=idx)
                       for idx, st, _ in _blocks(a)]).sort_index()
    t.insert(0, "pole_id", poles.pole_id.to_numpy())
    t.insert(1, "age", poles.age.to_numpy())
    cp, cw = coefficients(poles)
    med = materials.moment_capacity_ftlb(poles.gl_circ_in, poles.fiber_psi) \
        / np.sqrt(1 + poles.strength_cov**2)
    room = np.maximum(med * t.strength_mean - poles.static_moment_ftlb, 0)
    t["breaking_gust_mph"] = np.sqrt(room * np.sqrt(1 + loads.COV_LOAD**2) / (cp + cw))
    t["consequence_usd"] = poles.consequence_usd.to_numpy(float)
    t = t.join(_code(poles, ins))
    a.table = t
    return a


def _summarise(st):
    base = st.exposure(st.age)
    p1 = -np.expm1(-(st.exposure(st.age + 1.0) - base))
    p10 = -np.expm1(-(st.exposure(st.age + 10.0) - base))
    w = st.weight
    r = st.fraction()
    wd = w.sum(axis=2)
    q = engine.weighted_quantile(r, wd, (0.05, 0.95))
    n = len(r)
    qp = engine.weighted_quantile(p1.reshape(n, -1), w.reshape(n, -1), (0.05, 0.95))
    return {
        "pof_1yr": (w * p1).sum(axis=(1, 2)),
        "pof_1yr_low": qp[:, 0], "pof_1yr_high": qp[:, 1],
        "pof_10yr": (w * p10).sum(axis=(1, 2)),
        "strength_mean": (wd * r).sum(axis=1),
        "strength_low": q[:, 0], "strength_high": q[:, 1],
        "prob_decayed": (wd * (r < 1)).sum(axis=1),
    }


def _code(poles, ins):
    """NESC check where a district and grade are given. Uses measured strength only."""
    n = len(poles)
    out = pd.DataFrame({"nesc_adequate_new": pd.array([pd.NA] * n, "boolean"),
                        "below_two_thirds": pd.array([pd.NA] * n, "boolean")}, index=range(n))
    last = ins.groupby("row")["strength"].last() if len(ins) else pd.Series(dtype=float)
    strength = np.ones(n)
    strength[last.index.to_numpy(int)] = last.to_numpy()
    has = np.zeros(n, bool)
    has[last.index.to_numpy(int)] = True
    known = (poles.nesc_district.notna() & poles.nesc_grade.notna()).to_numpy()
    for (d, g), sub in poles[known].groupby(["nesc_district", "nesc_grade"]):
        i = sub.index.to_numpy()
        wires = [(sub.comm_diameter_in.to_numpy(float), sub.comm_height_ft.to_numpy(float))]
        wires += [(np.where(sub.conductor_count > k, sub.conductor_diameter_in, 0.0),
                   sub.conductor_height_ft.to_numpy(float))
                  for k in range(int(sub.conductor_count.max()))]
        c = loads.code_check(sub.height_ft.to_numpy(float), sub.top_circ_in.to_numpy(float),
                             sub.gl_circ_in.to_numpy(float), sub.fiber_psi.to_numpy(float),
                             sub.span_ft.to_numpy(float), wires, strength[i], d, g,
                             sub.static_moment_ftlb.to_numpy(float))
        out.loc[i, "nesc_adequate_new"] = np.asarray(c.adequate_when_new)
        out.loc[i[has[i]], "below_two_thirds"] = np.asarray(c.below_two_thirds)[has[i]]
    return out
