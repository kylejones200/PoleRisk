"""What to do with each pole, and what a budget should buy first."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .decay import METHODS, outcome_probabilities

#: ``revisit`` spends nothing today, inspects in ``Costs.revisit_year`` and acts on the result.
ACTIONS = ("wait", "revisit", "inspect", "treat", "reinforce", "replace")
FIXES = ("wait", "treat", "reinforce", "replace")


@dataclass(frozen=True)
class Costs:
    """Unit costs in dollars and planning assumptions.

    The four unit costs have no defaults because they are yours to supply.
    ``inspect`` maps each inspection method you can buy to its price, and the
    planner picks the best one for each pole. A single number prices an
    excavated inspection. ``emergency_replace`` defaults to ``replace``.
    """

    inspect: float | dict[str, float]
    treat: float
    reinforce: float
    replace: float
    emergency_replace: float | None = None
    discount_rate: float = 0.05
    horizon_years: int = 10
    #: Year of the second decision. Set to 0 to plan a single stage.
    revisit_year: int = 3
    treat_life: float = 10.0
    reinforce_life: float = 15.0
    replace_life: float = 50.0
    #: Reinforced groundline strength as a share of the original pole.
    reinforce_strength: float = 1.0

    def __post_init__(self):
        for name in ("treat", "reinforce", "replace"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} cost must be positive")
        if not self.tiers or any(not c > 0 for c in self.tiers.values()):
            raise ValueError("inspect needs at least one method, each with a positive cost")
        if self.horizon_years < 1 or self.discount_rate < 0:
            raise ValueError("horizon must be at least 1 year and the discount rate non-negative")
        if not 0 <= self.revisit_year < self.horizon_years:
            raise ValueError("revisit_year must fall inside the horizon, or be 0")

    @property
    def tiers(self) -> dict[str, float]:
        return self.inspect if isinstance(self.inspect, dict) else {"excavate": self.inspect}

    def charge(self, cost, life, years=None):
        """Share of a capital cost that falls inside ``years`` of use."""
        def annuity(n):
            d = self.discount_rate
            return n if d == 0 else (1 - (1 + d) ** -n) / d
        return cost * min(1.0, annuity(years or self.horizon_years) / annuity(life))

    def charges(self, start=0):
        """Capital charges for FIXES bought in year ``start``, in today's money."""
        y = self.horizon_years - start
        d = (1 + self.discount_rate) ** -float(start)
        return np.array([0.0, self.charge(self.treat, self.treat_life, y),
                         self.charge(self.reinforce, self.reinforce_life, y),
                         self.charge(self.replace, self.replace_life, y)]) * d

    @property
    def cash(self):
        return np.array([0.0, self.treat, self.reinforce, self.replace])


def failure_cost(state, costs: Costs, start=0, end=None):
    """Discounted chance of failing between two years, by action and decay node.

    The action is taken in year ``start`` on poles still standing then. Returns
    wait, treat and reinforce stacked on the last axis, and the chance of
    reaching ``start``.
    """
    end = costs.horizon_years if end is None else end
    w = state.weight
    base = state.exposure(state.age)
    at = state.exposure(state.age + start)
    r = state.fraction(start)
    now_h = state.hazard(r)
    fixed_h = state.hazard(np.maximum(r, costs.reinforce_strength))
    alive = np.exp(-np.maximum(at - base, 0))
    prev = [alive, alive, alive]
    out = np.zeros(w.shape[:2] + (3,))
    for y in range(start + 1, end + 1):
        d = (1 + costs.discount_rate) ** -float(y)
        k = y - start
        held = min(k, costs.treat_life)
        h = (state.exposure(state.age + y) - at,
             now_h * held + state.exposure(state.age + y - held) - at,
             fixed_h * k)
        for a in range(3):
            s = alive * np.exp(-np.maximum(h[a], 0))
            out[:, :, a] += d * (w * (prev[a] - s)).sum(axis=2)
            prev[a] = s
    return out, (w * alive).sum(axis=2)


def evaluate_block(state, fresh, consequence, costs: Costs, methods=METHODS):
    """Expected cost, cash and risk of every action for a block of poles.

    Inspections are valued by simulating what the crew would report, given
    each possible true condition, then choosing the best response to each
    report. Responses include looking again in ``revisit_year``.
    """
    emergency = costs.replace if costs.emergency_replace is None else costs.emergency_replace
    loss = (np.asarray(consequence, float) + emergency)[:, None, None]
    m, tiers = costs.revisit_year, costs.tiers
    w = state.weight.sum(axis=2)
    n = len(w)

    def stage(start):
        part, alive = failure_cost(state, costs, start)
        new = failure_cost(fresh, costs, 0, costs.horizon_years - start)[0][:, :, 0].sum(axis=1)
        d = (1 + costs.discount_rate) ** -float(start)
        risk = np.concatenate([part, (alive * (new * d)[:, None])[:, :, None]], axis=2) * loss
        return risk, risk + alive[:, :, None] * costs.charges(start), alive

    def reports(name, years):
        return outcome_probabilities(state.fraction(years), methods[name])

    def pick(x, i):
        return np.take_along_axis(x, i[..., None], -1)[..., 0]

    now_risk, now_cost, _ = stage(0)
    total = now_cost.sum(axis=1)
    cash = costs.cash
    future = np.zeros((n, len(ACTIONS)))

    if m:
        early = failure_cost(state, costs, 0, m)[0][:, :, 0] * loss[:, :, 0]
        late_risk, late_cost, alive = stage(m)
        d = (1 + costs.discount_rate) ** -float(m)

        def revisit(weight, name):
            """Cost, risk and later cash of a second look, with nodes reweighted."""
            q = reports(name, m) * weight[:, :, None]
            c = np.einsum("pnq,pna->pqa", q, late_cost)
            b = c.argmin(axis=2)
            e = (weight * early).sum(axis=1)
            a = (weight * alive).sum(axis=1)
            return (e + d * tiers[name] * a + pick(c, b).sum(axis=1),
                    e + pick(np.einsum("pnq,pna->pqa", q, late_risk), b).sum(axis=1),
                    tiers[name] * a + (np.einsum("pnq,pn->pq", q, alive) * cash[b]).sum(axis=1))

        second = np.stack([np.stack(revisit(np.ones_like(w), k)) for k in tiers])
        later = second[:, 0].argmin(axis=0)
        rv_cost, rv_risk, rv_cash = (second[later, i, np.arange(n)] for i in range(3))
        pathwise = np.minimum(now_cost.min(axis=2), early + late_cost.min(axis=2))
    else:
        rv_cost, rv_risk, rv_cash = np.full(n, np.inf), now_risk[:, :, 0].sum(axis=1), np.zeros(n)
        pathwise = now_cost.min(axis=2)

    options = np.column_stack([total, rv_cost])
    default, best_now = options.argmin(axis=1), options.min(axis=1)

    results = []
    for name, price in tiers.items():
        pr = reports(name, 0)
        k = pr.shape[2]
        c = np.full((n, k, 5), np.inf)
        rk = np.zeros((n, k, 5))
        c[:, :, :4] = np.einsum("pno,pna->poa", pr, now_cost)
        rk[:, :, :4] = np.einsum("pno,pna->poa", pr, now_risk)
        fut = np.zeros((n, k))
        if m:
            for o in range(k):
                for t, tier in enumerate(tiers):
                    sel = later == t
                    if sel.any():
                        x = revisit(pr[:, :, o], tier)
                        c[sel, o, 4], rk[sel, o, 4], fut[sel, o] = (v[sel] for v in x)
        b = c.argmin(axis=2)
        mass = np.einsum("pno,pn->po", pr, w)
        after = pick(c, b).sum(axis=1)
        results.append(np.column_stack([
            price + after, price + (mass * np.append(cash, 0.0)[b]).sum(axis=1),
            pick(rk, b).sum(axis=1), np.where(b == 4, fut, 0).sum(axis=1), best_now - after,
            (mass * (b != default[:, None])).sum(axis=1)]))
    res = np.stack(results)
    tier = res[:, :, 0].argmin(axis=0)
    ins = res[tier, np.arange(n)]

    risk = now_risk.sum(axis=1)
    i_rv, i_in = ACTIONS.index("revisit"), ACTIONS.index("inspect")
    future[:, i_rv], future[:, i_in] = rv_cash, ins[:, 3]
    return np.column_stack([
        total[:, 0], rv_cost, ins[:, 0], total[:, 1:],
        np.zeros((n, 2)), ins[:, 1], np.tile(cash[1:], (n, 1)),
        risk[:, 0], rv_risk, ins[:, 2], risk[:, 1:],
        future[:, i_rv], future[:, i_in], ins[:, 4], best_now - pathwise.sum(axis=1), ins[:, 5], tier])


EVALUATE_COLUMNS = [f"{k}_{a}" for k in ("cost", "cash", "risk") for a in ACTIONS] + [
    "later_cash_revisit", "later_cash_inspect", "value_of_inspection",
    "value_of_perfect_information", "chance_inspection_changes_action", "method"]


@dataclass
class Plan:
    """A costed list of actions that fits the budget."""

    table: pd.DataFrame
    budget: float
    spent: float
    risk_before: float
    risk_after: float
    net_benefit: float
    #: Upper limit on the extra net benefit any other plan could reach.
    optimality_gap: float
    #: Net dollars returned by the next dollar of budget, zero when unconstrained.
    marginal_return: float
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> pd.Series:
        s = pd.Series({
            "budget": self.budget, "spent": self.spent,
            "risk_before": self.risk_before, "risk_after": self.risk_after,
            "net_benefit": self.net_benefit, "optimality_gap": self.optimality_gap,
            "marginal_return": self.marginal_return,
            "later_cash": self.table.later_cash.sum(),
        })
        counts = self.table["action"].value_counts()
        for a in ACTIONS:
            s[f"poles_{a}"] = int(counts.get(a, 0))
        return s


def optimize(ev: pd.DataFrame, budget: float, mandatory=None) -> Plan:
    """Choose one action per pole to minimise expected cost within a cash budget.

    This is a multiple choice knapsack. Steps along each pole's efficient
    frontier are bought in order of net benefit per dollar. That order is
    optimal for the relaxed problem, so the distance to the true optimum is
    known and reported.

    Poles flagged ``mandatory`` must be reinforced or replaced and are funded
    first. If the budget cannot cover them all, those with the most net benefit
    per dollar go first and the shortfall is reported in ``warnings``.
    """
    if not budget >= 0:
        raise ValueError("budget must be zero or more")
    n = len(ev)
    must = np.zeros(n, bool) if mandatory is None else np.asarray(mandatory, bool)
    cost = ev[[f"cost_{a}" for a in ACTIONS]].to_numpy()
    cash = ev[[f"cash_{a}" for a in ACTIONS]].to_numpy()
    choice = np.zeros(n, int)
    left = float(budget)
    warnings = []

    fix = np.array([ACTIONS.index("reinforce"), ACTIONS.index("replace")])
    unfunded = 0
    base_choice = np.zeros(n, int)
    if must.any():
        idx = np.flatnonzero(must)
        cheap = fix[cash[np.ix_(idx, fix)].argmin(axis=1)]
        urgency = (cost[idx, 0] - cost[idx, cheap]) / cash[idx, cheap]
        rank = np.argsort(-urgency, kind="stable")
        for i, a in zip(idx[rank], cheap[rank]):
            if cash[i, a] <= left:
                base_choice[i] = a
                left -= cash[i, a]
            else:
                unfunded += 1
        if unfunded:
            warnings.append(f"{unfunded} poles below the two thirds strength rule are not funded")
    # poles start at their best free option, which is to wait or to revisit later
    free = np.where(cash == 0, cost, np.inf).argmin(axis=1)
    base_choice = np.where(must, base_choice, free)
    choice[:] = base_choice

    steps = []
    for i in range(n):
        if must[i] and base_choice[i] == 0:
            continue
        allowed = fix if must[i] else np.arange(len(ACTIONS))
        cur = base_choice[i]
        while True:
            dc = cash[i, allowed] - cash[i, cur]
            gain = cost[i, cur] - cost[i, allowed]
            ok = (gain > 0) & (dc > 0)
            if not ok.any():
                break
            rate = np.where(ok, gain / np.where(ok, dc, 1), -np.inf)
            j = int(rate.argmax())
            steps.append((rate[j], i, int(allowed[j]), dc[j], gain[j]))
            cur = int(allowed[j])
    steps.sort(key=lambda s: -s[0])

    marginal, blocked = 0.0, set()
    room = left
    relaxed_left, relaxed_gain, got = left, 0.0, 0.0
    for rate, i, a, dc, gain in steps:
        if relaxed_left > 0:
            take = min(1.0, relaxed_left / dc)
            relaxed_gain += take * gain
            relaxed_left -= take * dc
            if take < 1:
                marginal = rate
        elif marginal == 0.0:
            marginal = rate
        if i in blocked:
            continue
        if dc <= room:
            choice[i] = a
            room -= dc
            got += gain
        else:
            blocked.add(i)
    bound_extra = max(0.0, relaxed_gain - got)

    rows = np.arange(n)
    looks = [ACTIONS.index("revisit"), ACTIONS.index("inspect")]
    risk = ev[[f"risk_{a}" for a in ACTIONS]].to_numpy()
    t = pd.DataFrame({
        "pole_id": ev["pole_id"].to_numpy(),
        "action": np.array(ACTIONS)[choice],
        "cash": cash[rows, choice],
        "risk_before": risk[:, 0],
        "risk_after": risk[rows, choice],
        "net_benefit": cost[:, 0] - cost[rows, choice],
        "inspection_method": np.where(np.isin(choice, looks), ev["method"].to_numpy(), None),
        "later_cash": np.select([choice == looks[0], choice == looks[1]],
                                [ev["later_cash_revisit"], ev["later_cash_inspect"]], 0.0),
        "value_of_inspection": ev["value_of_inspection"].to_numpy(),
        "value_of_perfect_information": ev["value_of_perfect_information"].to_numpy(),
        "chance_inspection_changes_action": ev["chance_inspection_changes_action"].to_numpy(),
        "mandatory": must,
    })
    t["benefit_per_dollar"] = np.where(t.cash > 0, t.net_benefit / t.cash.where(t.cash > 0, 1), 0)
    t = t.sort_values(["mandatory", "benefit_per_dollar"], ascending=False, kind="stable")
    return Plan(t.reset_index(drop=True), float(budget), float(t.cash.sum()),
                float(t.risk_before.sum()), float(t.risk_after.sum()),
                float(t.net_benefit.sum()), float(bound_extra), float(marginal), warnings)
