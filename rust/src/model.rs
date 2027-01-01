//! Single pole reliability state. Mirrors `engine.py`, which is the reference
//! implementation the test suite compares this one with.

pub const N_R: usize = 81;
pub const NZ: usize = 5;
const MAX_HAZARD: f64 = 20.0;
const TABLE_STEP: f64 = 0.005;
const TABLE_LO: f64 = -12.0;
const TABLE_HI: f64 = 12.0;

#[inline]
pub fn phi(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Annual maximum wind at one site, with a lookup for poles without steady load.
pub struct Wind {
    v2: Vec<f64>,
    p: Vec<f64>,
    s_load: f64,
    k_load: f64,
    table: Vec<f64>,
    ln_ref: f64,
}

impl Wind {
    pub fn new(v: &[f64], p: &[f64], cov_load: f64) -> Self {
        let s_load = (cov_load * cov_load).ln_1p().sqrt();
        let k_load = 1.0 / (1.0 + cov_load * cov_load).sqrt();
        let v2: Vec<f64> = v.iter().map(|x| (x * x).max(1e-12)).collect();
        let mean_v2: f64 = v2.iter().zip(p).map(|(a, b)| a * b).sum();
        let ln_ref = mean_v2.ln();
        let n = ((TABLE_HI - TABLE_LO) / TABLE_STEP).round() as usize + 1;
        // Failure chance as a function of ln(capacity / unit moment) - ln_ref.
        let table = (0..n)
            .map(|i| {
                let u = TABLE_LO + i as f64 * TABLE_STEP + ln_ref;
                v2.iter()
                    .zip(p)
                    .map(|(x, w)| w * phi(((x * k_load).ln() - u) / s_load))
                    .sum()
            })
            .collect();
        Wind { v2, p: p.to_vec(), s_load, k_load, table, ln_ref }
    }

    /// Yearly failure probability at log capacity `ln_c`.
    fn failure(&self, ln_c: f64, unit: f64, steady: f64) -> f64 {
        if steady <= 0.0 {
            let x = (ln_c - unit.max(1e-300).ln() - self.ln_ref - TABLE_LO) / TABLE_STEP;
            if x <= 0.0 {
                return self.table[0];
            }
            let i = x as usize;
            if i + 1 >= self.table.len() {
                return 0.0;
            }
            let f = x - i as f64;
            return self.table[i] * (1.0 - f) + self.table[i + 1] * f;
        }
        self.v2
            .iter()
            .zip(&self.p)
            .map(|(x, w)| w * phi(((unit * x * self.k_load + steady).ln() - ln_c) / self.s_load))
            .sum()
    }
}

/// Decay prior and strength quadrature shared by the whole fleet.
pub struct Grid {
    pub onset: Vec<f64>,
    pub rate: Vec<f64>,
    /// Strength before decay, 1 unless the pole was damaged.
    pub start: Vec<f64>,
    pub ln_w: Vec<f64>,
    pub z: Vec<f64>,
    pub ln_wz: Vec<f64>,
    pub theta: Vec<f64>,
}

#[derive(Clone, Copy)]
pub struct Pole {
    pub age: f64,
    pub evidence_age: f64,
    pub mean_moment: f64,
    pub cov_strength: f64,
    pub cp: f64,
    pub cw: f64,
    pub steady: f64,
    pub severity: f64,
}

#[derive(Clone, Copy)]
pub struct Reading {
    pub age: f64,
    pub strength: f64,
    pub sd: f64,
    pub miss: f64,
}

/// Share of misses where the crew overlooks all of the decay. In the rest it
/// finds some and understates the loss, by any amount with equal chance.
const TOTAL_MISS: f64 = 0.5;

fn density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Integral of the standard normal distribution function.
fn psi(x: f64) -> f64 {
    x * phi(x) + density(x)
}

fn mix(seen: f64, sound: f64, partial: f64, miss: f64) -> f64 {
    (1.0 - miss) * seen + miss * (TOTAL_MISS * sound + (1.0 - TOTAL_MISS) * partial)
}

/// Likelihood of a reading. See `inspection_likelihood` in `decay.py`.
fn likelihood(r: f64, o: &Reading) -> f64 {
    let (sd, m) = (o.sd, o.strength);
    let gap = (1.0 - r).max(1e-6);
    let l = if m >= 0.999 {
        let partial = sd * (psi(0.0) - psi(-gap / sd)) / gap;
        mix(phi((r - 1.0) / sd), 0.5, partial, o.miss)
    } else {
        let partial = (phi((m - 1.0 + gap) / sd) - phi((m - 1.0) / sd)) / gap;
        mix(density((m - r) / sd) / sd, density((m - 1.0) / sd) / sd, partial, o.miss)
    };
    l + 1e-6
}

pub struct State {
    pub n: usize,
    pub age: f64,
    onset: Vec<f64>,
    rate: Vec<f64>,
    start: Vec<f64>,
    table: Vec<[f64; NZ]>,
    cum: Vec<[f64; NZ]>,
    /// Posterior weights by decay node, then strength node.
    pub w: Vec<[f64; NZ]>,
    /// Log chance of the inspection readings, given that the pole still stands.
    pub ln_evidence: f64,
}

#[inline]
fn look(t: &[[f64; NZ]], r: f64) -> [f64; NZ] {
    let x = r * (N_R - 1) as f64;
    let i = (x as usize).min(N_R - 2);
    let f = x - i as f64;
    let mut out = [0.0; NZ];
    for k in 0..NZ {
        out[k] = t[i][k] + (t[i + 1][k] - t[i][k]) * f;
    }
    out
}

impl State {
    pub fn new(p: &Pole, readings: &[Reading], wind: &Wind, g: &Grid) -> Self {
        let s_r = (p.cov_strength * p.cov_strength).ln_1p().sqrt();
        let base = p.mean_moment.ln() - 0.5 * s_r * s_r;
        let units: Vec<f64> = g
            .theta
            .iter()
            .map(|t| (p.cp * t.cos()).hypot(p.cp * t.sin() + p.cw * t.sin().powi(2)))
            .collect();
        let step = 1.0 / (N_R - 1) as f64;
        let mut table = vec![[0.0; NZ]; N_R];
        for (i, row) in table.iter_mut().enumerate() {
            let ln_r = (i as f64 * step).max(1e-3).ln();
            for (k, cell) in row.iter_mut().enumerate() {
                let c = ln_r + base + s_r * g.z[k];
                let q: f64 = units.iter().map(|u| wind.failure(c, *u, p.steady)).sum();
                let q = (q / units.len() as f64).clamp(0.0, 1.0 - 1e-12);
                *cell = (-(-q).ln_1p()).min(MAX_HAZARD);
            }
        }
        let mut cum = vec![[0.0; NZ]; N_R];
        for i in 1..N_R {
            for k in 0..NZ {
                cum[i][k] = cum[i - 1][k] + 0.5 * (table[i][k] + table[i - 1][k]) * step;
            }
        }
        let n = g.onset.len();
        let mut s = State {
            n,
            age: p.age,
            onset: g.onset.iter().map(|o| o / p.severity).collect(),
            rate: g.rate.iter().map(|r| r * p.severity).collect(),
            start: g.start.clone(),
            table,
            cum,
            w: vec![[0.0; NZ]; n],
            ln_evidence: 0.0,
        };
        let (mut seen_sum, mut stand_sum) = (0.0, 0.0);
        let mut top = f64::NEG_INFINITY;
        for j in 0..n {
            let seen: f64 = readings
                .iter()
                .map(|o| likelihood(s.fraction_at(j, o.age), o).ln())
                .sum();
            let (now, before) = (s.exposure(j, p.age), s.exposure(j, p.evidence_age));
            for k in 0..NZ {
                let l = g.ln_w[j] + g.ln_wz[k] + seen - now[k] + before[k];
                s.w[j][k] = l;
                stand_sum += (l - seen).exp();
                seen_sum += l.exp();
                top = top.max(l);
            }
        }
        s.ln_evidence = seen_sum.max(1e-300).ln() - stand_sum.max(1e-300).ln();
        let mut total = 0.0;
        for row in s.w.iter_mut() {
            for x in row.iter_mut() {
                *x = (*x - top).exp();
                total += *x;
            }
        }
        s.w.iter_mut().for_each(|row| row.iter_mut().for_each(|x| *x /= total));
        s
    }

    /// Strength fraction of decay node `j` at a pole age.
    pub fn fraction_at(&self, j: usize, age: f64) -> f64 {
        (self.start[j] - self.rate[j] * (age - self.onset[j]).max(0.0)).clamp(0.0, 1.0)
    }

    pub fn hazard(&self, r: f64) -> [f64; NZ] {
        look(&self.table, r)
    }

    /// Cumulative hazard from installation to `age`.
    pub fn exposure(&self, j: usize, age: f64) -> [f64; NZ] {
        let since = (age - self.onset[j]).max(0.0);
        let sound = age.min(self.onset[j]);
        let now = look(&self.cum, self.fraction_at(j, age));
        let first = look(&self.cum, self.start[j]);
        let steady = look(&self.table, self.start[j]);
        let spent = (since - self.start[j] / self.rate[j]).max(0.0);
        let mut h = [0.0; NZ];
        for k in 0..NZ {
            h[k] = sound * steady[k]
                + (first[k] - now[k]) / self.rate[j]
                + spent * self.table[0][k];
        }
        h
    }
}

/// First value whose cumulative weight reaches `q`, for values sorted ascending.
fn quantile(sorted: &[(f64, f64)], q: f64) -> f64 {
    let total: f64 = sorted.iter().map(|x| x.1).sum();
    let mut c = 0.0;
    for (v, w) in sorted {
        c += w;
        if c / total >= q {
            return *v;
        }
    }
    sorted.last().map_or(f64::NAN, |x| x.0)
}

pub fn summarise(s: &State) -> [f64; 8] {
    let mut by_r = Vec::with_capacity(s.n);
    let mut by_p = Vec::with_capacity(s.n * NZ);
    let (mut p1, mut p10, mut mean, mut decayed) = (0.0, 0.0, 0.0, 0.0);
    for j in 0..s.n {
        let (h0, h1, h10) =
            (s.exposure(j, s.age), s.exposure(j, s.age + 1.0), s.exposure(j, s.age + 10.0));
        let r = s.fraction_at(j, s.age);
        let wd: f64 = s.w[j].iter().sum();
        for k in 0..NZ {
            let a = -(-(h1[k] - h0[k])).exp_m1();
            p1 += s.w[j][k] * a;
            p10 -= s.w[j][k] * (-(h10[k] - h0[k])).exp_m1();
            by_p.push((a, s.w[j][k]));
        }
        mean += wd * r;
        if r < 1.0 {
            decayed += wd;
        }
        by_r.push((r, wd));
    }
    by_r.sort_by(|a, b| a.0.total_cmp(&b.0));
    by_p.sort_by(|a, b| a.0.total_cmp(&b.0));
    [
        p1, quantile(&by_p, 0.05), quantile(&by_p, 0.95), p10, mean,
        quantile(&by_r, 0.05), quantile(&by_r, 0.95), decayed,
    ]
}

#[derive(Clone, Copy)]
pub struct Tier {
    pub price: f64,
    pub sd: f64,
    pub miss: f64,
}

/// Costs and planning terms. Arrays of four are wait, treat, reinforce, replace.
pub struct Terms {
    pub horizon: usize,
    /// Year of the second decision, zero for a single stage.
    pub revisit: usize,
    pub discount: f64,
    pub treat_life: f64,
    pub reinforce_strength: f64,
    pub emergency: f64,
    pub tiers: Vec<Tier>,
    pub charge_now: [f64; 4],
    pub charge_later: [f64; 4],
    pub cash: [f64; 4],
}

/// Discounted failure chance between two years for wait, treat and reinforce
/// taken in year `start`, with the chance of still standing at `start`.
fn failure_cost(s: &State, t: &Terms, start: usize, end: usize) -> Vec<([f64; 3], f64)> {
    let m = start as f64;
    (0..s.n)
        .map(|j| {
            let base = s.exposure(j, s.age);
            let at = s.exposure(j, s.age + m);
            let r = s.fraction_at(j, s.age + m);
            let now = s.hazard(r);
            let fixed = s.hazard(r.max(t.reinforce_strength));
            let mut alive = [0.0; NZ];
            let mut reach = 0.0;
            for k in 0..NZ {
                alive[k] = (-(at[k] - base[k]).max(0.0)).exp();
                reach += s.w[j][k] * alive[k];
            }
            let mut out = [0.0; 3];
            let mut prev = [alive; 3];
            for y in start + 1..=end {
                let d = (1.0 + t.discount).powi(-(y as i32));
                let span = (y - start) as f64;
                let held = span.min(t.treat_life);
                let wait = s.exposure(j, s.age + y as f64);
                let later = s.exposure(j, s.age + y as f64 - held);
                for k in 0..NZ {
                    let h = [wait[k] - at[k], now[k] * held + later[k] - at[k], fixed[k] * span];
                    for a in 0..3 {
                        let left = alive[k] * (-h[a].max(0.0)).exp();
                        out[a] += s.w[j][k] * d * (prev[a][k] - left);
                        prev[a][k] = left;
                    }
                }
            }
            (out, reach)
        })
        .collect()
}

const BINS: usize = 10;
const OUT: usize = BINS + 1;

/// Chance of each report given the true strength. Report 0 is sound.
struct Reporter {
    tier: Tier,
    /// Distribution function and its integral at each bin edge, for a sound pole.
    sound: [(f64, f64); OUT],
}

impl Reporter {
    fn new(tier: Tier) -> Self {
        let sound = std::array::from_fn(|i| {
            let x = (i as f64 / BINS as f64 - 1.0) / tier.sd;
            (phi(x), psi(x))
        });
        Reporter { tier, sound }
    }

    fn outcomes(&self, r: f64) -> [f64; OUT] {
        let t = &self.tier;
        let gap = (1.0 - r).max(1e-6);
        let mut p = [0.0; OUT];
        let mut last = 0.0;
        for i in 1..=BINS {
            let x = (i as f64 / BINS as f64 - 1.0 + gap) / t.sd;
            let seen = phi(x);
            let partial = t.sd * (x * seen + density(x) - self.sound[i].1) / gap;
            let below = mix(seen, self.sound[i].0, partial, t.miss);
            p[i] = below - last;
            last = below;
        }
        p[0] = 1.0 - last;
        p
    }
}

/// Everything that can follow a decision taken in one year, by decay node.
struct Stage {
    risk: Vec<[f64; 4]>,
    cost: Vec<[f64; 4]>,
    alive: Vec<f64>,
}

fn stage(s: &State, fresh: &State, t: &Terms, loss: f64, start: usize, charge: &[f64; 4]) -> Stage {
    let new: f64 = failure_cost(fresh, t, 0, t.horizon - start).iter().map(|x| x.0[0]).sum();
    let d = (1.0 + t.discount).powi(-(start as i32));
    let part = failure_cost(s, t, start, t.horizon);
    let risk: Vec<[f64; 4]> = part
        .iter()
        .map(|(x, a)| [x[0] * loss, x[1] * loss, x[2] * loss, a * new * d * loss])
        .collect();
    let alive: Vec<f64> = part.iter().map(|x| x.1).collect();
    let cost = risk
        .iter()
        .zip(&alive)
        .map(|(r, a)| std::array::from_fn(|k| r[k] + a * charge[k]))
        .collect();
    Stage { risk, cost, alive }
}

fn argmin(x: &[f64]) -> usize {
    (1..x.len()).fold(0, |b, i| if x[i] < x[b] { i } else { b })
}

/// A second look in the revisit year.
struct Second<'a> {
    early: Vec<f64>,
    late: Stage,
    reports: Vec<Vec<[f64; OUT]>>,
    discount: f64,
    t: &'a Terms,
}

impl Second<'_> {
    /// Cost, risk and later cash when decay nodes carry extra weight `f`.
    fn value(&self, tier: usize, f: impl Fn(usize) -> f64) -> [f64; 3] {
        let mut c = [[0.0; 4]; OUT];
        let mut r = [[0.0; 4]; OUT];
        let mut mass = [0.0; OUT];
        let (mut early, mut alive) = (0.0, 0.0);
        for (j, q) in self.reports[tier].iter().enumerate() {
            let x = f(j);
            early += x * self.early[j];
            alive += x * self.late.alive[j];
            for o in 0..OUT {
                let y = x * q[o];
                mass[o] += y * self.late.alive[j];
                for a in 0..4 {
                    c[o][a] += y * self.late.cost[j][a];
                    r[o][a] += y * self.late.risk[j][a];
                }
            }
        }
        let price = self.t.tiers[tier].price;
        let mut v = [early + self.discount * price * alive, early, price * alive];
        for o in 0..OUT {
            let b = argmin(&c[o]);
            v[0] += c[o][b];
            v[1] += r[o][b];
            v[2] += mass[o] * self.t.cash[b];
        }
        v
    }
}

pub const EVALUATE: usize = 24;

/// Cost, cash and risk for wait, revisit, inspect, treat, reinforce, replace, then
/// later cash for revisit and inspect, value of inspection, value of perfect
/// information, chance an inspection changes the action, and the chosen tier.
pub fn evaluate(s: &State, fresh: &State, consequence: f64, t: &Terms) -> [f64; EVALUATE] {
    let loss = consequence + t.emergency;
    let now = stage(s, fresh, t, loss, 0, &t.charge_now);
    let sum = |x: &Vec<[f64; 4]>, a: usize| x.iter().map(|r| r[a]).sum::<f64>();
    let total: [f64; 4] = std::array::from_fn(|a| sum(&now.cost, a));
    let risk: [f64; 4] = std::array::from_fn(|a| sum(&now.risk, a));
    let wd: Vec<f64> = s.w.iter().map(|x| x.iter().sum()).collect();
    let see = |tier: &Tier, years: f64| -> Vec<[f64; OUT]> {
        let crew = Reporter::new(*tier);
        (0..s.n).map(|j| crew.outcomes(s.fraction_at(j, s.age + years))).collect()
    };
    let low = |x: &[f64; 4]| x.iter().cloned().fold(f64::INFINITY, f64::min);

    let second = (t.revisit > 0).then(|| Second {
        early: failure_cost(s, t, 0, t.revisit).iter().map(|x| x.0[0] * loss).collect(),
        late: stage(s, fresh, t, loss, t.revisit, &t.charge_later),
        reports: t.tiers.iter().map(|k| see(k, t.revisit as f64)).collect(),
        discount: (1.0 + t.discount).powi(-(t.revisit as i32)),
        t,
    });
    let mut again = [f64::INFINITY, risk[0], 0.0];
    let mut later = 0;
    let mut perfect = 0.0;
    match &second {
        Some(x) => {
            for k in 0..t.tiers.len() {
                let v = x.value(k, |_| 1.0);
                if v[0] < again[0] {
                    again = v;
                    later = k;
                }
            }
            for j in 0..s.n {
                perfect += low(&now.cost[j]).min(x.early[j] + low(&x.late.cost[j]));
            }
        }
        None => perfect = now.cost.iter().map(low).sum(),
    }
    let options = [total[0], total[1], total[2], total[3], again[0]];
    let default = argmin(&options);
    let best_now = options[default];

    // cost, cash, risk, later cash, value, chance of change, tier
    let mut best = [f64::INFINITY; 7];
    for (i, tier) in t.tiers.iter().enumerate() {
        let pr = see(tier, 0.0);
        let (mut after, mut cash, mut left, mut next, mut change) = (0.0, tier.price, 0.0, 0.0, 0.0);
        for o in 0..OUT {
            let mut c = [0.0, 0.0, 0.0, 0.0, f64::INFINITY];
            let mut r = [0.0; 5];
            let mut mass = 0.0;
            for j in 0..s.n {
                mass += pr[j][o] * wd[j];
                for a in 0..4 {
                    c[a] += pr[j][o] * now.cost[j][a];
                    r[a] += pr[j][o] * now.risk[j][a];
                }
            }
            let mut v = [0.0; 3];
            if let Some(x) = &second {
                v = x.value(later, |j| pr[j][o]);
                c[4] = v[0];
                r[4] = v[1];
            }
            let b = argmin(&c);
            after += c[b];
            left += r[b];
            if b == 4 {
                next += v[2];
            } else {
                cash += mass * t.cash[b];
            }
            if b != default {
                change += mass;
            }
        }
        if tier.price + after < best[0] {
            best = [tier.price + after, cash, left, next, best_now - after, change, i as f64];
        }
    }
    [
        total[0], again[0], best[0], total[1], total[2], total[3],
        0.0, 0.0, best[1], t.cash[1], t.cash[2], t.cash[3],
        risk[0], again[1], best[2], risk[1], risk[2], risk[3],
        again[2], best[3], best[4], best_now - perfect, best[5], best[6],
    ]
}
