//! Python bindings. Each pole is independent, so rayon spreads them over cores.
mod model;

use model::{Grid, Pole, Reading, State, Terms, Tier, Wind};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

struct Fleet {
    poles: Vec<Pole>,
    zone: Vec<usize>,
    start: Vec<usize>,
    readings: Vec<Reading>,
    winds: Vec<Wind>,
    grid: Grid,
}

fn table(a: &PyReadonlyArray2<f64>, cols: usize, name: &str) -> PyResult<Vec<Vec<f64>>> {
    let v = a.as_array();
    if v.ncols() != cols {
        return Err(PyValueError::new_err(format!("{name} needs {cols} columns")));
    }
    Ok(v.rows().into_iter().map(|r| r.to_vec()).collect())
}

/// Python side inputs for one fleet.
///
/// poles     age, evidence age, mean moment, strength cov, cp, cw, steady, severity
/// readings  pole row, age, strength, sd, miss, sorted by pole row
/// winds     one (speeds, probabilities) pair per zone
#[derive(FromPyObject)]
struct Input<'py> {
    poles: PyReadonlyArray2<'py, f64>,
    zone: PyReadonlyArray1<'py, i64>,
    readings: PyReadonlyArray2<'py, f64>,
    winds: Vec<(Vec<f64>, Vec<f64>)>,
    onset: Vec<f64>,
    rate: Vec<f64>,
    start: Vec<f64>,
    weight: Vec<f64>,
    z: Vec<f64>,
    wz: Vec<f64>,
    theta: Vec<f64>,
    cov_load: f64,
}

impl Input<'_> {
    fn fleet(&self) -> PyResult<Fleet> {
        let poles: Vec<Pole> = table(&self.poles, 8, "poles")?
            .iter()
            .map(|r| Pole {
                age: r[0], evidence_age: r[1], mean_moment: r[2], cov_strength: r[3],
                cp: r[4], cw: r[5], steady: r[6], severity: r[7],
            })
            .collect();
        let n = poles.len();
        let zone: Vec<usize> = self.zone.as_array().iter().map(|z| *z as usize).collect();
        if zone.len() != n || zone.iter().any(|z| *z >= self.winds.len()) {
            return Err(PyValueError::new_err("zone does not match poles and winds"));
        }
        if self.z.len() != model::NZ || self.wz.len() != model::NZ {
            return Err(PyValueError::new_err("unexpected number of strength nodes"));
        }
        let rows = table(&self.readings, 5, "readings")?;
        let mut start = vec![0usize; n + 1];
        for r in &rows {
            let i = r[0] as usize;
            if i >= n {
                return Err(PyValueError::new_err("reading points past the last pole"));
            }
            start[i + 1] += 1;
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        if rows.windows(2).any(|w| w[0][0] > w[1][0]) {
            return Err(PyValueError::new_err("readings must be sorted by pole row"));
        }
        let readings = rows
            .iter()
            .map(|r| Reading { age: r[1], strength: r[2], sd: r[3], miss: r[4] })
            .collect();
        Ok(Fleet {
            poles,
            zone,
            start,
            readings,
            winds: self.winds.iter().map(|(v, p)| Wind::new(v, p, self.cov_load)).collect(),
            grid: Grid {
                onset: self.onset.clone(),
                rate: self.rate.clone(),
                start: self.start.clone(),
                ln_w: self.weight.iter().map(|x| x.ln()).collect(),
                z: self.z.clone(),
                ln_wz: self.wz.iter().map(|x| x.ln()).collect(),
                theta: self.theta.clone(),
            },
        })
    }
}

impl Fleet {
    fn state(&self, i: usize) -> State {
        let seen = &self.readings[self.start[i]..self.start[i + 1]];
        State::new(&self.poles[i], seen, &self.winds[self.zone[i]], &self.grid)
    }
}

/// Eight summary columns per pole, flattened by row.
#[pyfunction]
fn assess<'py>(py: Python<'py>, fleet: Input<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f = fleet.fleet()?;
    let out: Vec<f64> = py.allow_threads(|| {
        (0..f.poles.len())
            .into_par_iter()
            .flat_map_iter(|i| model::summarise(&f.state(i)))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// Log chance of each pole's readings, given that it still stands.
#[pyfunction]
fn evidence<'py>(py: Python<'py>, fleet: Input<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f = fleet.fleet()?;
    let out: Vec<f64> =
        py.allow_threads(|| (0..f.poles.len()).into_par_iter().map(|i| f.state(i).ln_evidence).collect());
    Ok(out.into_pyarray(py))
}

/// Decision columns per pole, flattened by row.
///
/// terms  horizon, revisit year, discount, treat life, reinforce strength, emergency cost
/// tiers  (price, standard error, miss rate) for each inspection method
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn evaluate<'py>(
    py: Python<'py>,
    fleet: Input<'py>,
    consequence: Vec<f64>,
    terms: [f64; 6],
    tiers: Vec<(f64, f64, f64)>,
    charge_now: [f64; 4],
    charge_later: [f64; 4],
    cash: [f64; 4],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f = fleet.fleet()?;
    if consequence.len() != f.poles.len() {
        return Err(PyValueError::new_err("consequence does not match poles"));
    }
    if terms[1] >= terms[0] || tiers.is_empty() {
        return Err(PyValueError::new_err("revisit must fall inside the horizon and tiers cannot be empty"));
    }
    let t = Terms {
        horizon: terms[0] as usize,
        revisit: terms[1] as usize,
        discount: terms[2],
        treat_life: terms[3],
        reinforce_strength: terms[4],
        emergency: terms[5],
        tiers: tiers.iter().map(|x| Tier { price: x.0, sd: x.1, miss: x.2 }).collect(),
        charge_now,
        charge_later,
        cash,
    };
    let out: Vec<f64> = py.allow_threads(|| {
        (0..f.poles.len())
            .into_par_iter()
            .flat_map_iter(|i| {
                let new = Pole { age: 0.0, evidence_age: 0.0, ..f.poles[i] };
                let fresh = State::new(&new, &[], &f.winds[f.zone[i]], &f.grid);
                model::evaluate(&f.state(i), &fresh, consequence[i], &t)
            })
            .collect()
    });
    Ok(out.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(assess, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(evidence, m)?)?;
    Ok(())
}
