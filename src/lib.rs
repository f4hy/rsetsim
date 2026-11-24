//! Rust-backed exact set similarity search for Python.
//!
//! The algorithms live in [`core`] (plain Rust + rayon, no PyO3). This
//! module only maps arbitrary hashable Python tokens to dense `u32` ids
//! (through a `dict`, so hashing/equality keep Python semantics) and
//! releases the GIL while the Rust side runs.

pub mod core;

use crate::core::Similarity;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet};

fn parse_sim(name: &str) -> PyResult<Similarity> {
    Similarity::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Similarity function {name} is not supported \
             (use jaccard, cosine, containment, containment_min)"
        ))
    })
}

fn sim_name(s: Similarity) -> &'static str {
    match s {
        Similarity::Jaccard => "jaccard",
        Similarity::Cosine => "cosine",
        Similarity::Containment => "containment",
        Similarity::ContainmentMin => "containment_min",
    }
}

/// Map every set's tokens to ids, growing `vocab` as needed.
fn encode_sets(sets: &Bound<'_, PyAny>, vocab: &Bound<'_, PyDict>) -> PyResult<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    for s in sets.try_iter()? {
        let s = s?;
        let mut ids = Vec::with_capacity(s.len().unwrap_or(0));
        for tok in s.try_iter()? {
            let tok = tok?;
            let id = match vocab.get_item(&tok)? {
                Some(v) => v.extract::<u32>()?,
                None => {
                    let n = vocab.len();
                    if n >= u32::MAX as usize {
                        return Err(PyOverflowError::new_err("too many distinct tokens"));
                    }
                    vocab.set_item(&tok, n)?;
                    n as u32
                }
            };
            ids.push(id);
        }
        out.push(ids);
    }
    if u32::try_from(out.len()).is_err() {
        return Err(PyOverflowError::new_err("too many sets"));
    }
    Ok(out)
}

/// Map a query's tokens to `(known ids, number of distinct unknown tokens)`
/// without growing `vocab`.
fn encode_query(q: &Bound<'_, PyAny>, vocab: &Bound<'_, PyDict>) -> PyResult<(Vec<u32>, usize)> {
    let py = q.py();
    let mut known = Vec::new();
    let mut unknown: Option<Bound<'_, PySet>> = None;
    for tok in q.try_iter()? {
        let tok = tok?;
        match vocab.get_item(&tok)? {
            Some(v) => known.push(v.extract::<u32>()?),
            None => match &unknown {
                Some(u) => u.add(&tok)?,
                None => {
                    let u = PySet::empty(py)?;
                    u.add(&tok)?;
                    unknown = Some(u);
                }
            },
        }
    }
    known.sort_unstable();
    known.dedup();
    Ok((known, unknown.map_or(0, |u| u.len())))
}

/// Find all pairs of sets whose similarity is at least
/// `similarity_threshold`.
///
/// Returns a list of `(x, y, similarity)` with `x > y` being indices into
/// `sets`, sorted by `(x, y)`. Pairs that share no token are never
/// reported (even at threshold 0). Duplicate tokens within a set are
/// ignored.
#[pyfunction]
#[pyo3(signature = (sets, similarity_func_name="jaccard", similarity_threshold=0.5))]
fn all_pairs(
    py: Python<'_>,
    sets: &Bound<'_, PyAny>,
    similarity_func_name: &str,
    similarity_threshold: f64,
) -> PyResult<Vec<(u32, u32, f64)>> {
    let sim = parse_sim(similarity_func_name)?;
    let vocab = PyDict::new(py);
    let mut raw = encode_sets(sets, &vocab)?;
    let num_tokens = vocab.len();
    py.detach(|| {
        core::normalize(&mut raw);
        core::all_pairs(&raw, num_tokens, sim, similarity_threshold)
    })
    .map_err(PyValueError::new_err)
}

/// An index over a fixed list of sets for similarity queries.
#[pyclass(name = "SearchIndex", module = "rsetsim", frozen)]
pub struct PySearchIndex {
    vocab: Py<PyDict>,
    inner: core::SearchIndex,
}

#[pymethods]
impl PySearchIndex {
    #[new]
    #[pyo3(signature = (sets, similarity_func_name="jaccard", similarity_threshold=0.5))]
    fn new(
        py: Python<'_>,
        sets: &Bound<'_, PyAny>,
        similarity_func_name: &str,
        similarity_threshold: f64,
    ) -> PyResult<Self> {
        let sim = parse_sim(similarity_func_name)?;
        let vocab = PyDict::new(py);
        let mut raw = encode_sets(sets, &vocab)?;
        let num_tokens = vocab.len();
        let inner = py
            .detach(|| {
                core::normalize(&mut raw);
                core::SearchIndex::new(&raw, num_tokens, sim, similarity_threshold)
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            vocab: vocab.unbind(),
            inner,
        })
    }

    /// Sets similar to `s`, as `(index, similarity)` sorted by similarity
    /// descending (ties by index).
    fn query(&self, py: Python<'_>, s: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, f64)>> {
        let (known, unknown) = encode_query(s, self.vocab.bind(py))?;
        Ok(py.detach(|| self.inner.query(&known, unknown)))
    }

    /// Run many queries in parallel (GIL released). Returns one result list
    /// per query, in order.
    fn query_batch(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<(u32, f64)>>> {
        let vocab = self.vocab.bind(py);
        let qs = queries
            .try_iter()?
            .map(|q| encode_query(&q?, vocab))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(py.detach(|| self.inner.query_batch(&qs)))
    }

    #[getter]
    fn similarity_func_name(&self) -> &'static str {
        sim_name(self.inner.similarity())
    }

    #[getter]
    fn similarity_threshold(&self) -> f64 {
        self.inner.threshold()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchIndex(<{} sets>, similarity_func_name={:?}, similarity_threshold={})",
            self.inner.len(),
            sim_name(self.inner.similarity()),
            self.inner.threshold()
        )
    }
}

#[pymodule]
fn _rsetsim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(all_pairs, m)?)?;
    m.add_class::<PySearchIndex>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
