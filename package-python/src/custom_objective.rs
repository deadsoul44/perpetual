//! Custom Objective
//!
//! Wraps user-supplied Python callables (loss, gradient, initial_value) into
//! a Rust [`ObjectiveFunction`] implementation for use with the booster.
use numpy::PyArray;
use perpetual_rs::objective::ObjectiveFunction;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Mutex;

/// Thread-safe slot holding the first Python exception raised inside a custom objective
/// callback while Rust holds control during `fit` or `prune`.
///
/// Storing the [`PyErr`] here and returning finite zero fallbacks lets the Rust boosting
/// loop unwind cleanly without panicking across FFI (which would `SIGABRT` under `panic = "abort"`),
/// after which the PyO3 entry point re-raises the exact original Python exception.
static PENDING_CUSTOM_ERR: Mutex<Option<PyErr>> = Mutex::new(None);

/// Clear any stale custom-objective error prior to running a booster operation.
pub fn clear_pending_custom_err() {
    if let Ok(mut slot) = PENDING_CUSTOM_ERR.lock() {
        *slot = None;
    }
}

/// Take and return any pending Python exception captured from a custom objective callback.
pub fn take_pending_custom_err() -> PyResult<()> {
    if let Ok(mut slot) = PENDING_CUSTOM_ERR.lock()
        && let Some(err) = slot.take()
    {
        return Err(err);
    }
    Ok(())
}

#[inline]
fn has_pending_custom_err() -> bool {
    PENDING_CUSTOM_ERR.lock().map_or(false, |slot| slot.is_some())
}

#[inline]
fn record_custom_err(err: PyErr) {
    if let Ok(mut slot) = PENDING_CUSTOM_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(err);
    }
}

/// A user-defined objective backed by Python callables.
pub struct CustomObjective {
    /// Python callable: `loss(y, yhat, sample_weight, group) -> List[float]`.
    pub loss: Py<PyAny>,
    /// Python callable: `grad(y, yhat, sample_weight, group) -> (List[float], Optional[List[float]])`.
    pub grad: Py<PyAny>,
    /// Python callable: `init(y, sample_weight, group) -> float`.
    pub init: Py<PyAny>,
}

impl ObjectiveFunction for CustomObjective {
    #[inline]
    fn loss(&self, y: &[f64], yhat: &[f64], sample_weight: Option<&[f64]>, group: Option<&[u64]>) -> Vec<f32> {
        let n = y.len();
        if has_pending_custom_err() {
            return vec![0.0; n];
        }
        let res = Python::attach(|py| -> PyResult<Vec<f32>> {
            let py_y = PyArray::from_slice(py, y);
            let py_yhat = PyArray::from_slice(py, yhat);
            let py_sample_weight = sample_weight.map(|sw| PyArray::from_slice(py, sw));
            let py_group = group.map(|gr| PyArray::from_slice(py, gr));
            let args = (py_y, py_yhat, py_sample_weight, py_group);
            let result = self.loss.call1(py, args)?;
            let out: Vec<f32> = result.extract(py)?;
            if out.len() != n {
                return Err(PyValueError::new_err(format!(
                    "Custom loss returned {} elements, expected {}",
                    out.len(),
                    n
                )));
            }
            Ok(out)
        });
        match res {
            Ok(v) => v,
            Err(err) => {
                record_custom_err(err);
                vec![0.0; n]
            }
        }
    }

    #[inline]
    fn gradient(
        &self,
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        group: Option<&[u64]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let n = y.len();
        if has_pending_custom_err() {
            return (vec![0.0; n], None);
        }
        let res = Python::attach(|py| -> PyResult<(Vec<f32>, Option<Vec<f32>>)> {
            let py_y = PyArray::from_slice(py, y);
            let py_yhat = PyArray::from_slice(py, yhat);
            let py_sample_weight = sample_weight.map(|sw| PyArray::from_slice(py, sw));
            let py_group = group.map(|gr| PyArray::from_slice(py, gr));
            let args = (py_y, py_yhat, py_sample_weight, py_group);
            let result = self.grad.call1(py, args)?;
            let (g, h): (Vec<f32>, Option<Vec<f32>>) = result.extract(py)?;
            if g.len() != n {
                return Err(PyValueError::new_err(format!(
                    "Custom gradient returned {} elements, expected {}",
                    g.len(),
                    n
                )));
            }
            if let Some(ref hv) = h
                && hv.len() != n
            {
                return Err(PyValueError::new_err(format!(
                    "Custom hessian returned {} elements, expected {}",
                    hv.len(),
                    n
                )));
            }
            Ok((g, h))
        });
        match res {
            Ok(pair) => pair,
            Err(err) => {
                record_custom_err(err);
                (vec![0.0; n], None)
            }
        }
    }

    fn initial_value(&self, y: &[f64], sample_weight: Option<&[f64]>, group: Option<&[u64]>) -> f64 {
        if has_pending_custom_err() {
            return 0.0;
        }
        let res = Python::attach(|py| -> PyResult<f64> {
            let py_y = PyArray::from_slice(py, y);
            let py_sample_weight = sample_weight.map(|sw| PyArray::from_slice(py, sw));
            let py_group = group.map(|gr| PyArray::from_slice(py, gr));
            let args = (py_y, py_sample_weight, py_group);
            let result = self.init.call1(py, args)?;
            result.extract(py)
        });
        match res {
            Ok(val) => val,
            Err(err) => {
                record_custom_err(err);
                0.0
            }
        }
    }

    fn requires_batch_evaluation(&self) -> bool {
        true
    }
}
