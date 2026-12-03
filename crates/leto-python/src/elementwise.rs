//! Python bindings for elementwise and basic array operations.

use crate::numpy_bridge::{
    array_into_numpy2, array_into_numpy3, output_array, require_contiguous, view_from_numpy,
};
use leto::{ArrayView, Layout, LetoError};
use leto_ops::{add, batched_matmul, div, dot, matmul, mul, sub, sum};
use numpy::{
    PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn binary_py<'py, F>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
    op: F,
) -> PyResult<Bound<'py, PyArray2<f32>>>
where
    F: FnOnce(
            &leto::ArrayView<'_, f32, 2>,
            &leto::ArrayView<'_, f32, 2>,
            &mut leto::ArrayViewMut<'_, f32, 2>,
        ) -> leto::Result<()>
        + Send,
{
    require_contiguous(&a, "a")?;
    require_contiguous(&b, "b")?;

    let a_view = view_from_numpy(&a)?;
    let b_view = view_from_numpy(&b)?;
    let shape = [a.shape()[0], a.shape()[1]];
    let mut out_arr = output_array(shape)?;

    py.allow_threads(|| {
        op(&a_view, &b_view, &mut out_arr.view_mut())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })?;

    array_into_numpy2(py, out_arr, shape)
}

#[pyfunction]
#[pyo3(name = "add")]
pub(crate) fn add_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    binary_py(py, a, b, add)
}

#[pyfunction]
#[pyo3(name = "sub")]
pub(crate) fn sub_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    binary_py(py, a, b, sub)
}

#[pyfunction]
#[pyo3(name = "mul")]
pub(crate) fn mul_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    binary_py(py, a, b, mul)
}

#[pyfunction]
#[pyo3(name = "div")]
pub(crate) fn div_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    binary_py(py, a, b, div)
}

#[pyfunction]
#[pyo3(name = "dot")]
pub(crate) fn dot_py(
    py: Python<'_>,
    a: PyReadonlyArray1<'_, f32>,
    b: PyReadonlyArray1<'_, f32>,
) -> PyResult<f32> {
    require_contiguous(&a, "a")?;
    require_contiguous(&b, "b")?;
    let a_view = view_from_numpy(&a)?;
    let b_view = view_from_numpy(&b)?;
    py.allow_threads(|| dot(&a_view, &b_view).map_err(|e| PyValueError::new_err(e.to_string())))
}

#[pyfunction]
#[pyo3(name = "sum")]
pub(crate) fn sum_py(py: Python<'_>, a: PyReadonlyArray2<'_, f32>) -> PyResult<f32> {
    require_contiguous(&a, "a")?;
    let a_view = view_from_numpy::<_, _, 2>(&a)?;
    Ok(py.allow_threads(|| sum(&a_view)))
}

#[pyfunction]
#[pyo3(name = "matmul")]
pub(crate) fn matmul_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    require_contiguous(&a, "a")?;
    require_contiguous(&b, "b")?;

    let a_view = view_from_numpy(&a)?;
    let b_view = view_from_numpy(&b)?;

    let shape_a = a.shape();
    let shape_b = b.shape();

    if shape_a[1] != shape_b[0] {
        return Err(PyValueError::new_err(
            "Dimension mismatch for matrix multiplication",
        ));
    }

    let out_shape = [shape_a[0], shape_b[1]];
    let mut out_arr = output_array(out_shape)?;

    py.allow_threads(|| {
        matmul(&a_view, &b_view, &mut out_arr.view_mut())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })?;

    array_into_numpy2(py, out_arr, out_shape)
}

/// Batched matrix multiply over 3D arrays `[batch, m, k] @ [batch, k, n] -> [batch, m, n]`.
/// A batch dimension of 1 on either operand broadcasts. Mirrors `numpy.matmul` on 3D inputs.
#[pyfunction]
#[pyo3(name = "batched_matmul")]
pub(crate) fn batched_matmul_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray3<'_, f32>,
    b: PyReadonlyArray3<'_, f32>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    require_contiguous(&a, "a")?;
    require_contiguous(&b, "b")?;
    let a_view = view_from_numpy(&a)?;
    let b_view = view_from_numpy(&b)?;

    let sa = a.shape();
    let sb = b.shape();
    if sa[2] != sb[1] {
        return Err(PyValueError::new_err(
            "Inner dimension mismatch for batched matmul",
        ));
    }
    let batch = match (sa[0], sb[0]) {
        (1, batch) | (batch, 1) => batch,
        (left, right) if left == right => left,
        _ => {
            return Err(PyValueError::new_err(
                LetoError::ShapeMismatch {
                    lhs: sa.to_vec(),
                    rhs: sb.to_vec(),
                }
                .to_string(),
            ));
        }
    };
    let out_shape = [batch, sa[1], sb[2]];
    let mut out_arr = output_array(out_shape)?;

    py.allow_threads(|| {
        batched_matmul(&a_view, &b_view, &mut out_arr.view_mut())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })?;

    array_into_numpy3(py, out_arr, out_shape)
}

const MAX_DYNAMIC_RANK: usize = 6;

fn sum_rank<const N: usize>(py: Python<'_>, shape: &[usize], data: &[f32]) -> PyResult<f32> {
    let shape = shape
        .try_into()
        .map_err(|_| PyValueError::new_err("Unexpected NumPy array rank"))?;
    let to_python = |error: LetoError| PyValueError::new_err(error.to_string());
    let layout = Layout::<N>::c_contiguous(shape).map_err(to_python)?;
    let view = ArrayView::try_new(layout, data).map_err(to_python)?;
    // The view owns its fixed-size layout; only the borrowed values cross the GIL release.
    Ok(py.allow_threads(|| sum(&view)))
}

#[pyfunction]
#[pyo3(name = "sum_dyn")]
pub(crate) fn sum_dyn_py(py: Python<'_>, a: PyReadonlyArrayDyn<'_, f32>) -> PyResult<f32> {
    require_contiguous(&a, "a")?;
    let shape = a.shape();
    let data = a.as_slice().map_err(|_| {
        PyValueError::new_err("Failed to extract contiguous slice from NumPy array")
    })?;

    match shape.len() {
        1 => sum_rank::<1>(py, shape, data),
        2 => sum_rank::<2>(py, shape, data),
        3 => sum_rank::<3>(py, shape, data),
        4 => sum_rank::<4>(py, shape, data),
        5 => sum_rank::<5>(py, shape, data),
        6 => sum_rank::<6>(py, shape, data),
        rank => Err(PyValueError::new_err(format!(
            "array rank {rank} exceeds the supported dynamic-dispatch rank {MAX_DYNAMIC_RANK}"
        ))),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(add_py, m)?)?;
    m.add_function(wrap_pyfunction!(sub_py, m)?)?;
    m.add_function(wrap_pyfunction!(mul_py, m)?)?;
    m.add_function(wrap_pyfunction!(div_py, m)?)?;
    m.add_function(wrap_pyfunction!(dot_py, m)?)?;
    m.add_function(wrap_pyfunction!(sum_py, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_py, m)?)?;
    m.add_function(wrap_pyfunction!(batched_matmul_py, m)?)?;
    m.add_function(wrap_pyfunction!(sum_dyn_py, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests;
