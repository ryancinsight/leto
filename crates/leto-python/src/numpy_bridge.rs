//! Private NumPy ↔ Leto array conversion helpers.

use leto::{Array, ArrayView, Layout, VecStorage};
use leto_ops::RealScalar;
use numpy::ndarray::Dimension;
use numpy::{
    Element, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn require_contiguous<T: Element, D: Dimension>(
    input: &PyReadonlyArray<'_, T, D>,
    name: &str,
) -> PyResult<()> {
    if input.is_c_contiguous() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )))
    }
}

pub(crate) fn view_from_numpy<'a, T: Element, D: Dimension, const N: usize>(
    arr: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<ArrayView<'a, T, N>> {
    let shape = arr
        .shape()
        .try_into()
        .map_err(|_| PyValueError::new_err("Unexpected NumPy array rank"))?;
    let element_size = std::mem::size_of::<T>() as isize;
    if element_size == 0 {
        return Err(PyValueError::new_err(
            "Zero-sized element type not supported",
        ));
    }

    let mut strides = [0; N];
    for (stride, &byte_stride) in strides.iter_mut().zip(arr.strides()) {
        if byte_stride % element_size != 0 {
            return Err(PyValueError::new_err("Non-element-aligned NumPy stride"));
        }
        *stride = byte_stride / element_size;
    }

    let layout = Layout::try_new(shape, strides, 0)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let data = arr.as_slice().map_err(|_| {
        PyValueError::new_err("Failed to extract contiguous slice from NumPy array")
    })?;

    ArrayView::try_new(layout, data).map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn output_array<T: RealScalar, const N: usize>(
    shape: [usize; N],
) -> PyResult<Array<T, VecStorage<T>, N>> {
    let layout =
        Layout::c_contiguous(shape).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let size = layout
        .checked_size()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Array::new(layout, VecStorage::fill(size, T::ZERO))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn array_into_numpy1<'py, T: Element + Clone>(
    py: Python<'py>,
    array: Array<T, VecStorage<T>, 1>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    Ok(PyArray1::from_vec(py, array.into_vec()))
}

pub(crate) fn array_into_numpy2<'py, T: Element + Clone>(
    py: Python<'py>,
    array: Array<T, VecStorage<T>, 2>,
    shape: [usize; 2],
) -> PyResult<Bound<'py, PyArray2<T>>> {
    PyArray1::from_vec(py, array.into_vec()).reshape(shape)
}

pub(crate) fn array_into_numpy3<'py, T: Element + Clone>(
    py: Python<'py>,
    array: Array<T, VecStorage<T>, 3>,
    shape: [usize; 3],
) -> PyResult<Bound<'py, PyArray3<T>>> {
    PyArray1::from_vec(py, array.into_vec()).reshape(shape)
}
