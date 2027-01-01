#![deny(missing_docs)]
#![cfg_attr(doctest, doc = include_str!("../README.md"))]
//! Leto is a systems-optimized N-dimensional strided array library.

/// Application-level array and view types.
pub mod application;
/// Domain-level layout, slicing, and error contracts.
pub mod domain;
/// Fixed-size geometry primitives.
pub mod geometry;
/// Infrastructure storage backends.
pub mod infrastructure;
/// Aequitas-dimensioned arrays with scalar storage.
pub mod quantity_array;
pub use quantity_array::{QuantityArray, QuantityField};

// Re-exports
pub use domain::convolution::{ConvolutionParameters, TransposedConvolutionParameters};
pub use domain::dynamic::LayoutDyn;
pub use domain::error::{LetoError, Result};
pub use domain::insert_axis::InsertAxis;
pub use domain::layout::Layout;
pub use domain::remove_axis::{RankMarker, RemoveAxis};
pub use domain::slice::SliceArg;
pub use domain::window::WindowParameters;
/// Complex number — re-exported from `eunomia`, the Atlas datatype SSOT
/// ([ADR 0024](https://github.com/ryancinsight/leto/blob/main/docs/adr/0024-num-complex-removal.md)).
/// See also Eunomia ADR 0001.
pub use eunomia::Complex;
pub use geometry::{
    CoordinateFrame, Isometry3, Kji, Lps, Point, Point2, Point3, Quaternion, Ras,
    RotationBasisError, Translation3, Unframed, Unit, UnitQuaternion, Vector, Vector2, Vector3,
    Xyz,
};

pub use infrastructure::storage::{
    CowStorage, SliceStorage, SliceStorageMut, StackStorage, Storage, StorageMut, VecStorage,
};

#[cfg(feature = "mnemosyne-alloc")]
pub use infrastructure::storage::MnemosyneStorage;

/// Sparse array storage formats (CSR, CSC, COO) for efficient sparse matrix operations.
pub use infrastructure::sparse::{
    CooArray, CscArray, CsrArray, SparseFormat, SparseStorage, SparseStorageMut,
};

pub use application::array::Array;
pub use application::stencil::{BoundaryCondition, Laplacian2D, LaplacianError, LaplacianPolarity};
pub use application::view::{ArrayView, ArrayViewMut};
pub use application::{
    concat, concat_into, covariance, mean_all, mean_axis, median_all, median_axis, pad, pad_into,
    padded_shape, pearson_correlation, quantile_all, quantile_axis, se3_exp, se3_log, so3_exp,
    so3_log, split, stack, stack_into, sum_all, sum_axis, transpose_copy, transpose_copy_strided,
    Array1, Array2, Array3, Array4, ArrayD, ArrayView1, ArrayView2, ArrayView3, ArrayView4,
    ArrayViewMut1, ArrayViewMut2, ArrayViewMut3, ArrayViewMut4, AxisChunks, AxisIter, AxisIterMut,
    ElementIter, ElementIterMut, ExactChunks, FixedMatrix, FixedVector, IndexedIter,
    IndexedIterMut, Interpolation, Lanes, LanesMut, PadWidth, ScalarOperand, TaskPartitionMut,
    TaskPartitionsMut, Tiles, Windows,
};
