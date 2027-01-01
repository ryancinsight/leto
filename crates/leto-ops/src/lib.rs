#![deny(missing_docs)]
#![cfg_attr(doctest, doc = include_str!("../README.md"))]
//! Leto Operations contains performance-tuned math and reduction kernels for Leto arrays.

/// Crate-private sealing point: `Sealed` and the `OpMarker` supertrait.
pub(crate) mod private;

/// Application-level operation entry points.
pub mod application;
/// Operation scalar and strategy contracts.
pub mod domain;
/// SIMD and parallel execution infrastructure.
pub mod infrastructure;

pub use domain::real::RealScalar;
pub use domain::rng::Xorshift64;
pub use domain::scalar::Scalar;
pub use domain::strategy::{ExecutionStrategy, ScalarStrategy};
pub use infrastructure::cache::{
    cache_geometry, cached_cache_geometry, CacheGeometry, MatmulTilePolicy,
};

pub use domain::strategy::SimdStrategy;

#[cfg(feature = "parallel")]
pub use domain::strategy::ParallelStrategy;

#[cfg(feature = "parallel")]
pub use infrastructure::parallel::{for_each_task_partition_mut, for_each_task_partition_mut_with};

pub use application::attention::{
    scaled_dot_product_attention_backward_accumulate, scaled_dot_product_attention_into,
    AttentionError, AttentionGradients, AttentionMask, AttentionOperand, AttentionResult,
    GroupedKeepMask,
};
pub use application::convolution::{
    convolution_backward_accumulate, convolution_forward_into,
    convolution_transposed_backward_accumulate, convolution_transposed_forward_into,
    ConvolutionParameters, TransposedConvolutionGradients, TransposedConvolutionParameters,
};
pub use application::embedding::{embedding_gather, embedding_gather_into};
pub use application::linalg::svd::bidiagonal_qr::alignment::{
    kabsch_rigid_arrays, kabsch_rigid_by, umeyama_similarity_arrays, Alignment3, AlignmentError,
};
pub use application::linalg::{
    bidiagonalize, bunch_kaufman, cholesky_decompose, cholesky_det, cholesky_inv, cholesky_solve,
    col_piv_qr, complex_inv, complex_solve, det, eigenvalues, full_piv_lu, hermitian_eigen_jacobi,
    hermitian_eigen_qr, hessenberg, inv, kabsch_rigid, kron, l2_normalize, l2_normalize_into,
    lu_decompose, lu_decompose_owned, matexp, matpow, matrix_rank, matrix_rank_diagnostics,
    matrix_rank_with_tolerance, nnls, norm, norm_l1, norm_l2, norm_max, pinv, qr_decompose, schur,
    singular_values, solve, solve_least_squares, svd_decompose, symmetric_eigen_jacobi,
    symmetric_eigen_jacobi_with_tolerance, symmetric_eigen_qr, symmetric_eigenvalues_jacobi,
    symmetric_eigenvalues_jacobi_with_tolerance, take_dbdsqr_counts, take_francis_steps,
    take_ql_sweeps, trace, udu_decompose, umeyama_similarity, AsMatrixView,
    BidiagonalDecomposition, BunchKaufmanDecomposition, CholeskyDecomposition,
    ColPivQrDecomposition, FullPivLuDecomposition, HermitianEigenConfig, HermitianEigenResult,
    HessenbergDecomposition, LuDecomposition, MatrixDecompose, MatrixFunction, MatrixNorm,
    MatrixProduct, MatrixProperties, MatrixRankDiagnostics, MatrixSolve, NnlsConfig, NnlsResult,
    NormKind, NormL1, NormL2, NormMax, QrDecomposition, RealSchur, RigidTransform3,
    SimilarityTransform3, SvdDecomposition, SymmetricEigenDecomposition, SymmetricEigenWorkspace,
    UduDecomposition,
};
pub use application::loss::{
    cross_entropy_backward_accumulate, cross_entropy_forward_into, ctc, CrossEntropyError,
    CrossEntropyOperand, CrossEntropyResult,
};
pub use application::map::{
    add, binary_map, binary_map_with_cache_geometry, div, mul, scalar_map, scalar_map_into, sub,
    sum, AddOp, BinaryOp, DivOp, EqOp, GeOp, GtOp, LeOp, LtOp, MulOp, NeOp, SubOp,
};
pub use application::matrix::{batched_matmul, matmul, matmul_accumulate, matmul_with_tile_policy};
pub use application::nonlinear::{AndersonAccelerator, AndersonConfig, AndersonMethod};
pub use application::optimization::{minimize, LbfgsConfig, LbfgsMemory, LbfgsResult};
pub use application::pooling::{pooling_backward_accumulate, pooling_forward_into, PoolingMode};
pub use application::random::{
    normal_with_seed, normal_with_seed_into, uniform_with_seed, uniform_with_seed_into,
};
pub use application::reduction::{
    max, max_axis, max_axis_into, mean_axis, mean_axis_into, min, min_axis, min_axis_into,
    product_axis, product_axis_into, reduce_all, reduce_axis, reduce_axis_into, sum_axis,
    sum_axis_into, topk_axis, topk_axis_into, AxisReduction, MaxAxis, MeanAxis, MinAxis,
    ProductAxis, SumAxis, Topk,
};
pub use application::scan::{
    cumsum, cumsum_into, scan_axis, scan_axis_into, CumProdOp, CumSumOp, ScanDirection, ScanOp,
};
pub use application::signal::{blackman, hamming, hann, kaiser, tukey, wrap_to_pi, Kaiser};
pub use application::sliding_window::{fold_into, unfold_into};
pub use application::sparse::{
    csc_spmv, csc_spmv_into, csc_spmv_view_into, csr_to_dense, factor_numeric, factor_symbolic,
    factor_symbolic_with_ordering, solve_csr_via_dense_lu, sparse_lu_solve, spgemm, spmm,
    spmm_into, spmm_view_into, spmv, spmv_into, spmv_view_into, CooMatrix, CscColumn, CscMatrix,
    CscView, CsrMatrix, CsrRow, CsrView, NumericLu, OrderingStrategy, OwnedNumericLu,
    SparseLuSolver, SymbolicLu, DENSE_LIMIT_DEFAULT,
};
/// Scalar sinc, erf, cylindrical and spherical Bessel functions and consecutive orders.
pub use application::special::{
    bessel_i0, bessel_i0e, bessel_i1, bessel_i1e, bessel_k0, bessel_k1, erf, j0, j1, jn, sinc,
    spherical_bessel_j, spherical_bessel_j_sequence, spherical_bessel_y, ScaledBesselIError,
    ScaledBesselIPlan, ScaledBesselISupport,
};
pub use application::special_legendre::{legendre_poly, legendre_poly_and_deriv};
pub use application::stateful_update::{
    stateful_update, AdaGrad, AdaGradParameters, Adam, AdamParameters, AdamW, AdamWParameters,
    RmsProp, RmsPropParameters, Sgd, SgdParameters, StatefulUpdateRule,
};
pub use application::statistics::{
    normalized_rmse, nrmse, pearson, percentile_range, phase_error_for_correlation,
    phase_shift_correlation_curve, psnr, rmse, validation_psnr_from_relative_rmse,
};
pub use application::stencil::laplacian_2d_into;
pub use application::triangular::{triangular, triangular_into, triangular_keeps, TriangularMode};
pub use application::unary::{
    map, map_inplace, map_into, map_into_with_cache_geometry, mapv, unary_map, unary_map_into,
    AbsOp, AcosOp, AcoshOp, AsinOp, AsinhOp, AtanOp, AtanhOp, CeilOp, CosOp, CoshOp, DigammaOp,
    EluGradOp, EluOp, ErfOp, ErfcOp, Exp2Op, ExpNegOp, ExpOp, Expm1Op, FloorOp, GeluGradOp, GeluOp,
    GeluTanhGradOp, GeluTanhOp, HardsigmoidGradOp, HardsigmoidOp, HardswishGradOp, HardswishOp,
    J0Op, J1Op, K0Op, LgammaOp, LnOp, Log10Op, Log1pOp, Log2Op, MishGradOp, MishOp, NegOp, PowfOp,
    RecipOp, ReluGradOp, ReluOp, RoundOp, SigmoidGradOp, SigmoidOp, SignOp, SiluGradOp, SiluOp,
    SinOp, SincOp, SinhOp, SoftplusGradOp, SoftplusOp, SoftsignGradOp, SoftsignOp, SqrtOp, TanOp,
    TanhGradOp, TanhOp, TruncOp, UnaryOp,
};
pub use application::vector::{cross_into, dot, hamming_distance, jaccard_distance, matvec};
pub use application::volume::{ray_line_integrals, ray_line_integrals_into, RAY_STRIDE};
pub use application::zip::{
    coordinate_map_inplace, coordinate_map_plan, coordinate_map_plan_inplace, indexed_fold,
    indexed_fold_fortran, indexed_map4_inplace, indexed_map_inplace, indexed_zip_mut_with,
    zip_fold, zip_mut_with, CoordinateMapPlan, IndexedZipMutOutputs, ZipMutOutputs, ZipSources,
};
pub use domain::layout::{ComplexLayout, SquareTransposeError};

// ── Interpolation (SSOT) ──────────────────────────────────────────────────────
/// 2-D and 3-D spatial interpolation (bilinear, trilinear) in index space.
pub use application::interpolation::{
    bilinear, bilinear_index_space, trilinear, trilinear_index_space,
};
/// 1-D interpolation trait and implementations.
pub use application::interpolation::{
    CubicSplineInterpolation, Interpolation1D, LagrangeInterpolation, LinearInterpolation,
};

// ── Finite-difference differentiation (SSOT) ─────────────────────────────────
/// Derived staggered/collocated first-derivative taps to arbitrary even order.
pub use application::diff::{
    central_first_derivative_coefficients, staggered_first_derivative_coefficients,
    TapCoefficients, MAX_HALF_ORDER,
};
/// Arbitrary-even-order staggered gradient/divergence pair for a Yee leapfrog.
pub use application::diff::{Axis, StaggeredLeapfrog3D};
/// Generic 1-D finite-difference operator.
pub use application::diff::{FiniteDifference, FiniteDifferenceScheme};
/// Generic 3-D finite-difference operator (provider-SSOT for kwavers/CFDrs/helios
/// first-derivative kernels: central 2nd/4th/6th + Yee staggered forward/backward).
pub use application::diff::{FiniteDifference3D, FiniteDifference3DScheme};
/// Projected Yee curl and its positive Euclidean transpose for rectangular,
/// periodic, and reflected layouts.
pub use application::diff::{InvalidYeeLayout, YeeCurl, YeeWall};
/// Named per-axis grid spacing and its reciprocal, as aequitas lengths.
pub use application::diff::{InverseSpacing3, Spacing3};
/// Fields holding only a window of a grid's x-planes, for fused passes run a
/// slab at a time.
pub use application::diff::{PlaneWindow, PlaneWindowMut};

// ── Quadrature (SSOT) ─────────────────────────────────────────────────────────
/// Numerical quadrature (integration) rules.
pub use application::quadrature::{
    gauss_legendre_nodes_weights, CompositeQuadrature, GaussLegendre2, GaussLegendre3,
    GaussLegendre5, GaussLegendreN, Quadrature, SimpsonsRule, TrapezoidalRule, GL3_NODES,
    GL3_NODES_UNIT, GL3_WEIGHTS, GL3_WEIGHTS_UNIT,
};
