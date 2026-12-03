//! Regressions for sparse-first public solve routes.

use super::{factor_symbolic, Array1, CooMatrix, CscMatrix, OrderingStrategy, SparseLuSolver};
use crate::application::sparse::factor_symbolic_with_ordering;
use crate::application::sparse::lu_sparse::owned::OwnedLuRepr;
use eunomia::FloatElement;

#[test]
fn amd_solve_applies_the_permutation_to_rhs_and_solution() {
    // A diagonally dominant star forces the central node out of AMD's first
    // slot. Distinct solution values prevent a constant RHS masking ordering.
    const N: usize = 33;
    let mut entries = CooMatrix::new(N, N);
    entries.push(0, 0, 64.0_f64);
    for leaf in 1..N {
        entries.push(leaf, leaf, 4.0);
        entries.push(0, leaf, 1.0);
        entries.push(leaf, 0, 1.0);
    }
    let a = entries.to_csr();
    let solver = SparseLuSolver {
        ordering: OrderingStrategy::AmdApproxMinDegree,
        ..Default::default()
    };
    assert!(!solver.use_dense_path(N, a.nnz()));

    let expected: Vec<_> = (1..=N).map(f64::from_count).collect();
    let mut rhs = vec![64.0 + expected[1..].iter().sum::<f64>()];
    rhs.extend(expected[1..].iter().map(|&value| value.mul_add(4.0, 1.0)));
    let rhs = Array1::from_shape_vec([N], rhs).unwrap();

    let csc = CscMatrix::from_csr(&a.as_view());
    let symbolic = factor_symbolic_with_ordering(&csc, solver.ordering);
    assert_ne!(symbolic.amd_col_perm.as_deref().unwrap()[0], 0);
    let factor = solver.factor_sparse_with_symbolic(&a, &symbolic).unwrap();
    assert!(matches!(factor.repr, OwnedLuRepr::Sparse { .. }));

    let from_view = solver.solve_view(&a, &rhs.view()).unwrap();
    let from_slice = solver.solve(&a, rhs.as_slice().unwrap()).unwrap();
    let from_owned = factor.solve(&rhs.view()).unwrap();
    for solution in [
        from_view.as_slice().unwrap(),
        from_slice.as_slice(),
        from_owned.as_slice().unwrap(),
    ] {
        for (i, (&value, &reference)) in solution.iter().zip(&expected).enumerate() {
            assert!(
                (value - reference).abs() < 1e-12,
                "x[{i}] = {value}, expected {reference}"
            );
        }
    }
}

#[test]
fn default_dispatch_hands_an_order_33_row_swap_to_dense_lu() {
    const N: usize = 33;
    // Embed the pivot-required 3×3 block from #443 in an identity matrix.
    let mut entries = CooMatrix::new(N, N);
    for (row, col) in [(0, 1), (1, 1), (1, 2), (2, 0)] {
        entries.push(row, col, 1.0_f64);
    }
    for i in 3..N {
        entries.push(i, i, 1.0);
    }
    let a = entries.to_csr();
    let solver = SparseLuSolver::default();
    assert!(!solver.use_dense_path(N, a.nnz()));
    let expected: Vec<_> = (1..=N).map(f64::from_count).collect();
    let mut rhs = expected.clone();
    rhs[..3].copy_from_slice(&[2.0, 5.0, 1.0]);
    let rhs = Array1::from_shape_vec([N], rhs).unwrap();
    let symbolic = factor_symbolic(&CscMatrix::from_csr(&a.as_view()));

    let factor = solver.factor_sparse_with_symbolic(&a, &symbolic).unwrap();
    assert!(matches!(factor.repr, OwnedLuRepr::Dense(_)));
    assert_eq!(
        factor.solve(&rhs.view()).unwrap().as_slice(),
        Some(expected.as_slice())
    );
    assert_eq!(
        solver.solve_view(&a, &rhs.view()).unwrap().as_slice(),
        Some(expected.as_slice())
    );
    assert_eq!(solver.solve(&a, rhs.as_slice().unwrap()).unwrap(), expected);
}
