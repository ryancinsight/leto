use eunomia::F64;
use leto::Array1;
use leto_ops::{CooMatrix, CsrMatrix};

pub const SPMV_ORDER: usize = 4096;
pub const SPMM_ORDER: usize = 512;
pub const SPMM_COLUMNS: usize = 16;
pub const SPGEMM_ORDER: usize = 256;
pub const LU_ORDER: usize = 128;
pub const HALF_BAND: usize = 3;

/// Banded CSR matrix with a fixed number of nonzeros per interior row — the
/// structure of a 1-D stencil / discretized-PDE operator, the canonical Krylov
/// SpMV workload. Column indices are strictly increasing within each row (CSR
/// invariant); the diagonal is heavy so the operand is well-scaled.
pub fn banded_csr(n: usize, half_bw: usize) -> CsrMatrix<f64> {
    let mut values = Vec::new();
    let mut col_indices = Vec::new();
    let mut row_ptr = Vec::with_capacity(n + 1);
    row_ptr.push(0);
    for i in 0..n {
        let lo = i.saturating_sub(half_bw);
        let hi = (i + half_bw + 1).min(n);
        for j in lo..hi {
            col_indices.push(j);
            values.push(if j == i {
                F64::from_count(2 * half_bw + 1).0
            } else {
                -1.0
            });
        }
        row_ptr.push(values.len());
    }
    CsrMatrix::from_parts(values, col_indices, row_ptr, n, n).expect("banded CSR is valid")
}

/// A strictly diagonally dominant arrowhead. Natural ordering eliminates the
/// hub first and fills in its leaves. AMD can eliminate the leaves first.
pub fn arrowhead_system() -> (CsrMatrix<f64>, Array1<f64>) {
    let mut coo = CooMatrix::with_capacity(LU_ORDER, LU_ORDER, 3 * LU_ORDER - 2);
    coo.push(0, 0, F64::from_count(LU_ORDER + 1).0);
    for i in 1..LU_ORDER {
        coo.push(0, i, -1.0);
    }
    for i in 1..LU_ORDER {
        coo.push(i, 0, -1.0);
        coo.push(i, i, 2.0);
    }

    // Exact RHS for the manufactured all-ones solution.
    let rhs = Array1::from_shape_fn([LU_ORDER], |[i]| if i == 0 { 2.0 } else { 1.0 });
    (coo.to_csr(), rhs)
}
