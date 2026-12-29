//! Fixed-storage rigid fitting regressions.
use leto_ops::{kabsch_rigid_arrays, umeyama_similarity_arrays, AlignmentError};
#[test]
fn minimal_planar_and_missing_directions() {
    let x = [[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]];
    let y = x.map(|[a, b, c]| [3. - b, 4. + a, c - 5.]);
    let f = kabsch_rigid_arrays(&x, &y).expect("planar");
    assert_eq!(f.rank, 2);
    assert!((f.rotation[(0, 1)] + 1.0_f64).abs() < 1e-13);
    assert!((f.rotation.determinant() - 1.).abs() < 1e-13);
    for (a, b) in f.translation.into_iter().zip([3., 4., -5.]) {
        assert!((a - b).abs() < 1e-13);
    }
    let line = [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]];
    let g = kabsch_rigid_arrays(&line, &y).expect("rank one");
    assert_eq!(g.rank, 1);
    assert!((g.rotation.determinant() - 1.).abs() < 1e-13);
    let zero = [[0.; 3]; 3];
    assert_eq!(
        kabsch_rigid_arrays(&zero, &zero).expect("coincident").rank,
        0
    );
    assert!(matches!(
        umeyama_similarity_arrays(&zero, &y),
        Err(AlignmentError::Scale)
    ));
    assert!(matches!(
        kabsch_rigid_arrays(&x, &y[..2]),
        Err(AlignmentError::Count)
    ));
    assert!(matches!(
        kabsch_rigid_arrays(&x, &[[f64::NAN; 3]; 3]),
        Err(AlignmentError::NonFinite)
    ));
}
#[test]
fn mirror_sacrifices_smallest_unsorted_axis() {
    // Scatter diag(2,18,8). Reflecting z must sacrifice x, giving
    // R=diag(-1,1,-1) and scale (18+8-2)/(18+8+2).
    for k in [1e-170_f64, 1., 1e170] {
        let x = [
            [k, 0., 0.],
            [-k, 0., 0.],
            [0., 3. * k, 0.],
            [0., -3. * k, 0.],
            [0., 0., 2. * k],
            [0., 0., -2. * k],
        ];
        let y = x.map(|[a, b, c]| [a, b, -c]);
        let f = umeyama_similarity_arrays(&x, &y).expect("mirror");
        assert!((f.scale - 6. / 7.).abs() < 1e-13);
        for (i, v) in [-1., 1., -1.].into_iter().enumerate() {
            assert!((f.rotation[(i, i)] - v).abs() < 1e-13);
        }
    }
}
#[test]
fn single_precision_repeated_spectrum() {
    let x = [
        [1_f32, 1., 1.],
        [-1., -1., 1.],
        [-1., 1., -1.],
        [1., -1., -1.],
    ];
    let y = x.map(|[a, b, c]| [2. * b + 1., 2. * c - 1., 2. * a]);
    let f = umeyama_similarity_arrays(&x, &y).expect("tetrahedron");
    assert!((f.scale - 2.).abs() < 1e-5);
    assert!((f.rotation[(0, 1)] - 1.).abs() < 1e-5);
}
