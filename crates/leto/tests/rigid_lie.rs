//! Independent closed forms for the angular-first convention.
use leto::{
    geometry::{se3_exp, se3_log, so3_exp, so3_log},
    FixedMatrix, Vector3,
};

#[test]
fn quarter_turn_with_transverse_velocity() {
    let h = std::f64::consts::FRAC_PI_2;
    let twist = [0., 0., h, 1., 0., 3.];
    let pose = se3_exp(twist).expect("finite");
    // Integral from zero to one of (cos(ht), sin(ht), 3).
    for (v, expected) in pose.translation.iter().zip([1. / h, 1. / h, 3.]) {
        assert!((*v - expected).abs() < 1e-14);
    }
    for (v, expected) in se3_log(pose).expect("finite").into_iter().zip(twist) {
        assert!((v - expected).abs() < 1e-14);
    }
    assert!(se3_exp([f64::INFINITY; 6]).is_none());
}

#[test]
fn half_turn_and_invalid_rotations() {
    let h = FixedMatrix::from_rows([[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]]);
    let axis = so3_log(h).expect("proper");
    assert!((axis[1] - std::f64::consts::PI).abs() < 1e-14);
    let mut reflection = h;
    reflection[(1, 1)] = -1.;
    assert!(so3_log(reflection).is_err());
    let mut shear = h;
    shear[(1, 0)] = 0.05;
    assert!(so3_log(shear).is_err());
    for a in [0., 1e-12, 1e-6, std::f64::consts::PI - 1e-10] {
        let w = Vector3::new(0., -a, 0.);
        assert!((so3_log(so3_exp(w)).expect("rotation") - w).norm() < 2e-14);
    }
}

#[test]
fn matrix_log_rejects_non_rigid_and_non_finite_input() {
    use leto::geometry::se3_log_columns;
    let x = Vector3::new(1_f64, 0., 0.);
    let y = Vector3::new(0., 1., 0.);
    let z = Vector3::new(0., 0., 1.);
    assert!(se3_log_columns(x, y, -z, x).is_none());
    assert!(se3_log_columns(x, x, z, x).is_none());
    assert!(se3_log_columns(x * 1.01, y, z, x).is_none());
    assert!(se3_log_columns(x, y, z, x * f64::INFINITY).is_none());
    assert!(se3_log_columns(x * f64::NAN, y, z, x).is_none());
    assert!(se3_log_columns(x * (1. + 0.8 * f64::EPSILON.sqrt()), y, z, x).is_some());
}
