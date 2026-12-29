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
