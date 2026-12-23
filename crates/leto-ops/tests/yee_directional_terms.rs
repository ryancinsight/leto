use leto_ops::{InvalidYeeLayout, YeeCurl};

fn small(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("bounded fixture coordinate"))
}

fn buffers(op: &YeeCurl<f64>) -> [Vec<f64>; 3] {
    op.face_shapes().map(|s| vec![0.; s.into_iter().product()])
}

fn mode_error(n: usize) -> f64 {
    let dx: f64 = 1. / small(n);
    let op = YeeCurl::new(
        [n, 2, 3],
        leto_ops::Spacing3::from_metres_array([dx, 0.6, 1.3]),
    )
    .expect("valid sine lattice");
    let edges = op.edge_shapes();
    let phase = |x: usize| (2. * std::f64::consts::PI * small(x) * dx).sin();
    let mut edge = edges.map(|s| vec![0.; s.into_iter().product()]);
    for (i, elem) in edge[2].iter_mut().enumerate() {
        *elem = phase(i / (edges[2][1] * edges[2][2]));
    }
    let mut face = buffers(&op);
    op.curl_into(
        edge.each_ref().map(Vec::as_slice),
        face.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
    )
    .expect("render sine curl");
    assert!(face[0].iter().chain(&face[2]).all(|&x| x == 0.));
    let yz = op.face_shapes()[1][1] * op.face_shapes()[1][2];
    let k = 2. * std::f64::consts::PI;
    face[1]
        .chunks_exact(yz)
        .enumerate()
        .map(|(x, values)| {
            let exact = -k * (k * (small(x) + 0.5) * dx).cos();
            assert!(values.iter().all(|&v| v == values[0]));
            (values[0] - exact).abs()
        })
        .fold(0., f64::max)
}

#[test]
fn independent_analytic_midpoint_fourier_mode_has_second_order_convergence() {
    let errors = [16, 32, 64].map(mode_error);
    for i in 0..2 {
        let ratio = errors[i] / errors[i + 1];
        assert!((3.9..4.1).contains(&ratio), "{errors:?}, {ratio}");
    }
    eprintln!("measured infinity errors: {errors:?}");
}

#[test]
fn positive_transpose_has_expected_unprojected_boundary_incidence() {
    let op = YeeCurl::new(
        [1, 1, 1],
        leto_ops::Spacing3::from_metres_array([0.5, 2., 3.]),
    )
    .expect("valid one-cell incidence lattice");
    let h = [vec![0., 0.], vec![0., 0.], vec![1., 1.]];
    let mut e = op.edge_shapes().map(|s| vec![0.; s.into_iter().product()]);
    op.transpose_into(
        h.each_ref().map(Vec::as_slice),
        e.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
    )
    .expect("apply unprojected transpose");
    assert_eq!(e[0], [0.5, 0.5, -0.5, -0.5]);
    assert_eq!(e[1], [-2., -2., 2., 2.]);
    assert_eq!(e[2], [0.; 4]);
    let active = |a, p: [usize; 3]| (0..3).all(|d| d == a || (p[d] > 0 && p[d] < 1));
    op.transpose_into(
        h.each_ref().map(Vec::as_slice),
        e.each_mut().map(Vec::as_mut_slice),
        active,
    )
    .expect("apply PEC projection");
    assert!(e.iter().flatten().all(|&v| v == 0.));
}

#[test]
fn face_terms_expose_raw_axis_derivatives_and_separate_corrected_signs() {
    use leto_ops::Axis::{X, Y, Z};
    let op = YeeCurl::new(
        [1, 1, 1],
        leto_ops::Spacing3::from_metres_array([0.5, 2., 4.]),
    )
    .expect("valid directional-term lattice");
    let ex = vec![0.; 4];
    let ey = vec![0., 28., 10., 38.]; // E_y = 20 x + 7 z
    let ez = vec![0., 26., 6., 32.]; // E_z = 12 x + 13 y
    let mut face = buffers(&op);
    let mut uncorrected = buffers(&op);
    op.curl_into(
        [&ex, &ey, &ez],
        uncorrected.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
    )
    .expect("evaluate ordinary face curl");
    op.curl_terms_into(
        [&ex, &ey, &ez],
        face.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
        |_, _, _, v| v,
    )
    .expect("evaluate identity face correction");
    assert_eq!(face, uncorrected);
    let mut x_terms = Vec::new();
    op.curl_terms_into(
        [&ex, &ey, &ez],
        face.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
        |target, axis, p, v| {
            if target == X {
                x_terms.push((axis, p, v));
                match axis {
                    Y => 2. * v,
                    Z => 3. * v,
                    X => unreachable!(),
                }
            } else {
                v
            }
        },
    )
    .expect("evaluate axis-dependent face correction");
    assert_eq!(
        x_terms,
        [
            (Y, [0, 0, 0], 13.),
            (Z, [0, 0, 0], 7.),
            (Y, [1, 0, 0], 13.),
            (Z, [1, 0, 0], 7.)
        ]
    );
    assert_eq!(face, [vec![5.; 2], vec![-12.; 2], vec![20.; 2]]);
}

#[test]
fn transpose_terms_keep_boundary_signs_and_skip_pec_inactive_edges() {
    use leto_ops::Axis::{X, Y, Z};
    let op = YeeCurl::new(
        [1, 1, 1],
        leto_ops::Spacing3::from_metres_array([0.5, 2., 3.]),
    )
    .expect("valid transpose term lattice");
    let h = [vec![0., 0.], vec![0., 0.], vec![1., 1.]];
    let mut e = op.edge_shapes().map(|s| vec![0.; s.into_iter().product()]);
    let mut reference = e.clone();
    op.transpose_into(
        h.each_ref().map(Vec::as_slice),
        reference.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
    )
    .expect("evaluate ordinary transpose");
    op.transpose_terms_into(
        h.each_ref().map(Vec::as_slice),
        e.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
        |_, _, _, v| v,
    )
    .expect("evaluate identity transpose correction");
    assert_eq!(e, reference);
    let mut terms = Vec::new();
    op.transpose_terms_into(
        h.each_ref().map(Vec::as_slice),
        e.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
        |target, axis, p, v| {
            if target == X && p == [0, 0, 0] {
                terms.push((axis, v));
            }
            if axis == Y {
                2. * v
            } else {
                v
            }
        },
    )
    .expect("evaluate axis-dependent transpose correction");
    assert_eq!(terms, [(Z, 0.), (Y, -0.5)]);
    assert_eq!(e[0], [1., 1., -1., -1.]);
    assert_eq!(e[1], reference[1]);
    op.transpose_terms_into(
        h.each_ref().map(Vec::as_slice),
        e.each_mut().map(Vec::as_mut_slice),
        |_, _| false,
        |_, _, _, _| panic!("inactive correction"),
    )
    .expect("inactive transpose edges skip the correction");
    assert!(e.iter().flatten().all(|&v| v == 0.));
    let mut wrong = [vec![19.; 2], vec![19.; 2], vec![19.; 2]];
    let result = op.transpose_terms_into(
        h.each_ref().map(Vec::as_slice),
        wrong.each_mut().map(Vec::as_mut_slice),
        |_, _| panic!("shape check first"),
        |_, _, _, _| panic!("shape check first"),
    );
    assert_eq!(result, Err(InvalidYeeLayout));
    assert_eq!(wrong, [vec![19.; 2], vec![19.; 2], vec![19.; 2]]);
}

#[test]
fn forward_rejects_invalid_shapes_before_callbacks_or_output_changes() {
    let op = YeeCurl::new(
        [1, 1, 1],
        leto_ops::Spacing3::from_metres_array([0.5, 2., 3.]),
    )
    .expect("valid incidence lattice");
    let bad_edges = [[8.; 2]; 3];
    let mut face = [[17.; 2]; 3];
    let result = op.curl_terms_into(
        bad_edges.each_ref().map(<[f64; 2]>::as_slice),
        face.each_mut().map(<[f64; 2]>::as_mut_slice),
        |_, _| panic!("shape check precedes activation"),
        |_, _, _, _| panic!("shape check precedes correction"),
    );
    assert_eq!(result, Err(InvalidYeeLayout));
    assert_eq!(face, [[17.; 2]; 3]);
}
