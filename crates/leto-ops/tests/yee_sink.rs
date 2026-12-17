use leto_ops::{Axis, InvalidYeeLayout, YeeCurl};

fn correction(target: Axis, derivative: Axis, _: [usize; 3], d: f64) -> f64 {
    d * if target == derivative {
        1.
    } else {
        match derivative {
            Axis::X => 2.,
            Axis::Y => 3.,
            Axis::Z => 5.,
        }
    }
}

#[test]
fn caller_sinks_fuse_update_in_public_layout_order() {
    let op = YeeCurl::new(
        [2, 2, 3],
        leto_ops::Spacing3::from_metres_array([0.5, 2., 4.]),
    )
    .expect("valid layout");
    let shapes_e = op.edge_shapes();
    let shapes_h = op.face_shapes();
    let e = shapes_e.map(|s| {
        (0..u32::try_from(s.iter().product::<usize>()).expect("small fixture"))
            .map(f64::from)
            .collect::<Vec<_>>()
    });
    let h = shapes_h.map(|s| {
        (0..u32::try_from(s.iter().product::<usize>()).expect("small fixture"))
            .map(|i| 1. - f64::from(i))
            .collect::<Vec<_>>()
    });
    let initialize = |s: [[usize; 3]; 3]| s.map(|v| vec![0.; v.iter().product()]);
    let mut par_e = initialize(shapes_e);
    let mut par_h = initialize(shapes_h);
    let active = |a, p: [usize; 3]| a == 1 || p[1] == 1;
    op.curl_terms_into(
        e.each_ref().map(Vec::as_slice),
        par_h.each_mut().map(Vec::as_mut_slice),
        active,
        correction,
    )
    .expect("slice forward");
    op.transpose_terms_into(
        h.each_ref().map(Vec::as_slice),
        par_e.each_mut().map(Vec::as_mut_slice),
        active,
        correction,
    )
    .expect("slice transpose");

    let mut observed_face = [0; 3];
    let mut observed_edge = [0; 3];
    let confirm_coordinate = |s: [usize; 3], [i, j, k]: [usize; 3], linear| {
        assert_eq!(linear, (i * s[1] + j) * s[2] + k);
    };
    let mut fused_h = h.clone();
    let mut fused_e = e.clone();
    let fuse = |initial: f64, derivative: f64| initial - 0.125 * derivative;
    op.curl_terms_with(
        e.each_ref().map(Vec::as_slice),
        h.each_ref().map(Vec::len),
        active,
        correction,
        |a, p, j, d| {
            confirm_coordinate(shapes_h[a], p, j);
            assert_eq!(j, observed_face[a]);
            observed_face[a] += 1;
            fused_h[a][j] = fuse(fused_h[a][j], d);
        },
    )
    .expect("fused forward");
    op.transpose_terms_with(
        h.each_ref().map(Vec::as_slice),
        e.each_ref().map(Vec::len),
        active,
        correction,
        |a, p, j, d| {
            confirm_coordinate(shapes_e[a], p, j);
            assert_eq!(j, observed_edge[a]);
            observed_edge[a] += 1;
            fused_e[a][j] = fuse(fused_e[a][j], d);
            if !active(a, p) {
                assert_eq!(d, 0.);
            }
        },
    )
    .expect("fused transpose");
    assert_eq!(observed_face, h.each_ref().map(Vec::len));
    assert_eq!(observed_edge, e.each_ref().map(Vec::len));
    for (actual, (initial, derivative)) in fused_h
        .iter()
        .flatten()
        .zip(h.iter().flatten().zip(par_h.iter().flatten()))
        .chain(
            fused_e
                .iter()
                .flatten()
                .zip(e.iter().flatten().zip(par_e.iter().flatten())),
        )
    {
        assert_eq!(*actual, fuse(*initial, *derivative));
    }
}

#[test]
fn malformed_stream_shapes_are_refused_before_all_callbacks() {
    let op = YeeCurl::new([1; 3], leto_ops::Spacing3::from_metres_array([1.0_f64; 3]))
        .expect("valid grid");
    assert_eq!(
        op.curl_terms_with(
            [&[3.; 4]; 3],
            [2, 2, 1],
            |_, _| panic!("projection"),
            |_, _, _, _| panic!("correction"),
            |_, _, _, _| panic!("sink")
        ),
        Err(InvalidYeeLayout)
    );
    assert_eq!(
        op.transpose_terms_with(
            [&[3.; 2]; 3],
            [4, 2, 4],
            |_, _| panic!("projection"),
            |_, _, _, _| panic!("correction"),
            |_, _, _, _| panic!("sink")
        ),
        Err(InvalidYeeLayout)
    );
}
