use leto_ops::{YeeCurl, YeeWall};

fn linear([x, y, z]: [usize; 3], [_, ny, nz]: [usize; 3]) -> usize {
    (x * ny + y) * nz + z
}

fn coord(i: usize, [_, ny, nz]: [usize; 3]) -> [usize; 3] {
    [i / (ny * nz), i / nz % ny, i % nz]
}

#[test]
fn f32_reflection_observes_distinct_lower_and_upper_wall_parity() {
    let walls = [
        [YeeWall::Odd, YeeWall::Even],
        [YeeWall::Even; 2],
        [YeeWall::Even; 2],
    ];
    let op = YeeCurl::new_reflected::<2>(
        [5, 4, 4],
        leto_ops::Spacing3::from_metres_array([1.0_f32; 3]),
        walls,
    )
    .expect("valid mixed f32 wall layout");
    let e_shape = op.edge_shapes()[2];
    let f_shape = op.face_shapes()[1];
    let mut e = op.edge_shapes().map(|s| vec![0.0_f32; s.iter().product()]);
    let mut h = op.face_shapes().map(|s| vec![0.0_f32; s.iter().product()]);
    let ramp = [99., 1., 2., 3., 4., 5.];
    for (i, value) in e[2].iter_mut().enumerate() {
        *value = ramp[coord(i, e_shape)[0]];
    }
    op.curl_into(
        e.each_ref().map(Vec::as_slice),
        h.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
    )
    .expect("valid mixed-wall curl");
    // The odd wall zeroes the stored 99 and reflects the node at x=1 to -1.
    assert_eq!(h[1][linear([0, 0, 0], f_shape)], -1.);
    // At the even wall, x=6 is reflected to x=4 without a sign change.
    assert!((h[1][linear([4, 0, 0], f_shape)] + 13. / 12.).abs() < 2. * f32::EPSILON);
}
