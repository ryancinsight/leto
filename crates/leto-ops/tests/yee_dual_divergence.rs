use leto_ops::YeeCurl;

fn coordinates(linear: usize, shape: [usize; 3]) -> [usize; 3] {
    let [_, y, z] = shape;
    [linear / (y * z), (linear / z) % y, linear % z]
}

#[test]
fn anisotropic_vertex_divergence_matches_independent_incidence() {
    let cells = [2, 3, 2];
    let width = [0.5, 2., 4.];
    let growth = [1., 2., 3.];
    let op = YeeCurl::new(cells, leto_ops::Spacing3::from_metres_array(width))
        .expect("valid rectangular grid");
    let shapes = op.edge_shapes();
    let edges: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        (0..shapes[axis].iter().product())
            .map(|i| {
                let step = u32::try_from(coordinates(i, shapes[axis])[axis] + 1)
                    .expect("fixture steps fit");
                f64::from(step) * width[axis] * growth[axis]
            })
            .collect()
    });
    let vertices = op.vertex_shape();
    assert_eq!(vertices, [3, 4, 3]);
    let mut output = vec![f64::NAN; vertices.iter().product()];
    op.dual_divergence_into(edges.each_ref().map(Vec::as_slice), &mut output)
        .expect("all vertices receive incidence values");
    for (index, value) in output.into_iter().enumerate() {
        let p = coordinates(index, vertices);
        let expected: f64 = (0..3)
            .map(|axis| {
                let scales = [[1., 1., -2., 0.], [1., 1., 1., -3.], [1., 1., -2., 0.]];
                scales[axis][p[axis]] * growth[axis]
            })
            .sum();
        assert_eq!(value, expected, "{p:?}");
    }
}

#[test]
fn divergence_of_curl_transpose_is_zero_away_from_pec_surface_charge() {
    let cells = [5, 4, 3];
    let op = YeeCurl::new(
        cells,
        leto_ops::Spacing3::from_metres_array([0.3, 0.7, 1.1]),
    )
    .expect("valid anisotropic Yee grid");
    let h = op.face_shapes().map(|shape| {
        (0..shape.iter().product::<usize>())
            .map(|index| {
                let [x, y, z] = coordinates(index, shape)
                    .map(|v| f64::from(u32::try_from(v).expect("fixture extent fits")));
                ((z + 1.) * (0.11 * x + 0.31 * y + 0.2)).sin()
            })
            .collect::<Vec<_>>()
    });
    let mut edges = op
        .edge_shapes()
        .map(|shape| vec![0.; shape.iter().product()]);
    let vertex_shape = op.vertex_shape();
    let mut divergence = vec![0.; vertex_shape.iter().product()];

    op.transpose_into(
        h.each_ref().map(Vec::as_slice),
        edges.each_mut().map(Vec::as_mut_slice),
        |_, _| true,
    )
    .expect("unprojected curl transpose");
    op.dual_divergence_into(edges.each_ref().map(Vec::as_slice), &mut divergence)
        .expect("unprojected dual incidence");
    assert!(divergence.iter().all(|d| d.abs() < 2.0e-14));

    let active =
        |a, p: [usize; 3]| (0..3).all(|axis| axis == a || (p[axis] > 0 && p[axis] < cells[axis]));
    op.transpose_into(
        h.each_ref().map(Vec::as_slice),
        edges.each_mut().map(Vec::as_mut_slice),
        active,
    )
    .expect("PEC-projected curl transpose");
    op.dual_divergence_into(edges.each_ref().map(Vec::as_slice), &mut divergence)
        .expect("dual incidence of projected field");
    let mut largest_wall_residual = 0.0_f64;
    for (i, d) in divergence.into_iter().enumerate() {
        let p = coordinates(i, vertex_shape);
        if (0..3).all(|axis| p[axis] > 0 && p[axis] < cells[axis]) {
            assert!(d.abs() < 2.0e-14, "interior {p:?}: {d}");
        } else {
            largest_wall_residual = largest_wall_residual.max(d.abs());
        }
    }
    assert!(largest_wall_residual > 0.1, "must not erase wall residual");
}

#[test]
fn dual_divergence_validates_vertex_and_edge_shapes_before_writing() {
    let op = YeeCurl::new(
        [1, 1, 1],
        leto_ops::Spacing3::from_metres_array([1.0_f64; 3]),
    )
    .expect("valid singleton lattice");
    let mut out = [11.; 8];
    assert!(op
        .dual_divergence_into([&[0.; 4], &[0.; 3], &[0.; 4]], &mut out)
        .is_err());
    assert_eq!(out, [11.; 8]);
    assert!(op
        .dual_divergence_into([&[0.; 4]; 3], &mut out[..7])
        .is_err());
    assert_eq!(out, [11.; 8]);
    let huge = YeeCurl::new(
        [usize::MAX / 4, 1, 1],
        leto_ops::Spacing3::from_metres_array([1.0_f64; 3]),
    )
    .expect("only full vertex count exceeds usize");
    assert!(huge.dual_divergence_into([&[]; 3], &mut out).is_err());
    assert_eq!(out, [11.; 8]);
}
