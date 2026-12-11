use leto_ops::YeeCurl;

fn row_major([x, y, z]: [usize; 3], shape: [usize; 3]) -> usize {
    (x * shape[1] + y) * shape[2] + z
}

fn xyz(i: usize, [_, y, z]: [usize; 3]) -> [usize; 3] {
    [i / (y * z), (i / z) % y, i % z]
}

fn scalar(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("test coordinate"))
}

#[test]
fn torus_identifies_seam_and_keeps_second_order_across_it() {
    fn error(n: usize) -> f64 {
        let shape = [n, 3, 2];
        let dx = scalar(n).recip();
        let op = YeeCurl::new_periodic(shape, [dx, 0.61, 1.13]).expect("uniform torus");
        assert_eq!(op.edge_shapes(), [shape; 3]);
        assert_eq!(op.face_shapes(), [shape; 3]);
        assert_eq!(op.vertex_shape(), shape);
        let count = shape.iter().product::<usize>();
        let k = std::f64::consts::TAU;
        let mut e = [vec![0.; count], vec![0.; count], vec![0.; count]];
        for (i, value) in e[2].iter_mut().enumerate() {
            let phase = k * scalar(xyz(i, shape)[0]) * dx;
            *value = phase.sin();
        }
        let mut h = [vec![0.; count], vec![0.; count], vec![0.; count]];
        op.curl_into(
            e.each_ref().map(Vec::as_slice),
            h.each_mut().map(Vec::as_mut_slice),
            |_, _| true,
        )
        .expect("all torus faces, including seam");
        assert!(h[0].iter().chain(&h[2]).all(|&v| v == 0.));
        let seam = row_major([n - 1, 0, 0], shape);
        let seam_difference = e[2][0] - e[2][seam];
        assert!((h[1][seam] + seam_difference / dx).abs() < 1.0e-13);
        h[1].iter()
            .enumerate()
            .map(|(i, value)| {
                let physical_midpoint = (scalar(xyz(i, shape)[0]) + 0.5) * dx;
                (value + k * (k * physical_midpoint).cos()).abs()
            })
            .fold(0.0_f64, f64::max)
    }
    let errors = [16, 32, 64].map(error);
    for pair in errors.windows(2) {
        assert!((3.9..4.1).contains(&(pair[0] / pair[1])), "{errors:?}");
    }
    eprintln!("periodic errors {errors:?}");
}

#[test]
fn torus_curl_pair_is_adjoint_and_matches_both_divergences() {
    let shape = [5, 1, 3];
    let widths = [0.3, 0.7, 1.1];
    let op = YeeCurl::new_periodic(shape, widths).expect("singleton periodic axis");
    let count = shape.iter().product::<usize>();
    let array = |shift: f64| {
        std::array::from_fn::<_, 3, _>(|axis| {
            (0..count)
                .map(|i| ((scalar(axis) + shift) * (scalar(i) + 0.1)).sin())
                .collect::<Vec<_>>()
        })
    };
    let e = array(0.12);
    let h = array(0.31);
    let mut ce = array(0.0);
    let mut cth = array(0.0);
    let dot = |a: &[Vec<f64>; 3], b: &[Vec<f64>; 3]| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(lhs, rhs)| lhs * rhs)
            .sum::<f64>()
    };
    let active = |_, _| true;
    op.curl_into(
        e.each_ref().map(Vec::as_slice),
        ce.each_mut().map(Vec::as_mut_slice),
        active,
    )
    .expect("forward periodic curl");
    op.transpose_into(
        h.each_ref().map(Vec::as_slice),
        cth.each_mut().map(Vec::as_mut_slice),
        active,
    )
    .expect("transpose periodic curl");
    assert!((dot(&ce, &h) - dot(&e, &cth)).abs() < 4.0e-14);
    for i in 0..count {
        let primal_divergence = (0..3)
            .map(|axis| {
                let mut neighbor = xyz(i, shape);
                neighbor[axis] = (neighbor[axis] + 1) % shape[axis];
                (ce[axis][row_major(neighbor, shape)] - ce[axis][i]) / widths[axis]
            })
            .sum::<f64>();
        assert!(
            primal_divergence.abs() < 4.0e-14,
            "at {i}: {primal_divergence}"
        );
    }
    let mut dual_divergence = vec![f64::NAN; count];
    op.dual_divergence_into(cth.each_ref().map(Vec::as_slice), &mut dual_divergence)
        .expect("dual periodic divergence");
    assert!(dual_divergence.iter().all(|x| x.abs() < 4.0e-14));
    let mut invalid = [vec![19.; count], vec![19.; count], vec![19.; count + 1]];
    assert!(op
        .curl_terms_into(
            e.each_ref().map(Vec::as_slice),
            invalid.each_mut().map(Vec::as_mut_slice),
            active,
            |_, _, _, _| panic!("no work before rejecting seam duplicates")
        )
        .is_err());
    assert!(invalid.iter().flatten().all(|&x| x == 19.));
}
