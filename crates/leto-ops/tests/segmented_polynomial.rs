use leto_ops::application::sparse::polynomial::{
    Error, Layout, Operation, Path, Plan, Rows, Topology,
};

#[test]
fn ordered_runs_and_refusals() -> Result<(), Error> {
    let n = 519;
    let mut src = Topology::new(3, n)?;
    let mut dst = Topology::new(5, n)?;
    let send: Vec<_> = (0..n).map(|i| (i * 7 + 1) % 3).collect();
    let recv: Vec<_> = (0..n).map(|i| if i < 513 { 2 } else { i % 2 }).collect();
    src.refresh(&send)?;
    dst.refresh(&recv)?;
    assert_eq!(src.refresh(&[3]), Err(Error::Index(3, 0)));
    assert_eq!(dst.refresh(&[1, 5]), Err(Error::Index(5, 1)));
    assert_eq!(src.indices(), send);
    assert_eq!(dst.indices(), recv);
    let u = 19;
    let x: Vec<_> = (0..3 * u)
        .map(|i| {
            if i % u == 0 {
                1.0
            } else {
                (i + 2) as f64 / 29.0
            }
        })
        .collect();
    let mut y: Vec<_> = (0..n * u).map(|i| (i % 101) as f64 / 73.0).collect();
    let w: Vec<_> = (0..n * u)
        .map(|i| {
            if i % u == 0 {
                1.0
            } else {
                (i % 31) as f64 / 17.0
            }
        })
        .collect();
    for e in 0..n {
        y[e * u] = match e {
            0 => 1e16,
            256 => -1e16,
            257 | 512 => 1.0,
            _ => 0.0,
        };
    }
    let mut reference = vec![0.0f64; 5 * u];
    for r in 0..5 {
        let list: Vec<_> = (0..n).filter(|&i| recv[i] == r).collect();
        for lane in 0..u {
            for block in list.chunks(256) {
                let mut sum = 0.0;
                for &e in block {
                    sum += ((1.0 * x[send[e] * u + lane]) * y[e * u + lane]) * w[e * u + lane];
                }
                reference[r * u + lane] += sum;
            }
        }
    }
    assert_eq!(reference[2 * u], 1.0); // unblocked result would be two
    let a = Layout::dense(Rows::Indexed(0), 1, u)?;
    let b = Layout::dense(Rows::Batch, 1, u)?;
    let inputs = [x.as_slice(), y.as_slice(), w.as_slice()];
    for pitch in [u, u + 7] {
        let out = Layout {
            pitch,
            ..Layout::dense(Rows::Indexed(1), 1, u)?
        };
        let plan = Plan::<f64, 3>::new(
            u,
            vec![a, b, b],
            vec![out],
            vec![Operation {
                inputs: [0, 1, 2],
                output: 0,
                paths: vec![Path {
                    segments: [0; 3],
                    target: 0,
                    coefficient: 1.0,
                }],
            }],
        )?;
        let mut tmp = plan.scratch(8)?;
        let mut z = vec![0.0; 5 * pitch];
        assert_eq!(
            plan.execute(n, &[&src, &dst], &inputs, &mut [Some(&mut z)], &mut [], 1),
            Err(Error::Capacity)
        );
        assert_eq!(
            plan.execute(
                n - 1,
                &[&src, &dst],
                &inputs,
                &mut [Some(&mut z)],
                &mut tmp,
                1
            ),
            Err(Error::Shape)
        );
        for budget in [1, 2, 3, 4, 8] {
            z.fill(0.0);
            plan.execute(
                n,
                &[&src, &dst],
                &inputs,
                &mut [Some(&mut z)],
                &mut tmp,
                budget,
            )?;
            for (row, expected) in z.chunks(pitch).zip(reference.chunks(u)) {
                for (v, w) in row.iter().zip(expected) {
                    assert_eq!(v.to_bits(), w.to_bits())
                }
                assert!(row[u..].iter().all(|&v| v == 0.0));
            }
        }
    }
    for coefficient in [f64::MAX, 1e-100, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Plan::<f32, 1>::new(
                u,
                vec![a],
                vec![b],
                vec![Operation {
                    inputs: [0],
                    output: 0,
                    paths: vec![Path {
                        segments: [0],
                        target: 0,
                        coefficient
                    }]
                }]
            ),
            Err(Error::Coefficient)
        ));
    }
    Ok(())
}

#[test]
fn mixed_outputs_and_refresh() -> Result<(), Error> {
    let mut map = Topology::new(2, 4)?;
    let b = Layout::dense(Rows::Batch, 1, 2)?;
    let r = Layout::dense(Rows::Indexed(0), 1, 2)?;
    let s = Layout {
        rows: Rows::Shared,
        segments: 1,
        pitch: 1,
        stride: 1,
        reduce: true,
    };
    let op = |output| Operation {
        inputs: [0],
        output,
        paths: vec![Path {
            coefficient: 2.0,
            target: 0,
            segments: [0],
        }],
    };
    let p = Plan::<f32, 1>::new(2, vec![b], vec![r, s, b], vec![op(0), op(1), op(2)])?;
    let mut tmp = p.scratch(1)?;
    for ids in [&[1, 0, 1, 0][..], &[0, 0, 1], &[]] {
        map.refresh(ids)?;
        let mut a = [0.; 4];
        let mut sum = [0.];
        let mut batch = [0.; 8];
        p.execute(
            ids.len(),
            &[&map],
            &[&[1., 2., 3., 4., 5., 6., 7., 8.]],
            &mut [Some(&mut a), Some(&mut sum), Some(&mut batch)],
            &mut tmp,
            1,
        )?;
        let mut expected = [0.; 4];
        for (e, &id) in ids.iter().enumerate() {
            for j in 0..2 {
                let v = 2. * (2 * e + j + 1) as f32;
                expected[id * 2 + j] += v;
                assert_eq!(batch[2 * e + j], v);
            }
        }
        assert_eq!(a, expected);
        assert_eq!(sum[0], expected.iter().sum::<f32>());
    }
    Ok(())
}

#[test]
fn strided_path_order_and_validation() -> Result<(), Error> {
    let src = Layout {
        rows: Rows::Batch,
        segments: 2,
        pitch: 6,
        stride: 3,
        reduce: false,
    };
    let dst = Layout {
        rows: Rows::Shared,
        ..src
    };
    let path = |target, segment, coefficient| Path {
        segments: [segment],
        target,
        coefficient,
    };
    let op = |paths| Operation {
        inputs: [0],
        output: 0,
        paths,
    };
    let build = |ops| Plan::<f64, 1>::new(2, vec![src], vec![dst], ops);
    let p = build(vec![
        op(vec![path(1, 1, 1.), path(1, 0, 1e16)]),
        op(vec![path(1, 0, -1e16)]),
    ])?;
    let mut tmp = p.scratch(1)?;
    let mut out = [0., 0., 42., 0., 0.];
    let input = [1., 1., 7., 1., 2.];
    p.execute(1, &[], &[&input], &mut [Some(&mut out)], &mut tmp, 1)?;
    assert_eq!(out, [0., 0., 42., 0., 2.]);
    assert!(matches!(
        build(vec![op(vec![path(2, 0, 1.)])]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        build(vec![op(vec![path(0, 2, 1.)])]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        Layout::dense(Rows::Batch, usize::MAX, 2),
        Err(Error::Overflow)
    ));
    assert_eq!(
        p.execute(1, &[], &[&input[..4]], &mut [Some(&mut out)], &mut tmp, 1),
        Err(Error::Shape)
    );
    assert_eq!(out, [0., 0., 42., 0., 2.]);
    Ok(())
}
