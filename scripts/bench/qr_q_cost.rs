//! Identical, standalone Q-only harness copied into both immutable checkouts.
//! The baseline executable writes one real QR factor; both roles read those
//! exact little-endian packed, head and beta bits before timing.

use leto::Array2;
use leto_ops::{qr_decompose, QrDecomposition};
use std::{
    fs::File,
    hint::black_box,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    time::Instant,
};

fn write_values(path: &Path, values: impl Iterator<Item = f32>) {
    let mut output = BufWriter::new(File::create(path).expect("create output"));
    for x in values {
        output
            .write_all(&x.to_bits().to_le_bytes())
            .expect("write exact f32 bits");
    }
    output.flush().expect("flush binary fixture");
}

fn fixture(m: usize, n: usize, path: &Path) {
    let input = Array2::from_shape_fn([m, n], |[row, col]| {
        if row == col {
            5.0_f32
        } else {
            0.01 / (1.0 + row.abs_diff(col) as f32)
        }
    });
    let qr = qr_decompose(&input.view()).expect("full-rank target");
    assert_eq!(qr.shape(), (m, n));
    assert_eq!(qr.packed().len(), m * n);
    assert_eq!(qr.heads().len(), n);
    assert_eq!(qr.betas().len(), n);
    write_values(
        path,
        qr.packed()
            .iter()
            .chain(qr.heads())
            .chain(qr.betas())
            .copied(),
    );
}

fn read_factor(m: usize, n: usize, path: &Path) -> QrDecomposition<f32> {
    let mut input = BufReader::new(File::open(path).expect("open exact factor"));
    let mut take = |len| {
        (0..len)
            .map(|_| {
                let mut bytes = [0_u8; 4];
                input.read_exact(&mut bytes).expect("read exact factor bits");
                let x = f32::from_bits(u32::from_le_bytes(bytes));
                assert!(x.is_finite(), "nonfinite factor");
                x
            })
            .collect::<Vec<_>>()
    };
    let packed = take(m * n);
    let heads = take(n);
    let betas = take(n);
    let mut extra = [0_u8; 1];
    assert_eq!(input.read(&mut extra).expect("read fixture EOF"), 0);
    QrDecomposition::from_raw_parts(packed, heads, betas, m, n)
}

fn run_mode(args: &[String]) {
    assert_eq!(args.len(), 6, "usage: mode m n factor output-or-repeat");
    let m: usize = args[2].parse().expect("row count");
    let n: usize = args[3].parse().expect("column count");
    assert!(n > 0 && m >= n);
    let factor = Path::new(&args[4]);
    match args[1].as_str() {
        "fixture" => {
            assert_eq!(args[5], "-");
            fixture(m, n, factor);
        }
        "verify" => {
            let qr = read_factor(m, n, factor);
            let q = qr.q();
            assert_eq!(q.shape(), [m, m]);
            let q = q.as_slice().expect("dense Q");
            assert!(q.iter().all(|x| x.is_finite()));
            write_values(Path::new(&args[5]), q.iter().copied());
        }
        "sample" => {
            let qr = read_factor(m, n, factor);
            let repeat: usize = args[5].parse().expect("positive repeat count");
            assert!(repeat > 0);
            drop(black_box(black_box(&qr).q()));
            let start = Instant::now();
            for _ in 0..repeat {
                drop(black_box(black_box(&qr).q()));
            }
            println!("elapsed_ns={}", start.elapsed().as_nanos());
        }
        _ => panic!("unknown mode"),
    }
}

#[cfg(not(test))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    run_mode(&args);
}

#[cfg(test)]
#[test]
fn qr_q_cost_test_role() {
    // The actual Cargo test harness owns its command arguments. Pass the
    // same role inputs explicitly without interpreting a libtest argument.
    let mut args = vec![String::from("qr_q_cost_test_role")];
    for name in ["MODE", "ROWS", "COLS", "FACTOR", "OUTPUT_OR_REPEAT"] {
        args.push(std::env::var(format!("QR_Q_ROLE_{name}")).expect("explicit test role input"));
    }
    run_mode(&args);
}
