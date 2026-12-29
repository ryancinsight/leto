//! Line-oriented bridge for the independent NumPy/SciPy qualification.
use leto::{
    geometry::{se3_exp, se3_log, se3_log_columns, so3_exp, so3_log},
    FixedMatrix, Vector3,
};
use leto_ops::{kabsch_rigid_arrays, umeyama_similarity_arrays};
use std::io::{self, BufRead};
macro_rules! check {
    ($t:ty,$mode:ident,$fields:ident) => {{
        let a: Vec<$t> = $fields.map(|x| x.parse().expect("number")).collect();
        let mut out = Vec::new();
        if $mode == "lie" {
            let twist: [$t; 6] = a[..6].try_into().expect("twist");
            let r = FixedMatrix::from_rows(std::array::from_fn(|i| {
                std::array::from_fn(|j| a[6 + 3 * i + j])
            }));
            out.extend(so3_exp(Vector3::new(a[0], a[1], a[2])).iter().copied());
            out.extend(so3_log(r).expect("proper").into_array());
            let g = se3_exp(twist).expect("finite");
            out.extend(
                g.rotation
                    .into_inner()
                    .to_rotation_matrix3()
                    .iter()
                    .copied(),
            );
            out.extend(g.translation.into_array());
            out.extend(se3_log(g).expect("finite"));
            let col = |j: usize| Vector3::new(r[(0, j)], r[(1, j)], r[(2, j)]);
            let t = Vector3::new(a[15], a[16], a[17]);
            out.extend(se3_log_columns(col(0), col(1), col(2), t).expect("reference pose"));
        } else {
            let (x, y) = a.split_at(a.len() / 2);
            let (x, y) = (x.as_chunks::<3>().0, y.as_chunks::<3>().0);
            for fit in [kabsch_rigid_arrays(x, y), umeyama_similarity_arrays(x, y)] {
                let fit = fit.expect("solvable");
                out.extend(fit.rotation.iter().copied());
                out.extend(fit.translation);
                out.push(fit.scale);
            }
        }
        for x in out {
            print!("{x:.17e} ");
        }
        println!();
    }};
}
fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.expect("case");
        let mut fields = line.split_whitespace();
        let mode = fields.next().expect("mode");
        match fields.next().expect("precision") {
            "64" => check!(f64, mode, fields),
            "32" => check!(f32, mode, fields),
            _ => panic!("precision"),
        }
    }
}
