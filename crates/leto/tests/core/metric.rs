//! The metric methods of `Vector` and `Point` follow the dimension (#624).
//!
//! Where a type is written out below, the annotation is the assertion.

use aequitas::dimension::Local;
use aequitas::systems::si::dimensions as si;
use aequitas::systems::si::quantities::{Angle, Area, Dimensionless, Energy, Length, Volume};
use aequitas::systems::si::units::{CubicMillimeter, Degree, Millimeter, SquareMillimeter};
use aequitas::unit::LocalUnit;
use aequitas::Quantity;
use leto::geometry::{metric::*, Isometry3, Point3, Translation3, Unit, UnitQuaternion, Vector3};

type MeshLength = Quantity<f64, Local<si::Length>>;
type MeshArea = Quantity<f64, Local<si::Area>>;
type MeshVolume = Quantity<f64, Local<si::Volume>>;

// The columns of 7 times a rotation. Each has length 7, they are orthogonal, and
// they span a cube: |U| = 7, |U × V| = 49, (U × V)·W = 343.
const U: [f64; 3] = [2.0, 3.0, 6.0];
const V: [f64; 3] = [6.0, 2.0, -3.0];
const W: [f64; 3] = [-3.0, 6.0, -2.0];
const U_CROSS_V: [f64; 3] = [-21.0, 42.0, -14.0];

#[test]
fn metres_give_square_and_cubic_metres() {
    let [u, v, w] = [U, V, W].map(Vector3::<f64, si::Length>::from_array);

    let length: Length = u.norm();
    let squared: Area = u.norm_squared();
    let inner: Area = u.dot(v);
    let normal: Vector3<f64, si::Area> = u.cross(v);
    let area: Area = normal.norm();
    let volume: Volume = normal.dot(w);
    assert_eq!(length, Length::from_base(7.0));
    assert_eq!(squared, Area::from_base(49.0));
    assert_eq!(inner, Area::from_base(0.0));
    assert_eq!(normal.as_array(), &U_CROSS_V);
    assert_eq!(area, Area::from_base(49.0));
    assert_eq!(volume, Volume::from_base(343.0));

    // U + V − (U − W) = V + W = (3, 8, −5), whose square is 9 + 64 + 25.
    let (p, q) = (Point3::from_coords(u + v), Point3::from_coords(u - w));
    let between: Length = p.distance(q);
    let between_squared: Area = p.distance_squared(q);
    assert_eq!(between_squared, Area::from_base(98.0));
    assert_eq!(between, between_squared.sqrt());
    assert_eq!((u + v).distance(u - w), between);
    assert_eq!((u + v).distance_squared(u - w), between_squared);
}

#[test]
fn a_mesh_in_millimetres_keeps_its_counts_until_its_unit_is_applied() {
    let [u, v, w] = [U, V, W].map(Vector3::<f64, Local<si::Length>>::from_array);
    let length: MeshLength = u.norm();
    let area: MeshArea = u.cross(v).norm();
    let volume: MeshVolume = u.cross(v).dot(w);
    let origin = Point3::<f64, Local<si::Length>>::origin();
    let height: MeshLength = origin.distance(Point3::from_coords(w));
    let height_squared: MeshArea = origin.distance_squared(Point3::from_coords(w));
    assert_eq!(height, MeshLength::from_base(7.0));
    assert_eq!(height_squared, height * height);

    let unit = LocalUnit::<si::Length>::of::<Millimeter>();
    assert_eq!(unit.to_si(length), Length::from_unit::<Millimeter>(7.0));
    assert_eq!(unit.to_si(area), Area::from_unit::<SquareMillimeter>(49.0));
    assert_eq!(
        unit.to_si(volume),
        Volume::from_unit::<CubicMillimeter>(343.0)
    );
}

#[test]
fn the_operands_of_a_product_may_differ_in_dimension() {
    let normal = Vector3::<f64>::from_array([0.0, 0.0, 1.0]);
    let displacement = Vector3::<f64, si::Length>::from_array(U);
    let on_mesh = Vector3::<f64, Local<si::Length>>::from_array(U);

    // The height of a point over a plane, and the direction along the plane.
    let height: Length = displacement.dot(normal);
    assert_eq!(height, Length::from_base(6.0));
    let height: MeshLength = on_mesh.dot(normal);
    assert_eq!(height, MeshLength::from_base(6.0));
    let along: Vector3<f64, Local<si::Length>> = CrossProduct::cross(normal, on_mesh);
    assert_eq!(along.as_array(), &[-3.0, 2.0, 0.0]);

    let force = Vector3::<f64, si::Force>::from_array([1.0, 1.0, 1.0]);
    let work: Energy = force.dot(displacement);
    assert_eq!(work, Energy::from_base(11.0));

    // Voxels times metres per voxel.
    let voxels = Vector3::<f64, si::IndexOffset>::from_array([1.0, 0.0, 2.0]);
    let spacing = Vector3::<f64, si::GridSpacing>::from_array([0.5, 0.5, 3.0]);
    let offset: Length = voxels.dot(spacing);
    assert_eq!(offset, Length::from_base(6.5));

    // The unit cancels, so the phase of a wave is a plain ratio.
    let wave = Vector3::<f64, Local<si::ReciprocalLength>>::from_array([0.0, 0.0, 0.5]);
    let phase: Dimensionless = wave.dot(on_mesh);
    assert_eq!(phase, Dimensionless::from_base(3.0));
}

#[test]
fn directions_have_no_dimension_and_limits_have_that_of_the_vector() {
    let u = Vector3::<f64, si::Length>::from_array([0.0, 3.0, 4.0]);
    let direction: Vector3<f64> = u.normalize();
    assert_eq!(direction.as_array(), &[0.0, 0.6, 0.8]);
    assert_eq!(u.into_unit().into_inner(), direction);
    assert_eq!(
        u.try_normalize(Length::from_unit::<Millimeter>(1.0)),
        Some(direction)
    );
    assert_eq!(u.try_normalize(Length::from_base(5.0)), None);

    let capped: Vector3<f64, si::Length> = u.cap_magnitude(Length::from_base(2.5));
    assert_eq!(capped.as_array(), &[0.0, 1.5, 2.0]);
    assert_eq!(u.cap_magnitude(Length::from_base(5.0)), u);

    let mesh = Vector3::<f64, Local<si::Length>>::from_array([0.0, 3.0, 4.0]);
    assert_eq!(mesh.normalize(), direction);
    assert_eq!(
        mesh.try_normalize(MeshLength::from_base(4.9)),
        Some(direction)
    );
    assert_eq!(
        mesh.cap_magnitude(MeshLength::from_base(2.5)).as_array(),
        capped.as_array()
    );
}

#[test]
fn an_angle_between_lengths_is_an_angle() {
    let right = Angle::from_unit::<Degree>(90.0);
    let tolerance = Angle::from_base(4.0 * f64::EPSILON);

    let [u, v] = [U, V].map(Vector3::<f64, si::Length>::from_array);
    let angle: Angle = u.angle(v);
    assert!((angle - right).abs() <= tolerance);
    let [u, v] = [U, V].map(Vector3::<f64, Local<si::Length>>::from_array);
    let angle: Angle = u.angle(v);
    assert!((angle - right).abs() <= tolerance);
    let [u, v] = [U, V].map(Vector3::<f64>::from_array);
    let radians: f64 = u.angle(v);
    assert_eq!(radians, angle.into_base());
}

#[test]
fn rigid_motion_keeps_the_dimension() {
    let axis = Unit::new_normalize(Vector3::new(1.0, 2.0, -3.0));
    let turn = UnitQuaternion::from_axis_angle(axis, Angle::from_base(0.7));
    let bare = Isometry3::from_parts(Translation3::new(4.0, -1.0, 0.5), turn);
    let typed = Isometry3::from_parts(
        Translation3::from_vector(Vector3::<f64, Local<si::Length>>::from_array([
            4.0, -1.0, 0.5,
        ])),
        turn,
    );

    let moved: Point3<f64, Local<si::Length>> = typed.transform_point(Point3::from_array(U));
    assert_eq!(
        moved.as_array(),
        bare.transform_point(Point3::from_array(U)).as_array()
    );
}

/// Importing the traits must not change a call on untyped geometry, nor take the
/// dimension from a vector that has none yet. The first function is the shape of
/// a caller that a dimension-mapping return type broke: nothing before the
/// last line says that the vertices are untyped.
#[test]
fn untyped_calls_stay_bare_and_infer_the_dimension() {
    fn faces_away(vertices: [[f64; 3]; 3], outward: Vector3<f64>) -> bool {
        let [a, b, c] = vertices.map(Vector3::from);
        let normal = (b - a).cross(c - a);
        normal.norm_squared().sqrt() > 1e-12 && normal.dot(outward) < 0.0
    }
    let triangle = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    assert!(faces_away(triangle, Vector3::new(0.0, 0.0, -1.0)));
    assert!(!faces_away(triangle, Vector3::z()));

    let up = Vector3::<f64>::from_array([0.0, 3.0, 4.0]).cross(Vector3::x());
    assert_eq!(up.as_array(), &[0.0, 4.0, -3.0]);
    let distance: f64 = Point3::<f64>::origin().distance(Point3::from_array(U));
    assert_eq!(distance, 7.0);
}

/// A dimension without an exponent is one all the same if aequitas names it.
#[test]
fn only_the_plain_number_is_untyped() {
    let turn = Vector3::<f64, si::Angle>::from_array([0.0, 0.3, 0.4]);
    let angle: Angle = turn.norm();
    assert_eq!(angle, Angle::from_base(0.5));
}

/// Every method, over values that overflow, underflow and are not finite.
macro_rules! same_bits {
    ($name:ident, $scalar:ident) => {
        #[test]
        fn $name() {
            const VALUES: [$scalar; 9] = [
                0.0,
                -1.5,
                0.1,
                $scalar::MIN_POSITIVE / 4.0,
                $scalar::MAX,
                -$scalar::MAX / 3.0,
                $scalar::EPSILON,
                $scalar::INFINITY,
                $scalar::NAN,
            ];
            fn vector(index: usize) -> [$scalar; 3] {
                [
                    VALUES[index % 9],
                    VALUES[index / 9 % 9],
                    VALUES[index / 81 % 9],
                ]
            }
            macro_rules! check {
                ($a:ident, $b:ident, $dimension:ty) => {{
                    let [x, y] = [$a, $b].map(Vector3::<$scalar>::from_array);
                    let [u, v] = [$a, $b].map(Vector3::<$scalar, $dimension>::from_array);
                    let (p, q) = (Point3::from_coords(u), Point3::from_coords(v));
                    let bits = $scalar::to_bits;
                    for (bare, typed) in [
                        (x.norm(), u.norm().into_base()),
                        (x.norm_squared(), u.norm_squared().into_base()),
                        (x.dot(y), u.dot(v).into_base()),
                        (x.distance(y), u.distance(v).into_base()),
                        (x.distance(y), p.distance(q).into_base()),
                        (x.distance_squared(y), u.distance_squared(v).into_base()),
                        (x.distance_squared(y), p.distance_squared(q).into_base()),
                        (x.angle(y), u.angle(v).into_base()),
                    ] {
                        assert_eq!(bits(bare), bits(typed), "{x:?} {y:?}");
                    }
                    for (bare, typed) in [
                        (x.cross(y).into_array(), u.cross(v).into_array()),
                        (x.normalize().into_array(), u.normalize().into_array()),
                        (
                            x.cap_magnitude(0.7).into_array(),
                            u.cap_magnitude(Quantity::from_base(0.7)).into_array(),
                        ),
                        (
                            x.try_normalize(0.7).unwrap_or(y).into_array(),
                            u.try_normalize(Quantity::from_base(0.7))
                                .unwrap_or(v.with_dimension())
                                .into_array(),
                        ),
                    ] {
                        assert_eq!(bare.map(bits), typed.map(bits), "{x:?} {y:?}");
                    }
                }};
            }
            // 367 is coprime to 729, so `b` runs through every triple as `a` does.
            for index in 0..729 {
                let (a, b) = (vector(index), vector((index * 367 + 5) % 729));
                check!(a, b, si::Length);
                check!(a, b, Local<si::Length>);
            }
        }
    };
}

same_bits!(typed_and_bare_results_have_the_same_bits_in_f32, f32);
same_bits!(typed_and_bare_results_have_the_same_bits_in_f64, f64);
