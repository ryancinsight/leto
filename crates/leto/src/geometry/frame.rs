//! Coordinate-frame markers for points and displacements.
//!
//! A frame occupies no storage. It is the type-level name of an axis order or
//! anatomical convention, so a length in LPS cannot be subtracted from a voxel
//! index in k-j-i order.

/// Coordinate frame carried by a [`Point`](super::Point) or [`Vector`](super::Vector).
///
/// Implement this for a zero-sized marker. The geometry algorithms never read
/// the frame; they only refuse to combine two different ones.
pub trait CoordinateFrame: Copy + Send + Sync + Unpin + 'static {}

/// No declared frame.
///
/// This is the default so `Point3<T>` and `Vector3<T>` keep their previous
/// meaning: a bare scalar geometry value with no unit and no axis convention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Unframed;

impl CoordinateFrame for Unframed {}

/// Left-posterior-superior anatomical frame.
///
/// Axis 0 increases toward the subject's left, axis 1 toward posterior, and
/// axis 2 toward superior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Lps;

impl CoordinateFrame for Lps {}

/// Right-anterior-superior anatomical frame.
///
/// Axis 0 increases toward the subject's right, axis 1 toward anterior, and
/// axis 2 toward superior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Ras;

impl CoordinateFrame for Ras {}

/// Cartesian axis order with axis 0 = x, axis 1 = y, axis 2 = z.
///
/// This is the order of a leto volume shaped `[nx, ny, nz]`. It names the
/// axis order only; anatomical sign lives on [`Lps`] or [`Ras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Xyz;

impl CoordinateFrame for Xyz {}

/// Index axis order with axis 0 = k, axis 1 = j, axis 2 = i.
///
/// This is the tensor order of an image stored as `[nk, nj, ni]`. It does
/// not mix with [`Xyz`]: pairing spacing axis `m` with index axis `2 - m`
/// is a different frame, not a reorder the type will invent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Kji;

impl CoordinateFrame for Kji {}
