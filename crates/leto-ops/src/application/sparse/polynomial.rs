//! Deterministic sparse polynomials over row- and segment-strided lane vectors.
//!
//! Each run accumulates edges in original order, in independent blocks of 256
//! starting at zero. Combine blocks from left to right. Commit path totals in
//! descriptor operation order, then lexicographic (destination segment, input
//! segments, coefficient) order. Optional horizontal reduction is last, in
//! increasing lane order. No atomic floating-point updates or reassociation.
//!
//! Build once, refresh the maps at each graph change and supply the batch,
//! maps, buffers and reusable scratch to [Plan::execute]. Output is additive.
//! Only live lanes are accessed. No vector of edge products is materialized.

use hermes_simd::dispatch::sparse::SegmentProduct;
use std::ops::AddAssign;
mod execute;

/// Errors are returned before writing for all user descriptor and binding failures.
#[derive(Debug, Clone, Copy, thiserror::Error, PartialEq, Eq)]
pub enum Error {
    /// An operand, segment, stride, arity or binding is invalid.
    #[error("invalid segment descriptor or buffer shape")]
    Shape,
    /// A topology refers outside its declared row space.
    #[error("row {0} outside topology at edge {1}")]
    Index(usize, usize),
    /// Nonfinite or rounds to infinity or nonzero to zero.
    #[error("unrepresentable coefficient")]
    Coefficient,
    /// Extent arithmetic overflowed.
    #[error("address overflow")]
    Overflow,
    /// Scratch or topology capacity is insufficient.
    #[error("insufficient execution storage")]
    Capacity,
    /// Heap reservation at setup failed.
    #[error("storage reservation failed")]
    Allocation,
    /// Lane kernel refused a row.
    #[error("segment kernel rejected lane lengths")]
    Kernel,
}

/// Working precision of the segment kernel.
pub trait Element: SegmentProduct + Default + Send + Sync + AddAssign {
    /// Round once at lowering, rejecting overflow and complete underflow.
    fn coefficient(x: f64) -> Result<Self, Error>;
}
macro_rules! element {
    ($t:ty) => {
        impl Element for $t {
            fn coefficient(x: f64) -> Result<Self, Error> {
                let y = x as Self;
                if y.is_finite() && (x == 0.0 || y != 0.0) {
                    Ok(y)
                } else {
                    Err(Error::Coefficient)
                }
            }
        }
    };
}
element!(f32);
element!(f64);

/// One reusable edge map, with its stable inverse for scatter runs.
#[derive(Debug)]
pub struct Topology {
    ids: Vec<usize>,
    order: Vec<usize>,
    offsets: Vec<usize>,
    len: usize,
}

fn storage<T: Default + Copy>(len: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::Allocation)?;
    v.resize(len, T::default());
    Ok(v)
}

impl Topology {
    /// Reserve a fixed row space and maximum batch. Initially empty.
    pub fn new(rows: usize, capacity: usize) -> Result<Self, Error> {
        let size = rows.checked_add(1).ok_or(Error::Overflow)?;
        Ok(Self {
            ids: storage(capacity)?,
            order: storage(capacity)?,
            offsets: storage(size)?,
            len: 0,
        })
    }
    /// Stable counting sort. A refusal preserves the previous map.
    pub fn refresh(&mut self, ids: &[usize]) -> Result<(), Error> {
        if ids.len() > self.ids.len() {
            return Err(Error::Capacity);
        }
        if let Some((e, &r)) = ids.iter().enumerate().find(|(_, r)| **r >= self.rows()) {
            return Err(Error::Index(r, e));
        }
        self.len = ids.len();
        self.ids[..self.len].copy_from_slice(ids);
        self.offsets.fill(0);
        for &r in ids {
            self.offsets[r] += 1;
        }
        let mut count = 0;
        for n in &mut self.offsets {
            count += *n;
            *n = count;
        }
        for (e, &r) in ids.iter().enumerate().rev() {
            self.offsets[r] -= 1;
            self.order[self.offsets[r]] = e;
        }
        Ok(())
    }
    /// Number of possible gather sources or scatter destinations.
    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Active, validated indices in caller order.
    pub fn indices(&self) -> &[usize] {
        &self.ids[..self.len]
    }
}

/// Mapping of edge number to a row of a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    /// One row per edge.
    Batch,
    /// One shared row.
    Shared,
    /// Gather or scatter through this topology slot.
    Indexed(usize),
}

/// Physical storage. Strides are in elements. Lanes are contiguous.
#[derive(Debug, Clone, Copy)]
pub struct Layout {
    /// Row mapping.
    pub rows: Rows,
    /// Nonzero segments per row.
    pub segments: usize,
    /// Distance between rows, including any padding.
    pub pitch: usize,
    /// Distance between adjacent segments.
    pub stride: usize,
    /// Sum over lanes into a scalar (output only).
    pub reduce: bool,
}
impl Layout {
    /// Dense non-reducing layout.
    pub fn dense(rows: Rows, segments: usize, width: usize) -> Result<Self, Error> {
        Ok(Self {
            rows,
            segments,
            pitch: segments.checked_mul(width).ok_or(Error::Overflow)?,
            stride: width,
            reduce: false,
        })
    }
    fn check(self, u: usize) -> Result<(), Error> {
        let lanes = if self.reduce { 1 } else { u };
        if self.segments == 0
            || self.stride < lanes
            || self.pitch
                < self
                    .stride
                    .checked_mul(self.segments - 1)
                    .and_then(|n| n.checked_add(lanes))
                    .ok_or(Error::Overflow)?
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    fn count(self, batch: usize, maps: &[&Topology]) -> Result<usize, Error> {
        match self.rows {
            Rows::Batch => Ok(batch),
            Rows::Shared => Ok(1),
            Rows::Indexed(k) => maps
                .get(k)
                .filter(|m| m.len == batch)
                .map(|m| m.rows())
                .ok_or(Error::Shape),
        }
    }
    fn check_buffer(
        self,
        batch: usize,
        maps: &[&Topology],
        len: usize,
        u: usize,
    ) -> Result<(), Error> {
        let count = self.count(batch, maps)?;
        if count != 0 {
            let last = (self.segments - 1) * self.stride + if self.reduce { 1 } else { u };
            let size = (count - 1)
                .checked_mul(self.pitch)
                .and_then(|n| n.checked_add(last))
                .ok_or(Error::Overflow)?;
            if len < size {
                return Err(Error::Shape);
            }
        }
        Ok(())
    }
}

/// A segment tuple in an operation.
#[derive(Clone, Copy, Debug)]
pub struct Path<const N: usize> {
    /// Input segments in product order.
    pub segments: [usize; N],
    /// Destination segment.
    pub target: usize,
    /// Leading factor before lowering to the working precision.
    pub coefficient: f64,
}

/// One operation on buffer ids. Input and output namespaces are separate.
pub struct Operation<const N: usize> {
    /// Input buffer ids, possibly repeated.
    pub inputs: [usize; N],
    /// Output buffer id.
    pub output: usize,
    /// Path descriptors, sorted once by the compiler.
    pub paths: Vec<Path<N>>,
}

struct Term<T, const N: usize> {
    inputs: [usize; N],
    offsets: [usize; N],
    output: usize,
    target: usize,
    c: T,
}
/// Immutable homogeneous-arity plan. Bind any batch size at execution time.
pub struct Plan<T, const N: usize> {
    inputs: Vec<Layout>,
    outputs: Vec<Layout>,
    terms: Vec<Term<T, N>>,
    u: usize,
    space: usize,
}
impl<T: Element, const N: usize> Plan<T, N> {
    /// Validate, sort, round and resolve offsets once, before execution.
    pub fn new(
        u: usize,
        inputs: Vec<Layout>,
        outputs: Vec<Layout>,
        ops: Vec<Operation<N>>,
    ) -> Result<Self, Error> {
        if u == 0 || N == 0 || outputs.is_empty() || inputs.iter().any(|l| l.reduce) {
            return Err(Error::Shape);
        }
        for l in inputs.iter().chain(&outputs) {
            l.check(u)?;
        }
        let mut terms = Vec::new();
        for mut op in ops {
            let dst = outputs.get(op.output).ok_or(Error::Shape)?;
            if op.inputs.iter().any(|&id| id >= inputs.len()) {
                return Err(Error::Shape);
            }
            op.paths.sort_unstable_by(|a, b| {
                (a.target, a.segments)
                    .cmp(&(b.target, b.segments))
                    .then_with(|| a.coefficient.total_cmp(&b.coefficient))
            });
            terms
                .try_reserve(op.paths.len())
                .map_err(|_| Error::Allocation)?;
            for p in op.paths {
                if p.target >= dst.segments
                    || (0..N).any(|j| p.segments[j] >= inputs[op.inputs[j]].segments)
                {
                    return Err(Error::Shape);
                }
                terms.push(Term {
                    inputs: op.inputs,
                    output: op.output,
                    c: T::coefficient(p.coefficient)?,
                    target: p.target * dst.stride,
                    offsets: std::array::from_fn(|j| p.segments[j] * inputs[op.inputs[j]].stride),
                });
            }
        }
        let space = terms
            .len()
            .checked_mul(u)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Overflow)?;
        Ok(Self {
            inputs,
            outputs,
            terms,
            u,
            space,
        })
    }
    /// Scratch elements for a given partition budget, capped at 64.
    /// Multiple destinations share one streaming pass.
    pub fn scratch_len(&self, budget: usize) -> Result<usize, Error> {
        if budget == 0 {
            return Err(Error::Capacity);
        }
        let parts = if self.outputs.len() == 1 && cfg!(feature = "parallel") {
            budget.min(64)
        } else {
            1
        };
        self.space.checked_mul(parts).ok_or(Error::Overflow)
    }
    /// Reserve all scratch outside the hot loop.
    pub fn scratch(&self, budget: usize) -> Result<Vec<T>, Error> {
        storage(self.scratch_len(budget)?)
    }
}
