//! A shared edge cursor advances every output stream. Scatter streams use a
//! stable inverse permutation, batch rows follow the first scatter for locality.
//! Shared reductions retain original edge order even in a mixed plan.
use super::{Element, Error, Plan, Rows, Topology};
use std::ops::Range;

struct Call<'a, T> {
    batch: usize,
    maps: &'a [&'a Topology],
    inputs: &'a [&'a [T]],
    permutation: Option<&'a Topology>,
}

impl<T: Element, const N: usize> Plan<T, N> {
    /// Add into existing destinations. None skips an unrequested gradient.
    /// Budget one is serial. A single output may partition whole destination
    /// runs over the Moirai pool without splitting any reduction. Warm the
    /// runtime separately when measuring allocations.
    pub fn execute(
        &self,
        batch: usize,
        maps: &[&Topology],
        inputs: &[&[T]],
        outputs: &mut [Option<&mut [T]>],
        scratch: &mut [T],
        budget: usize,
    ) -> Result<(), Error> {
        let need = self.scratch_len(budget)?;
        if scratch.len() < need {
            return Err(Error::Capacity);
        }
        if inputs.len() != self.inputs.len() || outputs.len() != self.outputs.len() {
            return Err(Error::Shape);
        }
        for (&layout, data) in self.inputs.iter().zip(inputs) {
            layout.check_buffer(batch, maps, data.len(), self.u)?;
        }
        let mut permutation = None;
        for (&layout, data) in self.outputs.iter().zip(outputs.iter()) {
            if let Some(buf) = data {
                layout.check_buffer(batch, maps, buf.len(), self.u)?;
            } else {
                layout.count(batch, maps)?;
            }
            if let Rows::Indexed(k) = layout.rows {
                permutation.get_or_insert(maps[k]);
            }
        }
        if batch == 0 || self.terms.is_empty() {
            return Ok(());
        }
        let call = Call {
            batch,
            maps,
            inputs,
            permutation,
        };
        #[cfg(feature = "parallel")]
        if need > self.space {
            if let [Some(dst)] = outputs {
                return self.partition(&call, dst, &mut scratch[..need]);
            }
        }
        self.stream(&call, outputs, scratch, 0..batch, 0)
    }

    #[cfg(feature = "parallel")]
    fn partition(&self, call: &Call<'_, T>, dst: &mut [T], scratch: &mut [T]) -> Result<(), Error> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let layout = self.outputs[0];
        let rows = layout.count(call.batch, call.maps)?;
        let tasks = (scratch.len() / self.space).min(rows);
        let chunk = rows.div_ceil(tasks);
        let stride = layout.pitch.saturating_mul(chunk);
        // Each job owns a disjoint interval of complete rows and scratch.
        let mut jobs: [Option<_>; 64] = std::array::from_fn(|_| None);
        let mut count = 0;
        for (i, (data, tmp)) in dst
            .chunks_mut(stride)
            .zip(scratch.chunks_exact_mut(self.space))
            .enumerate()
        {
            let row = i * chunk;
            if row >= rows {
                break;
            }
            let end = (row + chunk).min(rows);
            let range = match layout.rows {
                Rows::Batch => row..end,
                Rows::Shared => 0..call.batch,
                Rows::Indexed(k) => {
                    let p = &call.maps[k].offsets;
                    p[row]..p[end]
                }
            };
            jobs[i] = Some((data, tmp, range, row));
            count += 1;
        }
        let failed = AtomicBool::new(false);
        moirai::for_each_chunk_mut_with::<moirai::Parallel, _, _>(&mut jobs[..count], 1, |job| {
            if let Some((data, tmp, range, row)) = &mut job[0] {
                if self
                    .stream(call, &mut [Some(data)], tmp, range.clone(), *row)
                    .is_err()
                {
                    failed.store(true, Ordering::Relaxed);
                }
            }
        });
        if failed.into_inner() {
            Err(Error::Kernel)
        } else {
            Ok(())
        }
    }

    #[inline]
    fn stream(
        &self,
        call: &Call<'_, T>,
        outputs: &mut [Option<&mut [T]>],
        scratch: &mut [T],
        range: Range<usize>,
        base: usize,
    ) -> Result<(), Error> {
        let u = self.u;
        // For one unreduced scatter term the map and operand layouts are
        // invariant across all edges. Walk complete runs, avoiding a second
        // index lookup and a descriptor loop per edge.
        if let ([term], [Some(dst)]) = (self.terms.as_slice(), &mut *outputs) {
            let layout = self.outputs[0];
            if let Rows::Indexed(k) = layout.rows {
                if !layout.reduce {
                    let map = call.maps[k];
                    let sources = term.inputs.map(|id| (self.inputs[id], call.inputs[id]));
                    let (block, rest) = scratch.split_at_mut(u);
                    let total = &mut rest[..u];
                    let mut pos = range.start;
                    while pos < range.end {
                        let row = map.ids[map.order[pos]];
                        let end = map.offsets[row + 1];
                        let offset = (row - base) * layout.pitch + term.target;
                        let long = end - pos > 256;
                        if long {
                            total.fill(T::default());
                        }
                        for chunk in map.order[pos..end].chunks(256) {
                            block.fill(T::default());
                            for &e in chunk {
                                let operands = std::array::from_fn::<_, N, _>(|j| {
                                    let (src, data) = sources[j];
                                    let r = match src.rows {
                                        Rows::Batch => e,
                                        Rows::Shared => 0,
                                        Rows::Indexed(m) => call.maps[m].ids[e],
                                    };
                                    let start = r * src.pitch + term.offsets[j];
                                    &data[start..start + u]
                                });
                                T::segment_add(term.c, operands, block)
                                    .map_err(|_| Error::Kernel)?;
                            }
                            if long {
                                for (a, &v) in total.iter_mut().zip(block.iter()) {
                                    *a += v;
                                }
                            }
                        }
                        let values = if long { &*total } else { &*block };
                        for (a, &v) in dst[offset..offset + u].iter_mut().zip(values) {
                            *a += v;
                        }
                        pos = end;
                    }
                    return Ok(());
                }
            }
        }
        for i in range {
            let edge = call.permutation.map_or(i, |m| m.order[i]);
            for (term, tmp) in self.terms.iter().zip(scratch.chunks_exact_mut(2 * u)) {
                let Some(out) = outputs[term.output].as_deref_mut() else {
                    continue;
                };
                let layout = self.outputs[term.output];
                let (e, row, start, end) = match layout.rows {
                    Rows::Batch => (edge, edge, i, i + 1),
                    Rows::Shared => (i, 0, 0, call.batch),
                    Rows::Indexed(k) => {
                        let m = call.maps[k];
                        let e = m.order[i];
                        let r = m.ids[e];
                        (e, r, m.offsets[r], m.offsets[r + 1])
                    }
                };
                let operands = std::array::from_fn::<_, N, _>(|j| {
                    let id = term.inputs[j];
                    let src = self.inputs[id];
                    let r = match src.rows {
                        Rows::Batch => e,
                        Rows::Shared => 0,
                        Rows::Indexed(k) => call.maps[k].ids[e],
                    };
                    let offset = r * src.pitch + term.offsets[j];
                    &call.inputs[id][offset..offset + u]
                });
                let offset = (row - base) * layout.pitch + term.target;
                if layout.rows == Rows::Batch && !layout.reduce {
                    T::segment_add(term.c, operands, &mut out[offset..offset + u])
                        .map_err(|_| Error::Kernel)?;
                    continue;
                }
                let (block, total) = tmp.split_at_mut(u);
                if (i - start) % 256 == 0 {
                    block.fill(T::default());
                }
                T::segment_add(term.c, operands, block).map_err(|_| Error::Kernel)?;
                if i + 1 != end && (i + 1 - start) % 256 != 0 {
                    continue;
                }
                let values = if end - start <= 256 {
                    block
                } else {
                    if i - start < 256 {
                        total.fill(T::default());
                    }
                    for (a, &b) in total.iter_mut().zip(block.iter()) {
                        *a += b;
                    }
                    if i + 1 != end {
                        continue;
                    }
                    total
                };
                if layout.reduce {
                    let mut value = T::default();
                    for &v in values.iter() {
                        value += v;
                    }
                    out[offset] += value;
                } else {
                    for (a, &b) in out[offset..offset + u].iter_mut().zip(values.iter()) {
                        *a += b;
                    }
                }
            }
        }
        Ok(())
    }
}
