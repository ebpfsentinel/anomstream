//! Per-tree insert and delete work behind `update` and `delete`.

use alloc::vec::Vec;

use super::TreeSlot;
#[cfg(feature = "parallel")]
use super::fanout::fan_out_pays;
use crate::error::RcfResult;
use crate::forest::point_store::PointStore;
use crate::sampler::SamplerOp;
use crate::tree::PointAccessor;

/// Per-tree insert work - returns the list of evicted point indices
/// whose refcount just hit zero so the caller can finalise the slot
/// freeing single-threaded after the (possibly parallel) block.
///
/// Fans out over rayon `par_chunks_mut` when the `parallel` feature
/// is on *and* the ensemble is large enough for the fan-out to pay
/// ([`fan_out_pays`]); otherwise walks the trees on the calling
/// thread. The point store is borrowed immutably from the closures -
/// refcount mutations are atomic, slot mutations happen only through
/// `&mut PointStore` outside the parallel block.
pub(super) fn update_trees<const D: usize>(
    trees: &mut [TreeSlot<D>],
    store: &PointStore<D>,
    new_idx: usize,
) -> RcfResult<Vec<usize>> {
    #[cfg(feature = "parallel")]
    if fan_out_pays(trees.len(), D) {
        use rayon::prelude::*;
        let chunk_size = trees.len().div_ceil(rayon::current_num_threads()).max(1);
        let chunks: RcfResult<Vec<Vec<usize>>> = trees
            .par_chunks_mut(chunk_size)
            .map(|chunk| -> RcfResult<Vec<usize>> {
                let mut local = Vec::new();
                for slot in chunk {
                    local.extend(process_tree_update(slot, store, new_idx)?);
                }
                Ok(local)
            })
            .collect();
        let mut flat = Vec::new();
        for c in chunks? {
            flat.extend(c);
        }
        return Ok(flat);
    }

    let mut out = Vec::new();
    for slot in trees.iter_mut() {
        out.extend(process_tree_update(slot, store, new_idx)?);
    }
    Ok(out)
}

/// Per-tree delete - rayon `par_chunks_mut` across `trees` when the
/// `parallel` feature is on *and* the ensemble clears
/// [`fan_out_pays`], reducing the two bool flags
/// `(removed_from_any, went_to_zero)` at the end; serial on the
/// calling thread otherwise. Each worker loops through its chunk,
/// attempts sampler removal, deletes the leaf from the tree, and
/// decrements the store refcount. `PointStore::decr_ref` is atomic
/// so the shared store reference is safe to hand to every worker.
pub(super) fn delete_from_trees<const D: usize>(
    trees: &mut [TreeSlot<D>],
    store: &PointStore<D>,
    point_idx: usize,
) -> RcfResult<(bool, bool)> {
    #[cfg(feature = "parallel")]
    if fan_out_pays(trees.len(), D) {
        use rayon::prelude::*;
        let chunk_size = trees.len().div_ceil(rayon::current_num_threads()).max(1);
        let partials: RcfResult<Vec<(bool, bool)>> = trees
            .par_chunks_mut(chunk_size)
            .map(|chunk| -> RcfResult<(bool, bool)> {
                let mut any = false;
                let mut zero = false;
                for slot in chunk {
                    let (a, z) = process_tree_delete(slot, store, point_idx)?;
                    any |= a;
                    zero |= z;
                }
                Ok((any, zero))
            })
            .collect();
        let parts = partials?;
        return Ok(parts
            .into_iter()
            .fold((false, false), |(a1, z1), (a2, z2)| (a1 | a2, z1 | z2)));
    }

    let mut any = false;
    let mut zero = false;
    for slot in trees.iter_mut() {
        let (a, z) = process_tree_delete(slot, store, point_idx)?;
        any |= a;
        zero |= z;
    }
    Ok((any, zero))
}

/// Per-tree delete step used by [`delete_from_trees`] - returns
/// `(removed_here, store_hit_zero)`.
pub(super) fn process_tree_delete<const D: usize>(
    slot: &mut TreeSlot<D>,
    store: &PointStore<D>,
    point_idx: usize,
) -> RcfResult<(bool, bool)> {
    let (tree, sampler, _) = slot;
    if sampler.remove(point_idx) {
        tree.delete_with_survivors(point_idx, store, sampler.iter_indices())?;
        let hit_zero = store.decr_ref(point_idx)?;
        Ok((true, hit_zero))
    } else {
        Ok((false, false))
    }
}

/// Single-tree branch of [`update_trees`]: feeds the new index to
/// the sampler, applies the resulting `Inserted` / `Replaced` /
/// `Rejected` op to the tree + refcounts. Returns the evicted index
/// when [`PointStore::decr_ref`] reports it just hit zero; a tree
/// evicts at most one point per update, so no list is built.
pub(super) fn process_tree_update<const D: usize>(
    slot: &mut TreeSlot<D>,
    store: &PointStore<D>,
    new_idx: usize,
) -> RcfResult<Option<usize>> {
    let (tree, sampler, rng) = slot;
    let mut freed = None;
    match sampler.accept(new_idx, rng) {
        SamplerOp::Inserted => {
            let p = store
                .point(new_idx)
                .expect("just-added point must be present");
            tree.add(new_idx, p, store, rng)?;
            store.incr_ref(new_idx)?;
        }
        SamplerOp::Replaced(evicted) => {
            tree.delete_with_survivors(evicted, store, sampler.iter_indices())?;
            if store.decr_ref(evicted)? {
                freed = Some(evicted);
            }
            let p = store
                .point(new_idx)
                .expect("just-added point must be present");
            tree.add(new_idx, p, store, rng)?;
            store.incr_ref(new_idx)?;
        }
        SamplerOp::Rejected => {}
    }
    Ok(freed)
}
