//! Per-tree insert and delete work behind `update` and `delete`.

use alloc::collections::BTreeMap;
#[cfg(feature = "parallel")]
use alloc::vec::Vec;

use super::TreeSlot;
#[cfg(feature = "parallel")]
use super::fanout::fan_out_pays;
use crate::error::RcfResult;
use crate::forest::point_store::PointStore;
use crate::sampler::SamplerOp;
use crate::tree::PointAccessor;

/// Serial insert walk: feeds `new_idx` to every tree on the calling
/// thread and reclaims, as it goes, each slot whose last reference an
/// eviction just dropped (together with its timestamp).
///
/// Nothing is collected: a tree evicts at most one point per update,
/// and reclaiming it before the next tree runs is equivalent to
/// reclaiming it after the walk. No tree holds a reference to a slot
/// whose count reached zero, and the freed slot cannot be handed out
/// again before the walk ends because the new point was stored before
/// it started.
pub(super) fn update_trees_serial<const D: usize>(
    trees: &mut [TreeSlot<D>],
    store: &mut PointStore<D>,
    timestamps: &mut BTreeMap<usize, u64>,
    new_idx: usize,
) -> RcfResult<()> {
    for slot in trees.iter_mut() {
        if let Some(evicted) = process_tree_update(slot, store, new_idx)? {
            store.set_free(evicted)?;
            timestamps.remove(&evicted);
        }
    }
    Ok(())
}

/// Parallel insert walk: fans `new_idx` out over rayon
/// `par_chunks_mut` and returns the evicted point indices whose
/// refcount just hit zero, for the caller to reclaim single-threaded
/// once the workers are done.
///
/// The point store is borrowed immutably from the closures - refcount
/// mutations are atomic, slot mutations happen only through
/// `&mut PointStore` outside the parallel block. The per-chunk lists
/// are merged by the reduction itself, and an empty list owns no
/// buffer, so the walk allocates only for a slot that is actually
/// reclaimed.
#[cfg(feature = "parallel")]
pub(super) fn update_trees_parallel<const D: usize>(
    trees: &mut [TreeSlot<D>],
    store: &PointStore<D>,
    new_idx: usize,
) -> RcfResult<Vec<usize>> {
    use rayon::prelude::*;
    let chunk_size = trees.len().div_ceil(rayon::current_num_threads()).max(1);
    trees
        .par_chunks_mut(chunk_size)
        .map(|chunk| -> RcfResult<Vec<usize>> {
            let mut local = Vec::new();
            for slot in chunk {
                local.extend(process_tree_update(slot, store, new_idx)?);
            }
            Ok(local)
        })
        .try_reduce(Vec::new, |mut merged: Vec<usize>, mut local: Vec<usize>| {
            if merged.is_empty() {
                Ok(local)
            } else {
                merged.append(&mut local);
                Ok(merged)
            }
        })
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

/// Single-tree step of the insert walks: feeds the new index to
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
