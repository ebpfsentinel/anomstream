//! Read-only walks over every tree, reduced to one ensemble answer.

#[cfg(feature = "std")]
use alloc::vec::Vec;

use super::TreeSlot;
#[cfg(feature = "parallel")]
use super::fanout::{codisp_fan_out_pays, fan_out_pays};
use crate::domain::DiVector;
#[cfg(feature = "parallel")]
use crate::error::RcfError;
use crate::error::RcfResult;
use crate::forest::point_store::PointStore;
#[cfg(feature = "std")]
use crate::tree::RandomCutTree;
use crate::visitor::{AttributionVisitor, ScalarScoreVisitor, ScoreAttributionVisitor};

/// Batched per-tree codisp walks with per-thread leaf cache -
/// rayon parallel across trees, component-wise reduce into
/// `(totals[n_probes], counts[n_probes])`. Each worker builds its
/// own `BTreeMap<NodeRef, f64>` so the shared-walk optimisation
/// stays intact within the thread.
#[cfg(feature = "std")]
pub(super) fn codisp_many_walks_all_trees<const D: usize>(
    trees: &[TreeSlot<D>],
    probe_indices: &[usize],
    n: usize,
) -> RcfResult<(Vec<f64>, Vec<usize>)> {
    type PerTree = (Vec<f64>, Vec<usize>);
    let per_tree_fn = |tree: &RandomCutTree<D>| -> RcfResult<PerTree> {
        use alloc::collections::BTreeMap;
        let mut totals = vec![0.0_f64; n];
        let mut counts = vec![0_usize; n];
        let mut leaf_cache: BTreeMap<crate::tree::NodeRef, f64> = BTreeMap::new();
        for (i, &idx) in probe_indices.iter().enumerate() {
            let Some(leaf) = tree.leaf_of(idx) else {
                continue;
            };
            let codisp = if let Some(hit) = leaf_cache.get(&leaf) {
                *hit
            } else {
                let c = walk_codisp(tree.store(), leaf)?;
                leaf_cache.insert(leaf, c);
                c
            };
            totals[i] += codisp;
            counts[i] = counts[i].saturating_add(1);
        }
        Ok((totals, counts))
    };

    let reduce_pair = |mut a: PerTree, b: PerTree| -> PerTree {
        for i in 0..n {
            a.0[i] += b.0[i];
            a.1[i] = a.1[i].saturating_add(b.1[i]);
        }
        a
    };

    #[cfg(feature = "parallel")]
    if codisp_fan_out_pays(trees.len()) {
        use rayon::prelude::*;
        return trees
            .par_iter()
            .map(|(tree, _, _)| per_tree_fn(tree))
            .try_reduce(
                || (vec![0.0_f64; n], vec![0_usize; n]),
                |a, b| Ok(reduce_pair(a, b)),
            );
    }

    let mut acc: PerTree = (vec![0.0_f64; n], vec![0_usize; n]);
    for (tree, _, _) in trees {
        acc = reduce_pair(acc, per_tree_fn(tree)?);
    }
    Ok(acc)
}

/// Walk `walk_codisp` on every tree that holds leaf `idx` and
/// fold the per-tree codisp into `(sum, count)`. Serial or rayon
/// parallel fold/reduce depending on the `parallel` cargo feature.
/// Trees that rejected the probe (no `leaf_of(idx)`) contribute
/// nothing. Fails on the first per-tree walk error.
pub(super) fn codisp_walk_all_trees<const D: usize>(
    trees: &[TreeSlot<D>],
    idx: usize,
) -> RcfResult<(f64, usize)> {
    #[cfg(feature = "parallel")]
    if codisp_fan_out_pays(trees.len()) {
        use rayon::prelude::*;
        return trees
            .par_iter()
            .map(|(tree, _, _)| -> RcfResult<Option<f64>> {
                let Some(leaf) = tree.leaf_of(idx) else {
                    return Ok(None);
                };
                walk_codisp(tree.store(), leaf).map(Some)
            })
            .try_fold(
                || (0.0_f64, 0_usize),
                |(t, c), step| {
                    let s = step?;
                    Ok::<_, RcfError>(match s {
                        Some(v) => (t + v, c + 1),
                        None => (t, c),
                    })
                },
            )
            .try_reduce(
                || (0.0_f64, 0_usize),
                |(t1, c1), (t2, c2)| Ok((t1 + t2, c1 + c2)),
            );
    }

    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for (tree, _, _) in trees {
        let Some(leaf) = tree.leaf_of(idx) else {
            continue;
        };
        total += walk_codisp(tree.store(), leaf)?;
        count = count.saturating_add(1);
    }
    Ok((total, count))
}

/// Stateless codisp aggregation across trees - each tree computes
/// `codisp_stateless(point)` and the forest averages the per-tree
/// results. Serial fold or rayon parallel fold/reduce depending on
/// the `parallel` cargo feature.
pub(super) fn codisp_stateless_aggregate<const D: usize>(
    trees: &[TreeSlot<D>],
    point: &[f64; D],
) -> RcfResult<(f64, usize)> {
    #[cfg(feature = "parallel")]
    if codisp_fan_out_pays(trees.len()) {
        use rayon::prelude::*;
        return trees
            .par_iter()
            .map(|(tree, _, _)| -> RcfResult<Option<f64>> {
                if tree.root().is_none() {
                    return Ok(None);
                }
                let c = tree.codisp_stateless(point)?;
                Ok(Some(c))
            })
            .try_fold(
                || (0.0_f64, 0_usize),
                |(t, c), step| {
                    let s = step?;
                    Ok::<_, RcfError>(match s {
                        Some(v) => (t + v, c + 1),
                        None => (t, c),
                    })
                },
            )
            .try_reduce(
                || (0.0_f64, 0_usize),
                |(t1, c1), (t2, c2)| Ok((t1 + t2, c1 + c2)),
            );
    }

    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for (tree, _, _) in trees {
        if tree.root().is_none() {
            continue;
        }
        total += tree.codisp_stateless(point)?;
        count += 1;
    }
    Ok((total, count))
}

/// Score aggregation across trees. Serial fold or rayon parallel
/// fold/reduce depending on the `parallel` cargo feature.
/// Walk leaf → root on `tree.store()` computing the rrcf-style
/// codisp - `max(sibling.mass / current_subtree.mass)` across
/// ancestors. Returns `0.0` when the leaf has no parent (single-
/// leaf tree).
pub(super) fn walk_codisp<const D: usize>(
    store: &crate::tree::NodeStore<D>,
    leaf: crate::tree::NodeRef,
) -> RcfResult<f64> {
    use crate::tree::NodeView;
    let mut cur = leaf;
    let mut max_disp = 0.0_f64;
    while let Some(parent_ref) = store.parent(cur)? {
        let parent = store.internal(parent_ref)?;
        let sibling_ref = if parent.left.raw() == cur.raw() {
            parent.right
        } else {
            parent.left
        };
        let sibling_mass = match store.view(sibling_ref)? {
            NodeView::Internal(i) => i.mass,
            NodeView::Leaf(l) => l.mass,
        };
        let current_mass = match store.view(cur)? {
            NodeView::Internal(i) => i.mass,
            NodeView::Leaf(l) => l.mass,
        };
        if current_mass == 0 {
            break;
        }
        #[allow(clippy::cast_precision_loss)]
        let disp = sibling_mass as f64 / current_mass as f64;
        if disp > max_disp {
            max_disp = disp;
        }
        cur = parent_ref;
    }
    Ok(max_disp)
}

/// Score aggregation across trees. Rayon parallel fold/reduce when
/// the `parallel` feature is on and the ensemble clears
/// [`fan_out_pays`]; serial fold on the calling thread otherwise.
pub(super) fn score_aggregate<const D: usize>(
    trees: &[TreeSlot<D>],
    points: &PointStore<D>,
    point: &[f64; D],
) -> RcfResult<(f64, usize)> {
    #[cfg(feature = "parallel")]
    if fan_out_pays(trees.len(), D) {
        use rayon::prelude::*;
        return trees
            .par_iter()
            .map(|(tree, _, _)| -> RcfResult<Option<f64>> {
                let Some(root) = tree.root() else {
                    return Ok(None);
                };
                let mass = tree.store().view(root)?.mass();
                let visitor = ScalarScoreVisitor::new(mass);
                let s = tree.traverse(point, points, visitor)?;
                Ok(Some(f64::from(s)))
            })
            .try_fold(
                || (0.0_f64, 0_usize),
                |(t, c), step| {
                    let s = step?;
                    Ok::<_, RcfError>(match s {
                        Some(v) => (t + v, c + 1),
                        None => (t, c),
                    })
                },
            )
            .try_reduce(
                || (0.0_f64, 0_usize),
                |(t1, c1), (t2, c2)| Ok((t1 + t2, c1 + c2)),
            );
    }

    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for (tree, _, _) in trees {
        let Some(root) = tree.root() else {
            continue;
        };
        let mass = tree.store().view(root)?.mass();
        let visitor = ScalarScoreVisitor::new(mass);
        let s = tree.traverse(point, points, visitor)?;
        total += f64::from(s);
        count += 1;
    }
    Ok((total, count))
}

/// Attribution aggregation across trees. Rayon parallel fold/reduce
/// when the `parallel` feature is on and the ensemble clears
/// [`fan_out_pays`]; serial accumulate on the calling thread
/// otherwise.
pub(super) fn attribution_aggregate<const D: usize>(
    trees: &[TreeSlot<D>],
    points: &PointStore<D>,
    point: &[f64; D],
) -> RcfResult<(DiVector, usize)> {
    #[cfg(feature = "parallel")]
    if fan_out_pays(trees.len(), D) {
        use rayon::prelude::*;
        return trees
            .par_iter()
            .map(|(tree, _, _)| -> RcfResult<Option<DiVector>> {
                let Some(root) = tree.root() else {
                    return Ok(None);
                };
                let mass = tree.store().view(root)?.mass();
                let visitor = AttributionVisitor::new(point, mass)?;
                Ok(Some(tree.traverse(point, points, visitor)?))
            })
            .try_fold(
                || (DiVector::zeros(D), 0_usize),
                |(mut acc, c), step| {
                    if let Some(di) = step? {
                        acc.accumulate(&di)?;
                        Ok::<_, RcfError>((acc, c + 1))
                    } else {
                        Ok((acc, c))
                    }
                },
            )
            .try_reduce(
                || (DiVector::zeros(D), 0_usize),
                |(mut a1, c1), (a2, c2)| {
                    a1.accumulate(&a2)?;
                    Ok((a1, c1 + c2))
                },
            );
    }

    let mut accumulator = DiVector::zeros(D);
    let mut count = 0_usize;
    for (tree, _, _) in trees {
        let Some(root) = tree.root() else {
            continue;
        };
        let mass = tree.store().view(root)?.mass();
        let visitor = AttributionVisitor::new(point, mass)?;
        let di = tree.traverse(point, points, visitor)?;
        accumulator.accumulate(&di)?;
        count += 1;
    }
    Ok((accumulator, count))
}

/// Combined score + attribution aggregation - single traversal per
/// tree via [`ScoreAttributionVisitor`]. Rayon parallel fold/reduce
/// when the `parallel` feature is on and the ensemble clears
/// [`fan_out_pays`]; serial accumulate on the calling thread
/// otherwise.
pub(super) fn score_attribution_aggregate<const D: usize>(
    trees: &[TreeSlot<D>],
    points: &PointStore<D>,
    point: &[f64; D],
) -> RcfResult<(f64, DiVector, usize)> {
    #[cfg(feature = "parallel")]
    if fan_out_pays(trees.len(), D) {
        use rayon::prelude::*;
        return trees
            .par_iter()
            .map(|(tree, _, _)| -> RcfResult<Option<(f64, DiVector)>> {
                let Some(root) = tree.root() else {
                    return Ok(None);
                };
                let mass = tree.store().view(root)?.mass();
                let visitor = ScoreAttributionVisitor::new(point, mass)?;
                let (s, di) = tree.traverse(point, points, visitor)?;
                Ok(Some((f64::from(s), di)))
            })
            .try_fold(
                || (0.0_f64, DiVector::zeros(D), 0_usize),
                |(t, mut acc, c), step| match step? {
                    Some((s, di)) => {
                        acc.accumulate(&di)?;
                        Ok::<_, RcfError>((t + s, acc, c + 1))
                    }
                    None => Ok((t, acc, c)),
                },
            )
            .try_reduce(
                || (0.0_f64, DiVector::zeros(D), 0_usize),
                |(t1, mut a1, c1), (t2, a2, c2)| {
                    a1.accumulate(&a2)?;
                    Ok((t1 + t2, a1, c1 + c2))
                },
            );
    }

    let mut total = 0.0_f64;
    let mut accumulator = DiVector::zeros(D);
    let mut count = 0_usize;
    for (tree, _, _) in trees {
        let Some(root) = tree.root() else {
            continue;
        };
        let mass = tree.store().view(root)?.mass();
        let visitor = ScoreAttributionVisitor::new(point, mass)?;
        let (s, di) = tree.traverse(point, points, visitor)?;
        total += f64::from(s);
        accumulator.accumulate(&di)?;
        count += 1;
    }
    Ok((total, accumulator, count))
}
