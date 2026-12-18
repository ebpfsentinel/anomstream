//! Incrementally-maintained random cut binary partition.
//!
//! [`RandomCutTree`] sits on top of [`crate::tree::NodeStore`] and
//! provides three operations:
//!
//! - [`add`](RandomCutTree::add) - insert a point following Guha
//!   et al. (2016) §2: at every visited node, sample a cut over the
//!   augmented bounding box; if the cut isolates the new point from
//!   the existing subtree, splice a new internal node here, otherwise
//!   descend along the existing cut.
//! - [`delete`](RandomCutTree::delete) - remove a leaf, merge its
//!   sibling up into the parent's slot, and recompute ancestor masses
//!   and bounding boxes.
//! - [`traverse`](RandomCutTree::traverse) - walk from the root to a
//!   leaf along the stored cuts, dispatching per-node callbacks to a
//!   [`crate::visitor::Visitor`].
//!
//! The tree never owns point coordinates - callers (the forest
//! layer) hand a [`PointAccessor`] in for any operation that needs
//! to know a leaf's location.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use rand::Rng;

use crate::domain::{BoundingBox, Cut, ensure_dim, ensure_finite};
use crate::error::{RcfError, RcfResult};
use crate::tree::node::{NodeRef, NodeView, NodeViewMut};
use crate::tree::node_store::NodeStore;
use crate::visitor::Visitor;

/// Borrow points by index. Implemented by the forest layer and by
/// `Vec<[f64; D]>` for in-tree tests.
///
/// `D` matches the tree's compile-time dimensionality so the returned
/// reference is a fixed-size array rather than a slice - callers can
/// always pass it to [`BoundingBox::from_point`] without paying for a
/// runtime length check.
///
/// # Examples
///
/// ```
/// use anomstream_core::tree::PointAccessor;
///
/// let v: Vec<[f64; 2]> = vec![[1.0, 2.0]];
/// let p: &[f64; 2] = <Vec<[f64; 2]> as PointAccessor<2>>::point(&v, 0).unwrap();
/// assert_eq!(p, &[1.0, 2.0]);
/// ```
pub trait PointAccessor<const D: usize> {
    /// Borrow the point stored at `idx`, or return `None` when it
    /// does not exist.
    fn point(&self, idx: usize) -> Option<&[f64; D]>;
}

impl<const D: usize> PointAccessor<D> for Vec<[f64; D]> {
    fn point(&self, idx: usize) -> Option<&[f64; D]> {
        self.get(idx)
    }
}

impl<const D: usize> PointAccessor<D> for [[f64; D]] {
    fn point(&self, idx: usize) -> Option<&[f64; D]> {
        self.get(idx)
    }
}

/// Incrementally-maintained random cut tree over up to `capacity`
/// distinct `D`-dimensional points.
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use anomstream_core::RandomCutTree;
///
/// let mut tree = RandomCutTree::<2>::new(8).unwrap();
/// let p = [1.0_f64, 2.0];
/// let points = vec![p];
/// let mut rng = ChaCha8Rng::seed_from_u64(42);
/// tree.add(0, &p, &points, &mut rng).unwrap();
/// assert!(tree.root().unwrap().is_leaf());
/// ```
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomCutTree<const D: usize> {
    /// Root reference; `None` when the tree holds no live leaves.
    root: Option<NodeRef>,
    /// Backing storage for all live nodes.
    store: NodeStore<D>,
    /// Reverse index from `point_idx` to its leaf `NodeRef`, for `O(1)` deletions.
    /// Backed by a sparse `Vec<Option<NodeRef>>` indexed by `point_idx` -
    /// the forest's `PointStore` reuses freed slots so the indices
    /// stay dense in steady state. Maintained alongside
    /// `distinct_count` so `distinct_point_count` stays `O(1)`.
    leaf_index: Vec<Option<NodeRef>>,
    /// Cached count of `Some` entries in `leaf_index`.
    distinct_count: usize,
}

impl<const D: usize> RandomCutTree<D> {
    /// Build an empty tree with room for `capacity` distinct points.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::InvalidConfig`] when `D == 0`, `capacity ==
    /// 0`, or `capacity` exceeds the store limit.
    pub fn new(capacity: u32) -> RcfResult<Self> {
        if D == 0 {
            return Err(RcfError::InvalidConfig(
                "RandomCutTree dimension must be > 0".into(),
            ));
        }
        Ok(Self {
            root: None,
            store: NodeStore::<D>::new(capacity)?,
            leaf_index: Vec::new(),
            distinct_count: 0,
        })
    }

    /// Insert (or overwrite) `leaf_index[idx] = Some(node)`,
    /// updating [`distinct_count`](Self::distinct_point_count). Grows
    /// the backing `Vec` on demand.
    #[inline]
    fn leaf_index_set(&mut self, idx: usize, node: NodeRef) {
        if idx >= self.leaf_index.len() {
            self.leaf_index.resize(idx + 1, None);
        }
        if self.leaf_index[idx].is_none() {
            self.distinct_count += 1;
        }
        self.leaf_index[idx] = Some(node);
    }

    /// Clear `leaf_index[idx]` if present, decrementing
    /// [`distinct_count`](Self::distinct_point_count). No-op when
    /// `idx` is out of range or already `None`.
    #[inline]
    fn leaf_index_clear(&mut self, idx: usize) {
        if let Some(slot) = self.leaf_index.get_mut(idx)
            && slot.is_some()
        {
            *slot = None;
            self.distinct_count -= 1;
        }
    }

    /// `Some(node_ref)` when `point_idx` is currently mapped.
    #[inline]
    #[must_use]
    fn leaf_index_get(&self, idx: usize) -> Option<NodeRef> {
        self.leaf_index.get(idx).copied().flatten()
    }

    /// Whether `point_idx` is currently mapped - `O(1)` `Vec` index.
    #[inline]
    #[must_use]
    fn leaf_index_contains(&self, idx: usize) -> bool {
        matches!(self.leaf_index.get(idx), Some(Some(_)))
    }

    /// Root node reference, or `None` when the tree is empty.
    #[must_use]
    pub fn root(&self) -> Option<NodeRef> {
        self.root
    }

    /// Configured dimensionality (compile-time `D`).
    #[must_use]
    pub const fn dimension(&self) -> usize {
        D
    }

    /// Number of distinct points currently stored (each leaf counts
    /// once regardless of its mass).
    #[must_use]
    #[inline]
    pub fn distinct_point_count(&self) -> usize {
        self.distinct_count
    }

    /// Borrow the underlying node store. Used by tests and
    /// persistence.
    #[must_use]
    pub fn store(&self) -> &NodeStore<D> {
        &self.store
    }

    /// Whether the tree currently stores `point_idx`.
    #[must_use]
    #[inline]
    pub fn contains(&self, point_idx: usize) -> bool {
        self.leaf_index_contains(point_idx)
    }

    /// `NodeRef` of the leaf currently mapped to `point_idx`, or
    /// `None` when the reservoir has evicted it (or never admitted
    /// it). Exposed so forest-level scoring paths that need to walk
    /// the leaf's ancestor chain (e.g. `codisp`-style probe scoring)
    /// can locate the leaf without re-traversing from the root.
    #[must_use]
    #[inline]
    pub fn leaf_of(&self, point_idx: usize) -> Option<NodeRef> {
        self.leaf_index_get(point_idx)
    }

    /// Maximum depth from the root to any leaf, or `None` when the
    /// tree is empty. Used by tests and diagnostics to verify the
    /// expected `O(log n)` depth bound under uniform-random inserts.
    #[must_use]
    pub fn max_depth(&self) -> Option<usize> {
        let root = self.root?;
        Some(self.subtree_depth(root, 0).unwrap_or(0))
    }

    /// Recursive helper for [`max_depth`](Self::max_depth).
    fn subtree_depth(&self, n: NodeRef, depth: usize) -> RcfResult<usize> {
        match self.store.view(n)? {
            NodeView::Leaf(_) => Ok(depth),
            NodeView::Internal(i) => {
                let l = self.subtree_depth(i.left, depth + 1)?;
                let r = self.subtree_depth(i.right, depth + 1)?;
                Ok(l.max(r))
            }
        }
    }

    /// Insert `point` (registered under `point_idx` in the caller's
    /// point store) into the tree.
    ///
    /// When an identical point is already present, the existing leaf's
    /// mass is incremented and `point_idx` is mapped to that same
    /// leaf - duplicate-point handling per Guha 2016.
    ///
    /// # Errors
    ///
    /// - [`RcfError::DimensionMismatch`] when `point.len() != self.dimension()`.
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite component.
    /// - [`RcfError::InvalidConfig`] when `point_idx` is already present
    ///   or does not fit in 32 bits.
    /// - [`RcfError::InvalidConfig`] when the underlying store runs out
    ///   of internal or leaf slots, or when the tree already holds
    ///   `u32::MAX` points.
    pub fn add<R, P>(
        &mut self,
        point_idx: usize,
        point: &[f64],
        points: &P,
        rng: &mut R,
    ) -> RcfResult<()>
    where
        R: Rng + ?Sized,
        P: PointAccessor<D> + ?Sized,
    {
        ensure_dim(point, D)?;
        ensure_finite(point)?;
        if self.leaf_index_contains(point_idx) {
            return Err(RcfError::InvalidConfig(
                format!("RandomCutTree::add: point_idx {point_idx} already present").into(),
            ));
        }

        // Refused before anything is touched, so a failed insert
        // leaves the tree as it was.
        if u32::try_from(point_idx).is_err() {
            return Err(RcfError::InvalidConfig(
                format!("RandomCutTree::add: point_idx {point_idx} exceeds u32::MAX").into(),
            ));
        }

        let Some(root) = self.root else {
            let leaf = self.store.add_leaf(point_idx, None, 1)?;
            self.leaf_index_set(point_idx, leaf);
            self.root = Some(leaf);
            return Ok(());
        };
        if self.store.view(root)?.mass() >= u64::from(u32::MAX) {
            return Err(RcfError::InvalidConfig(
                "RandomCutTree::add: the tree already holds u32::MAX points".into(),
            ));
        }

        self.insert_at(root, point_idx, point, points, rng)
    }

    /// Insertion below `start`: one loop down the stored cuts until a
    /// sampled cut isolates the point (a new internal node is spliced
    /// in at that position) or the point coincides with a leaf (its
    /// mass is bumped). Both exits walk the ancestors themselves, so
    /// nothing is left to do on the way back up and the descent needs
    /// no call stack.
    // `drop(n_bbox)` releases the borrow of `self.store` held by the
    // `Cow<BoundingBox<D>>` before we call `&mut self` helpers below.
    // With `[f64; D]` storage `Cow<BoundingBox<D>>` no longer
    // implements `Drop` directly, so clippy flags the explicit drops
    // as redundant - they are not, they terminate the borrow.
    #[allow(clippy::drop_non_drop)]
    fn insert_at<R, P>(
        &mut self,
        start: NodeRef,
        point_idx: usize,
        point: &[f64],
        points: &P,
        rng: &mut R,
    ) -> RcfResult<()>
    where
        R: Rng + ?Sized,
        P: PointAccessor<D> + ?Sized,
    {
        let mut n = start;
        loop {
            // One fetch per level: the box to sample over and, for an
            // internal node, the child its cut sends the point to.
            let (n_bbox, next) = if n.is_leaf() {
                (Cow::Owned(self.leaf_bbox(n, points)?), None)
            } else {
                let (data, bbox) = self.store.internal_with_bbox(n)?;
                (Cow::Borrowed(bbox), Some(data.child_towards(point)))
            };

            // Sample over the *virtual* augmented bbox - no allocation
            // unless we end up materialising the cached bbox for the
            // splice path below.
            let range_sum = n_bbox.augmented_range_sum(point);
            if range_sum <= 0.0 {
                // Coincident with an existing leaf - bump its mass.
                drop(n_bbox);
                return self.absorb_duplicate(n, point_idx);
            }

            let cut = n_bbox.augmented_random_cut_with_total(point, range_sum, rng)?;
            if isolates_point(&cut, point, &n_bbox) {
                // Materialise the augmented bbox once - it becomes the
                // cached bbox of the new internal node we are about to
                // splice in (so the allocation is unavoidable here).
                let mut augmented: BoundingBox<D> = (*n_bbox).clone();
                drop(n_bbox);
                augmented.extend(point)?;
                return self.splice_new_internal(n, point_idx, point, cut, augmented);
            }
            drop(n_bbox);

            // The cut did not isolate: follow the cut this node
            // already carries.
            let Some(child) = next else {
                // A cut over a non-degenerate augmented bbox always
                // isolates one of two distinct points in the default
                // `f64` representation, so reaching a leaf here is a bug.
                #[cfg(not(feature = "packed-cut"))]
                return Err(RcfError::InvalidConfig(
                    "RandomCutTree::insert_at: leaf reached without isolation".into(),
                ));
                // Under `packed-cut` two `f64`-distinct points can be
                // closer than an `f32` ULP on every dimension, so no
                // `f32` cut can separate them. They are coincident at the
                // stored resolution - absorb the new point as a duplicate.
                #[cfg(feature = "packed-cut")]
                return self.absorb_duplicate(n, point_idx);
            };
            n = child;
        }
    }

    /// Absorb a duplicate point into an existing leaf and propagate
    /// the mass increment up to the root.
    fn absorb_duplicate(&mut self, n: NodeRef, point_idx: usize) -> RcfResult<()> {
        if !n.is_leaf() {
            return Err(RcfError::InvalidConfig(
                "RandomCutTree::absorb_duplicate called on internal node".into(),
            ));
        }
        self.shift_masses_to_root(n, MassShift::Gain)?;
        self.leaf_index_set(point_idx, n);
        Ok(())
    }

    /// Add one point to, or take one from, the mass of `start` and of
    /// every ancestor, one fetch per level.
    fn shift_masses_to_root(&mut self, start: NodeRef, shift: MassShift) -> RcfResult<()> {
        let mut cur = Some(start);
        while let Some(node) = cur {
            cur = match self.store.view_mut(node)? {
                NodeViewMut::Internal(i) => {
                    i.mass = shift.apply(i.mass)?;
                    i.parent()
                }
                NodeViewMut::Leaf(l) => {
                    l.mass = shift.apply(l.mass)?;
                    l.parent()
                }
            };
        }
        Ok(())
    }

    /// Splice a new internal node at the position currently held by
    /// `n`, using `cut` as the partition over `bbox`.
    fn splice_new_internal(
        &mut self,
        n: NodeRef,
        point_idx: usize,
        point: &[f64],
        cut: Cut,
        bbox: BoundingBox<D>,
    ) -> RcfResult<()> {
        let new_leaf = self.store.add_leaf(point_idx, None, 1)?;
        self.leaf_index_set(point_idx, new_leaf);

        let n_view = self.store.view(n)?;
        let parent_of_n = n_view.parent();
        let new_mass = n_view.mass() + 1;

        let (left, right) = if cut.left_of(point) {
            (new_leaf, n)
        } else {
            (n, new_leaf)
        };

        let new_internal =
            self.store
                .add_internal(cut, bbox, left, right, parent_of_n, new_mass)?;

        self.store.set_parent(new_leaf, Some(new_internal))?;
        self.store.set_parent(n, Some(new_internal))?;

        self.replace_in_parent(parent_of_n, n, new_internal)?;

        if let Some(parent) = parent_of_n {
            self.update_ancestors_after_insert(parent, point)?;
        }

        Ok(())
    }

    /// Update the parent's child pointer after `old` is replaced by
    /// `new`, or update `self.root` when there is no parent.
    fn replace_in_parent(
        &mut self,
        parent_opt: Option<NodeRef>,
        old: NodeRef,
        new: NodeRef,
    ) -> RcfResult<()> {
        let Some(parent) = parent_opt else {
            self.root = Some(new);
            return Ok(());
        };
        let data = self.store.internal_mut(parent)?;
        if data.left.raw() == old.raw() {
            data.left = new;
        } else if data.right.raw() == old.raw() {
            data.right = new;
        } else {
            return Err(RcfError::InvalidConfig(
                "RandomCutTree::replace_in_parent: orphan".into(),
            ));
        }
        Ok(())
    }

    /// Walk from the internal node `start` up to the root, adding one
    /// to each mass and extending each cached bounding box by `point`
    /// in place. Mass and box sit in two arrays, fetched together
    /// once per level.
    fn update_ancestors_after_insert(&mut self, start: NodeRef, point: &[f64]) -> RcfResult<()> {
        let mut cur = Some(start);
        while let Some(node) = cur {
            let (data, bbox) = self.store.internal_with_bbox_mut(node)?;
            data.mass = MassShift::Gain.apply(data.mass)?;
            bbox.extend(point)?;
            cur = data.parent();
        }
        Ok(())
    }

    /// Remove the leaf currently mapped to `point_idx`. When the leaf
    /// has mass `> 1` (duplicate point), only the mass is decremented
    /// and the leaf is preserved.
    ///
    /// # Errors
    ///
    /// - [`RcfError::InvalidConfig`] when `point_idx` is not present.
    /// - [`RcfError::OutOfBounds`] when the underlying store cannot
    ///   look up a referenced point.
    pub fn delete<P>(&mut self, point_idx: usize, points: &P) -> RcfResult<()>
    where
        P: PointAccessor<D> + ?Sized,
    {
        self.delete_with_survivors(point_idx, points, core::iter::empty())
    }

    /// [`Self::delete`] with a hint for the duplicate-leaf case.
    ///
    /// A leaf of mass `> 1` resolves its coordinates through one of
    /// the copies it absorbed. When that copy is the one retracted,
    /// its slot in the point store may be freed and handed to an
    /// unrelated point, so the leaf moves to a surviving copy first.
    /// `survivors` lists indices still resident in this tree - the
    /// forest passes its sampler, a few hundred entries - and the
    /// reverse index is scanned only when none of them qualifies.
    pub(crate) fn delete_with_survivors<P, I>(
        &mut self,
        point_idx: usize,
        points: &P,
        survivors: I,
    ) -> RcfResult<()>
    where
        P: PointAccessor<D> + ?Sized,
        I: IntoIterator<Item = usize>,
    {
        let leaf = self.leaf_index_get(point_idx).ok_or_else(|| {
            RcfError::InvalidConfig(
                format!("RandomCutTree::delete: point_idx {point_idx} not present").into(),
            )
        })?;

        let leaf_data = *self.store.leaf(leaf)?;
        if leaf_data.mass > 1 {
            self.shift_masses_to_root(leaf, MassShift::Loss)?;
            // Drop this idx from the reverse index - the leaf still
            // represents the other copies of the point under their own
            // point_idx, but `point_idx` itself is gone.
            self.leaf_index_clear(point_idx);
            if leaf_data.point_index() == point_idx {
                let heir = survivors
                    .into_iter()
                    .find(|&i| i != point_idx && self.leaf_index_get(i) == Some(leaf))
                    .or_else(|| self.leaf_index.iter().position(|e| *e == Some(leaf)))
                    .ok_or_else(|| {
                        RcfError::InvalidConfig(
                            "RandomCutTree::delete: duplicate leaf has no surviving copy".into(),
                        )
                    })?;
                self.store.leaf_mut(leaf)?.point_idx = u32::try_from(heir).map_err(|_| {
                    RcfError::InvalidConfig(
                        format!("RandomCutTree::delete: point_idx {heir} exceeds u32::MAX").into(),
                    )
                })?;
            }
            return Ok(());
        }

        // mass == 1: remove the leaf entirely.
        let parent_of_leaf = leaf_data.parent();
        self.leaf_index_clear(point_idx);
        self.store.delete(leaf)?;

        let Some(parent) = parent_of_leaf else {
            self.root = None;
            return Ok(());
        };

        let parent_data = *self.store.internal(parent)?;
        let sibling = if parent_data.left.raw() == leaf.raw() {
            parent_data.right
        } else {
            parent_data.left
        };
        let grandparent = parent_data.parent();
        self.store.set_parent(sibling, grandparent)?;
        self.store.delete(parent)?;

        match grandparent {
            None => {
                self.root = Some(sibling);
            }
            Some(gp) => {
                self.replace_in_parent(Some(gp), parent, sibling)?;
                self.recompute_ancestors(gp, points)?;
            }
        }

        Ok(())
    }

    /// Walk from the internal node `start` up to the root, taking one
    /// from each mass and recomputing each bounding box from its
    /// (post-merge) children, until one of them is found unchanged.
    fn recompute_ancestors<P>(&mut self, start: NodeRef, points: &P) -> RcfResult<()>
    where
        P: PointAccessor<D> + ?Sized,
    {
        let mut cur = Some(start);
        // A box is the merge of its children's boxes, and above `start`
        // only one child per level changed. Once a level comes out
        // identical the removed point was interior to it, so every box
        // further up is unchanged too and only the masses are left.
        let mut boxes_settled = false;
        while let Some(node) = cur {
            let recomputed = if boxes_settled {
                None
            } else {
                Some(self.compute_internal_bbox(node, points)?)
            };
            let (data, bbox) = self.store.internal_with_bbox_mut(node)?;
            data.mass = MassShift::Loss.apply(data.mass)?;
            if let Some(new_bbox) = recomputed {
                if *bbox == new_bbox {
                    boxes_settled = true;
                } else {
                    *bbox = new_bbox;
                }
            }
            cur = data.parent();
        }
        Ok(())
    }

    /// Compute the bounding box of an internal node from its children.
    fn compute_internal_bbox<P>(&self, n: NodeRef, points: &P) -> RcfResult<BoundingBox<D>>
    where
        P: PointAccessor<D> + ?Sized,
    {
        let data = self.store.internal(n)?;
        let lb = self.bbox_of(data.left, points)?;
        let rb = self.bbox_of(data.right, points)?;
        Ok(lb.merged(&rb))
    }

    /// Borrow or build the bounding box of any node (internal: cached -
    /// borrowed via [`Cow::Borrowed`] to skip a copy; leaf: built on
    /// the fly from the point store entry as [`Cow::Owned`]).
    fn bbox_of<'a, P>(&'a self, n: NodeRef, points: &P) -> RcfResult<Cow<'a, BoundingBox<D>>>
    where
        P: PointAccessor<D> + ?Sized,
    {
        if n.is_leaf() {
            Ok(Cow::Owned(self.leaf_bbox(n, points)?))
        } else {
            Ok(Cow::Borrowed(self.store.internal_bbox(n)?))
        }
    }

    /// Degenerate bounding box of a leaf, built from the point it
    /// resolves through.
    fn leaf_bbox<P>(&self, n: NodeRef, points: &P) -> RcfResult<BoundingBox<D>>
    where
        P: PointAccessor<D> + ?Sized,
    {
        let idx = self.store.leaf(n)?.point_index();
        let p = points
            .point(idx)
            .ok_or(RcfError::OutOfBounds { index: idx, len: 0 })?;
        BoundingBox::<D>::from_point(p)
    }

    /// Non-mutating codisp estimate - walks from the root to a leaf
    /// following the stored cuts and accumulates the maximum per-depth ratio
    /// `sibling_mass / subtree_mass` across the descent path.
    ///
    /// Matches the shape of the mutating [`crate::RandomCutForest::score_codisp`]
    /// walk but **without** inserting the probe into the reservoir.
    /// The classical `codisp` promises a frozen baseline (AWS /
    /// rrcf); the mutating path's insert+delete cycle leaves
    /// reservoir points evicted permanently, eroding that baseline
    /// across long eval streams (observed on NAB `rogue_hold`:
    /// score drifts from 0.69 to 0.20 after ~5 k probes).
    ///
    /// This path preserves the frozen-baseline promise exactly,
    /// takes `&self` so it parallelises across trees, and costs
    /// `O(depth · D)` per call - typically cheaper than the
    /// mutating walk since there is no reservoir housekeeping.
    ///
    /// # Errors
    ///
    /// - [`RcfError::EmptyForest`] when the tree is empty.
    /// - [`RcfError::DimensionMismatch`] when `point.len() != D`.
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite
    ///   component.
    pub fn codisp_stateless(&self, point: &[f64]) -> RcfResult<f64> {
        ensure_dim(point, D)?;
        ensure_finite(point)?;
        let Some(root) = self.root else {
            return Err(RcfError::EmptyForest);
        };
        // The view of the child the walk moves to is the node of the
        // next level: it is fetched once and carried over.
        let mut cur = self.store.view(root)?;
        let mut max_disp = 0.0_f64;
        loop {
            let NodeView::Internal(i) = cur else {
                return Ok(max_disp);
            };
            let (next, sibling) = if i.cut.left_of(point) {
                (i.left, i.right)
            } else {
                (i.right, i.left)
            };
            let next_view = self.store.view(next)?;
            let next_mass = next_view.mass();
            let sibling_mass = self.store.view(sibling)?.mass();
            if next_mass > 0 {
                #[allow(clippy::cast_precision_loss)]
                let disp = sibling_mass as f64 / next_mass as f64;
                if disp > max_disp {
                    max_disp = disp;
                }
            }
            cur = next_view;
        }
    }

    /// Walk from the root to the leaf matching `point` along the
    /// stored cuts, dispatching callbacks to `visitor`. Returns the
    /// visitor's final output.
    ///
    /// A visitor that declares
    /// [`Visitor::skips_zero_probability_nodes`] is not called for
    /// the ancestors whose bounding box already holds `point`: the
    /// walk follows the cuts while the box holds the point, testing
    /// the box and evaluating nothing, and evaluates the cut
    /// probabilities only from the first box that does not hold it.
    /// Its output is bit for bit the one of the full walk.
    ///
    /// # Errors
    ///
    /// - [`RcfError::EmptyForest`] when the tree is empty.
    /// - [`RcfError::DimensionMismatch`] when `point.len() != self.dimension()`.
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite component.
    pub fn traverse<V: Visitor<D>, P: PointAccessor<D> + ?Sized>(
        &self,
        point: &[f64],
        points: &P,
        mut visitor: V,
    ) -> RcfResult<V::Output> {
        ensure_dim(point, D)?;
        ensure_finite(point)?;
        let Some(root) = self.root else {
            return Err(RcfError::EmptyForest);
        };
        if visitor.skips_zero_probability_nodes() {
            self.walk_below_enclosing_box(root, point, points, &mut visitor)?;
        } else {
            self.walk_every_node(root, point, points, &mut visitor)?;
        }
        Ok(visitor.result())
    }

    /// Top-down walk reporting every internal node of the path.
    fn walk_every_node<V: Visitor<D>, P: PointAccessor<D> + ?Sized>(
        &self,
        root: NodeRef,
        point: &[f64],
        points: &P,
        visitor: &mut V,
    ) -> RcfResult<()> {
        let mut node = root;
        let mut depth = 0_usize;
        while node.is_internal() {
            node = self.visit_internal(node, depth, point, visitor)?;
            depth += 1;
        }
        self.visit_leaf(node, depth, point, points, visitor)
    }

    /// Walk reporting only the internal nodes whose box does not hold
    /// `point`.
    ///
    /// Boxes are nested along a path, so "holds the point" is true
    /// from the root down to some depth and false below it. The walk
    /// descends by the cuts alone while the box holds the point, which
    /// costs one comparison pass per level and stops at the first
    /// dimension that sticks out, then evaluates the probabilities
    /// from there down to the leaf without testing a box again.
    fn walk_below_enclosing_box<V: Visitor<D>, P: PointAccessor<D> + ?Sized>(
        &self,
        root: NodeRef,
        point: &[f64],
        points: &P,
        visitor: &mut V,
    ) -> RcfResult<()> {
        let mut node = root;
        let mut depth = 0_usize;
        while node.is_internal() {
            let (data, bbox) = self.store.internal_with_bbox(node)?;
            if !bbox.contains(point) {
                break;
            }
            node = data.child_towards(point);
            depth += 1;
        }
        while node.is_internal() {
            node = self.visit_internal(node, depth, point, visitor)?;
            depth += 1;
        }
        self.visit_leaf(node, depth, point, points, visitor)
    }

    /// Report the internal node `node` to `visitor` and return the
    /// child the walk moves to.
    #[inline]
    fn visit_internal<V: Visitor<D>>(
        &self,
        node: NodeRef,
        depth: usize,
        point: &[f64],
        visitor: &mut V,
    ) -> RcfResult<NodeRef> {
        let (data, bbox) = self.store.internal_with_bbox(node)?;
        let mass = u64::from(data.mass);
        if visitor.needs_per_dim_prob() {
            let (prob, per_dim) = bbox.probability_of_cut(point)?;
            visitor.accept_internal(depth, mass, &data.cut, bbox, prob, &per_dim);
        } else {
            let prob = bbox.total_probability_of_cut(point)?;
            visitor.accept_internal(depth, mass, &data.cut, bbox, prob, &[]);
        }
        Ok(data.child_towards(point))
    }

    /// Report the leaf the walk ends on to `visitor`.
    #[inline]
    fn visit_leaf<V: Visitor<D>, P: PointAccessor<D> + ?Sized>(
        &self,
        leaf: NodeRef,
        depth: usize,
        point: &[f64],
        points: &P,
        visitor: &mut V,
    ) -> RcfResult<()> {
        let data = self.store.leaf(leaf)?;
        let idx = data.point_index();
        let held = points
            .point(idx)
            .ok_or(RcfError::OutOfBounds { index: idx, len: 0 })?;
        let matches = held.as_slice() == point;
        visitor.accept_leaf(depth, u64::from(data.mass), idx, held, matches);
        Ok(())
    }
}

/// One point entering or leaving the subtree of a node.
#[derive(Clone, Copy)]
enum MassShift {
    /// A point was inserted below the node.
    Gain,
    /// A point was removed from below the node.
    Loss,
}

impl MassShift {
    /// Mass after the shift. A mass that would leave the `u32` range
    /// means the tree invariants no longer hold, reported as a typed
    /// error.
    #[inline]
    fn apply(self, mass: u32) -> RcfResult<u32> {
        let shifted = match self {
            Self::Gain => mass.checked_add(1),
            Self::Loss => mass.checked_sub(1),
        };
        shifted
            .ok_or_else(|| RcfError::InvalidConfig("RandomCutTree: node mass out of range".into()))
    }
}

/// Whether `cut` strictly isolates `point` from `n_bbox` (i.e. `point`
/// ends up alone on one side of the hyperplane).
#[inline]
// `Cut` shrinks to 8 bytes under `packed-cut`, tripping the pass-by-ref
// size heuristic; the `&Cut` signature is shared with the default 16-byte
// build, so keep the reference and silence the lint only when packed.
#[cfg_attr(feature = "packed-cut", allow(clippy::trivially_copy_pass_by_ref))]
fn isolates_point<const D: usize>(cut: &Cut, point: &[f64], n_bbox: &BoundingBox<D>) -> bool {
    let d = cut.dim();
    let v = cut.value();
    let p_d = point[d];
    let n_min = n_bbox.min()[d];
    let n_max = n_bbox.max()[d];
    // Case 1: point alone on the left (`p_d <= v < n_min`).
    if p_d <= v && v < n_min {
        return true;
    }
    // Case 2: point alone on the right (`n_max <= v < p_d`).
    if n_max <= v && v < p_d {
        return true;
    }
    false
}

#[cfg(feature = "serde")]
/// Snapshot refusal naming the tree as the broken structure.
fn broken(msg: impl core::fmt::Display) -> RcfError {
    RcfError::DeserializationFailed(format!("RandomCutTree: {msg}"))
}

#[cfg(feature = "serde")]
impl<const D: usize> RandomCutTree<D> {
    /// Check a tree rebuilt from a snapshot before anything walks it.
    ///
    /// Beyond the arena shape ([`NodeStore::validate_layout`]), the
    /// walk from the root must reach every live node exactly once -
    /// a node reached twice is a cycle or a shared child, either of
    /// which turns a root-to-leaf descent into an endless loop - and
    /// each child must name its parent back. Masses must add up, the
    /// box of an internal node must enclose the box of each internal
    /// child (the traversal stops testing boxes on that nesting),
    /// cuts must name a real dimension and a finite value, and the
    /// reverse index must agree with the leaves: each leaf resolves
    /// through an index mapped to it, and its mass equals the number
    /// of indices mapped to it. `point_live` reports whether the
    /// point store still holds a slot.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::DeserializationFailed`] naming the first
    /// broken invariant.
    pub(crate) fn validate_restored(&self, point_live: &impl Fn(usize) -> bool) -> RcfResult<()> {
        self.store.validate_layout()?;
        let cap = self.store.capacity() as usize;
        let mut seen_internal = alloc::vec![false; cap];
        let mut seen_leaf = alloc::vec![false; cap];
        let mut reached_internal = 0_usize;
        let mut reached_leaf = 0_usize;
        let mut stack: Vec<NodeRef> = Vec::new();
        if let Some(root) = self.root {
            if self.store.view(root)?.parent().is_some() {
                return Err(broken("root names a parent"));
            }
            stack.push(root);
        }
        while let Some(n) = stack.pop() {
            let view = self.store.view(n)?;
            let seen = if n.is_leaf() {
                &mut seen_leaf
            } else {
                &mut seen_internal
            };
            if seen[n.index()] {
                return Err(broken(format!("node {:#x} reached twice", n.raw())));
            }
            seen[n.index()] = true;
            match view {
                NodeView::Leaf(l) => {
                    reached_leaf += 1;
                    if l.mass == 0 {
                        return Err(broken(format!("leaf {:#x} has zero mass", n.raw())));
                    }
                    let idx = l.point_index();
                    if !point_live(idx) || self.leaf_index_get(idx) != Some(n) {
                        return Err(broken(format!(
                            "leaf {:#x} resolves through point {idx} which is not mapped to it",
                            n.raw()
                        )));
                    }
                }
                NodeView::Internal(i) => {
                    reached_internal += 1;
                    let bbox = self.validated_internal_shape(n, i.cut)?;
                    let mut children_mass = 0_u64;
                    for child in [i.left, i.right] {
                        let cv = self.store.view(child)?;
                        if cv.parent() != Some(n) {
                            return Err(broken(format!(
                                "child {:#x} does not name {:#x} as its parent",
                                child.raw(),
                                n.raw()
                            )));
                        }
                        children_mass = children_mass
                            .checked_add(cv.mass())
                            .ok_or_else(|| broken("mass overflows u64"))?;
                        if child.is_internal() && !bbox.encloses(self.store.internal_bbox(child)?) {
                            return Err(broken(format!(
                                "internal {:#x} does not enclose the box of its child {:#x}",
                                n.raw(),
                                child.raw()
                            )));
                        }
                        stack.push(child);
                    }
                    if children_mass != u64::from(i.mass) {
                        return Err(broken(format!(
                            "internal {:#x} mass {} != children mass {children_mass}",
                            n.raw(),
                            i.mass
                        )));
                    }
                }
            }
        }
        if reached_internal != self.store.live_internal_count()
            || reached_leaf != self.store.live_leaf_count()
        {
            return Err(broken(format!(
                "root reaches {reached_internal} internal and {reached_leaf} leaf node(s), \
                 the arenas hold {} and {}",
                self.store.live_internal_count(),
                self.store.live_leaf_count()
            )));
        }
        self.validate_reverse_index(&seen_leaf, point_live)
    }

    /// Checks one restored internal node on its own: a finite cut over
    /// a real dimension and a finite, ordered bounding box. Returns the
    /// box for the checks that compare it with the children.
    fn validated_internal_shape(&self, n: NodeRef, cut: Cut) -> RcfResult<&BoundingBox<D>> {
        if cut.dim() >= D || !cut.value().is_finite() {
            return Err(broken(format!(
                "internal {:#x} cut ({}, {}) is not a finite cut over {D} dimension(s)",
                n.raw(),
                cut.dim(),
                cut.value()
            )));
        }
        let bbox = self.store.internal_bbox(n)?;
        let ordered = bbox
            .min()
            .iter()
            .zip(bbox.max())
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi);
        if !ordered {
            return Err(broken(format!(
                "internal {:#x} carries a non-finite or inverted bounding box",
                n.raw()
            )));
        }
        Ok(bbox)
    }

    /// Second half of [`Self::validate_restored`]: the reverse index
    /// maps only live points to leaves the walk reached, its size is
    /// `distinct_count`, and each leaf's mass is the number of points
    /// mapped to it.
    fn validate_reverse_index(
        &self,
        seen_leaf: &[bool],
        point_live: &impl Fn(usize) -> bool,
    ) -> RcfResult<()> {
        let cap = seen_leaf.len();
        let mut mapped = alloc::vec![0_u64; cap];
        let mut distinct = 0_usize;
        for (idx, entry) in self.leaf_index.iter().enumerate() {
            let Some(n) = *entry else { continue };
            distinct += 1;
            if !n.is_leaf() || n.index() >= cap || !seen_leaf[n.index()] || !point_live(idx) {
                return Err(broken(format!(
                    "reverse index maps point {idx} to {:#x}, not a live leaf over a live point",
                    n.raw()
                )));
            }
            mapped[n.index()] += 1;
        }
        if distinct != self.distinct_count {
            return Err(broken(format!(
                "reverse index holds {distinct} point(s), distinct_count says {}",
                self.distinct_count
            )));
        }
        for (i, slot) in seen_leaf.iter().enumerate() {
            if *slot {
                let mass = u64::from(
                    self.store
                        .leaf(NodeRef::leaf(u32::try_from(i).unwrap_or(0)))?
                        .mass,
                );
                if mass != mapped[i] {
                    return Err(broken(format!(
                        "leaf {i} has mass {mass} but {} point(s) map to it",
                        mapped[i]
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Tests assert exact equality on bounding-box bounds.
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use crate::visitor::{
        AttributionVisitor, ScalarScoreVisitor, ScoreAttributionVisitor, Visitor,
    };

    /// Visitor that records the path it observed. Generic over `D` so
    /// the trait impl matches every test tree dimensionality.
    struct PathRecorder {
        depths: Vec<usize>,
        leaf_idx: Option<usize>,
    }
    impl PathRecorder {
        fn new() -> Self {
            Self {
                depths: Vec::new(),
                leaf_idx: None,
            }
        }
    }
    impl<const D: usize> Visitor<D> for PathRecorder {
        type Output = (Vec<usize>, Option<usize>);
        fn accept_internal(
            &mut self,
            depth: usize,
            _mass: u64,
            _cut: &Cut,
            _bbox: &BoundingBox<D>,
            _prob: f64,
            _per_dim: &[f64],
        ) {
            self.depths.push(depth);
        }
        fn accept_leaf(
            &mut self,
            depth: usize,
            _mass: u64,
            point_idx: usize,
            _leaf_point: &[f64; D],
            _matches: bool,
        ) {
            self.depths.push(depth);
            self.leaf_idx = Some(point_idx);
        }
        fn result(self) -> Self::Output {
            (self.depths, self.leaf_idx)
        }
    }

    fn fresh_rng(seed: u64) -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(seed)
    }

    #[test]
    fn new_rejects_zero_dimension() {
        assert!(matches!(
            RandomCutTree::<0>::new(8).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn new_rejects_zero_capacity() {
        assert!(matches!(
            RandomCutTree::<2>::new(0).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn empty_tree_root_is_none() {
        let t = RandomCutTree::<2>::new(8).unwrap();
        assert!(t.root().is_none());
        assert_eq!(t.distinct_point_count(), 0);
        assert_eq!(t.dimension(), 2);
    }

    #[test]
    fn add_first_point_creates_root_leaf() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let points: Vec<[f64; 2]> = vec![[1.0, 2.0]];
        let mut rng = fresh_rng(42);
        t.add(0, &points[0], &points, &mut rng).unwrap();
        let root = t.root().unwrap();
        assert!(root.is_leaf());
        assert_eq!(t.distinct_point_count(), 1);
    }

    #[test]
    fn add_two_points_creates_internal_root() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p0 = [0.0_f64, 0.0];
        let p1 = [1.0_f64, 1.0];
        let points = vec![p0, p1];
        let mut rng = fresh_rng(7);
        t.add(0, &p0, &points, &mut rng).unwrap();
        t.add(1, &p1, &points, &mut rng).unwrap();
        let root = t.root().unwrap();
        assert!(root.is_internal());
        assert_eq!(t.distinct_point_count(), 2);
        assert_eq!(t.store().view(root).unwrap().mass(), 2);
    }

    #[test]
    fn add_rejects_dimension_mismatch() {
        let mut t = RandomCutTree::<3>::new(8).unwrap();
        let points: Vec<[f64; 3]> = vec![];
        let mut rng = fresh_rng(1);
        assert!(matches!(
            t.add(0, &[1.0, 2.0], &points, &mut rng).unwrap_err(),
            RcfError::DimensionMismatch { .. }
        ));
    }

    #[test]
    fn add_rejects_non_finite() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let points: Vec<[f64; 2]> = vec![];
        let mut rng = fresh_rng(1);
        assert!(matches!(
            t.add(0, &[1.0, f64::NAN], &points, &mut rng).unwrap_err(),
            RcfError::NaNValue
        ));
    }

    #[test]
    fn add_rejects_duplicate_point_idx() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p = [0.0_f64, 0.0];
        let points = vec![p];
        let mut rng = fresh_rng(1);
        t.add(0, &p, &points, &mut rng).unwrap();
        assert!(matches!(
            t.add(0, &p, &points, &mut rng).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn duplicate_coordinate_increments_leaf_mass() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p = [3.0_f64, 4.0];
        let mut points = vec![p];
        let mut rng = fresh_rng(1);
        t.add(0, &p, &points, &mut rng).unwrap();
        points.push(p);
        t.add(1, &p, &points, &mut rng).unwrap();
        let root = t.root().unwrap();
        assert!(root.is_leaf(), "single-point tree stays a leaf");
        assert_eq!(t.store().view(root).unwrap().mass(), 2);
        assert_eq!(t.distinct_point_count(), 2);
    }

    #[test]
    fn add_many_distinct_points_keeps_mass_invariant() {
        let mut t = RandomCutTree::<4>::new(64).unwrap();
        let mut rng = fresh_rng(99);
        let mut points: Vec<[f64; 4]> = Vec::new();
        for i in 0_u32..32 {
            let f = f64::from(i);
            let p = [f, f * 2.0, f * 0.5, -f];
            points.push(p);
            t.add(i as usize, &p, &points, &mut rng).unwrap();
        }
        let root = t.root().unwrap();
        assert!(root.is_internal());
        assert_eq!(t.store().view(root).unwrap().mass(), 32);
        assert_eq!(t.distinct_point_count(), 32);
    }

    #[test]
    fn delete_unknown_point_idx_is_err() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let points: Vec<[f64; 2]> = vec![];
        assert!(matches!(
            t.delete(99, &points).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn delete_root_leaf_clears_tree() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p = [1.0_f64, 2.0];
        let points = vec![p];
        let mut rng = fresh_rng(1);
        t.add(0, &p, &points, &mut rng).unwrap();
        t.delete(0, &points).unwrap();
        assert!(t.root().is_none());
        assert_eq!(t.distinct_point_count(), 0);
        assert_eq!(t.store().live_count(), 0);
    }

    #[test]
    fn delete_one_of_two_points_leaves_sibling_as_root() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p0 = [0.0_f64, 0.0];
        let p1 = [1.0_f64, 1.0];
        let points = vec![p0, p1];
        let mut rng = fresh_rng(7);
        t.add(0, &p0, &points, &mut rng).unwrap();
        t.add(1, &p1, &points, &mut rng).unwrap();
        t.delete(0, &points).unwrap();
        let root = t.root().unwrap();
        assert!(root.is_leaf());
        let leaf = t.store().leaf(root).unwrap();
        assert_eq!(leaf.point_idx, 1);
        assert_eq!(leaf.mass, 1);
        assert_eq!(t.store().live_count(), 1);
    }

    #[test]
    fn delete_duplicate_decrements_mass_only() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p = [1.0_f64, 1.0];
        let mut points = vec![p, p];
        let mut rng = fresh_rng(1);
        t.add(0, &p, &points, &mut rng).unwrap();
        t.add(1, &p, &points, &mut rng).unwrap();
        let root = t.root().unwrap();
        assert_eq!(t.store().view(root).unwrap().mass(), 2);
        t.delete(1, &points).unwrap();
        assert_eq!(t.store().view(root).unwrap().mass(), 1);
        assert!(t.root().unwrap().is_leaf());
        assert!(!t.contains(1));
        assert!(t.contains(0));
        assert_eq!(t.store().view(root).unwrap().mass(), 1);
        points.pop();
    }

    #[test]
    fn delete_duplicate_representative_moves_leaf_to_survivor() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p = [1.0_f64, 1.0];
        let points = vec![p, p];
        let mut rng = fresh_rng(1);
        t.add(0, &p, &points, &mut rng).unwrap();
        t.add(1, &p, &points, &mut rng).unwrap();
        let root = t.root().unwrap();
        assert_eq!(t.store().leaf(root).unwrap().point_idx, 0);
        // No survivor hint: the reverse-index scan finds copy 1.
        t.delete(0, &points).unwrap();
        assert_eq!(t.store().leaf(root).unwrap().point_idx, 1);
        assert!(t.contains(1));
        assert!(!t.contains(0));
    }

    #[test]
    fn delete_then_re_add_keeps_capacity_bounded() {
        let mut t = RandomCutTree::<2>::new(4).unwrap();
        let mut rng = fresh_rng(11);
        let mut points: Vec<[f64; 2]> = Vec::new();
        let mut live_idxs: Vec<usize> = Vec::new();
        for i in 0_u32..4 {
            let f = f64::from(i);
            let p = [f, f + 1.0];
            points.push(p);
            let idx = i as usize;
            t.add(idx, &p, &points, &mut rng).unwrap();
            live_idxs.push(idx);
        }
        for _ in 0..10 {
            let old = live_idxs.remove(0);
            t.delete(old, &points).unwrap();
            let new_idx = points.len();
            let p = points[old];
            points.push(p);
            t.add(new_idx, &p, &points, &mut rng).unwrap();
            live_idxs.push(new_idx);
        }
        assert_eq!(t.distinct_point_count(), 4);
    }

    #[test]
    fn traverse_empty_tree_is_err() {
        let t = RandomCutTree::<2>::new(4).unwrap();
        let v = PathRecorder::new();
        assert!(matches!(
            t.traverse(&[1.0, 2.0], &Vec::<[f64; 2]>::new(), v)
                .unwrap_err(),
            RcfError::EmptyForest
        ));
    }

    #[test]
    fn traverse_single_leaf_visits_only_leaf() {
        let mut t = RandomCutTree::<2>::new(4).unwrap();
        let p = [1.0_f64, 2.0];
        let points = vec![p];
        let mut rng = fresh_rng(0);
        t.add(0, &p, &points, &mut rng).unwrap();
        let v = PathRecorder::new();
        let (depths, leaf_idx) = t.traverse(&p, &points, v).unwrap();
        assert_eq!(depths, vec![0]);
        assert_eq!(leaf_idx, Some(0));
    }

    #[test]
    fn traverse_visits_in_root_to_leaf_order() {
        let mut t = RandomCutTree::<2>::new(8).unwrap();
        let p0 = [0.0_f64, 0.0];
        let p1 = [10.0_f64, 10.0];
        let points = vec![p0, p1];
        let mut rng = fresh_rng(123);
        t.add(0, &p0, &points, &mut rng).unwrap();
        t.add(1, &p1, &points, &mut rng).unwrap();
        let v = PathRecorder::new();
        let (depths, leaf_idx) = t.traverse(&p1, &points, v).unwrap();
        assert!(depths.array_windows::<2>().all(|[a, b]| a < b));
        assert!(leaf_idx == Some(0) || leaf_idx == Some(1));
    }

    #[test]
    fn traverse_rejects_dim_mismatch_and_nan() {
        let mut t = RandomCutTree::<2>::new(4).unwrap();
        let p = [1.0_f64, 2.0];
        let points = vec![p];
        let mut rng = fresh_rng(0);
        t.add(0, &p, &points, &mut rng).unwrap();
        assert!(matches!(
            t.traverse(&[1.0], &points, PathRecorder::new())
                .unwrap_err(),
            RcfError::DimensionMismatch { .. }
        ));
        assert!(matches!(
            t.traverse(&[f64::NAN, 0.0], &points, PathRecorder::new())
                .unwrap_err(),
            RcfError::NaNValue
        ));
    }

    /// Reference walk: forwards every callback and leaves
    /// `skips_zero_probability_nodes` at its default, so the tree
    /// reports every internal node from the root down, as a plain
    /// top-down traversal does.
    struct EveryNode<V>(V);
    impl<const D: usize, V: Visitor<D>> Visitor<D> for EveryNode<V> {
        type Output = V::Output;
        fn accept_internal(
            &mut self,
            depth: usize,
            mass: u64,
            cut: &Cut,
            bbox: &BoundingBox<D>,
            prob: f64,
            per_dim: &[f64],
        ) {
            self.0
                .accept_internal(depth, mass, cut, bbox, prob, per_dim);
        }
        fn accept_leaf(
            &mut self,
            depth: usize,
            mass: u64,
            point_idx: usize,
            leaf_point: &[f64; D],
            matches: bool,
        ) {
            self.0
                .accept_leaf(depth, mass, point_idx, leaf_point, matches);
        }
        fn result(self) -> Self::Output {
            self.0.result()
        }
        fn needs_per_dim_prob(&self) -> bool {
            self.0.needs_per_dim_prob()
        }
    }

    /// Records `(depth, probability bits)` of every internal callback
    /// and the depth of the leaf, with or without the skip.
    struct ProbRecorder {
        skip: bool,
        internals: Vec<(usize, u64)>,
        leaf_depth: Option<usize>,
    }
    impl ProbRecorder {
        fn new(skip: bool) -> Self {
            Self {
                skip,
                internals: Vec::new(),
                leaf_depth: None,
            }
        }
    }
    impl<const D: usize> Visitor<D> for ProbRecorder {
        type Output = (Vec<(usize, u64)>, Option<usize>);
        fn accept_internal(
            &mut self,
            depth: usize,
            _mass: u64,
            _cut: &Cut,
            _bbox: &BoundingBox<D>,
            prob: f64,
            _per_dim: &[f64],
        ) {
            self.internals.push((depth, prob.to_bits()));
        }
        fn accept_leaf(
            &mut self,
            depth: usize,
            _mass: u64,
            _point_idx: usize,
            _leaf_point: &[f64; D],
            _matches: bool,
        ) {
            self.leaf_depth = Some(depth);
        }
        fn result(self) -> Self::Output {
            (self.internals, self.leaf_depth)
        }
        fn skips_zero_probability_nodes(&self) -> bool {
            self.skip
        }
    }

    fn unit(rng: &mut ChaCha8Rng) -> f64 {
        <ChaCha8Rng as rand::RngExt>::random::<f64>(rng)
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Tree built from seeded points with repeated coordinates, then
    /// thinned by removals, with the points it resolves through.
    fn churned_tree<const D: usize>(seed: u64) -> (RandomCutTree<D>, Vec<[f64; D]>) {
        let mut rng = fresh_rng(seed);
        let mut points: Vec<[f64; D]> = Vec::new();
        for i in 0..300_usize {
            let p = if i % 7 == 6 {
                points[i / 2]
            } else {
                let mut p = [0.0_f64; D];
                for slot in &mut p {
                    *slot = unit(&mut rng) * 100.0;
                }
                p
            };
            points.push(p);
        }
        let mut t = RandomCutTree::<D>::new(512).unwrap();
        for (i, p) in points.iter().enumerate() {
            t.add(i, p, &points, &mut rng).unwrap();
        }
        for i in (1..300).step_by(3) {
            t.delete(i, &points).unwrap();
        }
        (t, points)
    }

    /// Stored points, removed points, points inside the root box,
    /// points outside it on one dimension, on every dimension, and
    /// far away.
    fn queries<const D: usize>(seed: u64, points: &[[f64; D]]) -> Vec<[f64; D]> {
        let mut rng = fresh_rng(seed ^ 0x5eed);
        let mut out: Vec<[f64; D]> = points.to_vec();
        for k in 0..200_usize {
            let mut q = [0.0_f64; D];
            for slot in &mut q {
                *slot = unit(&mut rng) * 100.0;
            }
            match k % 4 {
                0 => {}
                1 => q[k % D] = 100.0 + unit(&mut rng) * 50.0,
                2 => {
                    for slot in &mut q {
                        *slot = -*slot;
                    }
                }
                _ => q[k % D] = -1.0e9 * unit(&mut rng),
            }
            out.push(q);
        }
        out
    }

    /// Scores, attributions and the fused pair of the skipping walk
    /// against the walk that reports every node, bit for bit.
    fn assert_skip_matches_every_node<const D: usize>(
        t: &RandomCutTree<D>,
        points: &[[f64; D]],
        queries: &[[f64; D]],
    ) {
        let mass = t.store().view(t.root().unwrap()).unwrap().mass();
        for q in queries {
            let fast = t
                .traverse(q, points, ScalarScoreVisitor::new(mass))
                .unwrap();
            let full = t
                .traverse(q, points, EveryNode(ScalarScoreVisitor::new(mass)))
                .unwrap();
            assert_eq!(fast.into_inner().to_bits(), full.into_inner().to_bits());

            let fast = t
                .traverse(q, points, AttributionVisitor::new(q, mass).unwrap())
                .unwrap();
            let full = t
                .traverse(
                    q,
                    points,
                    EveryNode(AttributionVisitor::new(q, mass).unwrap()),
                )
                .unwrap();
            assert_eq!(bits(fast.high()), bits(full.high()));
            assert_eq!(bits(fast.low()), bits(full.low()));

            let (fast_score, fast_di) = t
                .traverse(q, points, ScoreAttributionVisitor::new(q, mass).unwrap())
                .unwrap();
            let (full_score, full_di) = t
                .traverse(
                    q,
                    points,
                    EveryNode(ScoreAttributionVisitor::new(q, mass).unwrap()),
                )
                .unwrap();
            assert_eq!(
                fast_score.into_inner().to_bits(),
                full_score.into_inner().to_bits()
            );
            assert_eq!(bits(fast_di.high()), bits(full_di.high()));
            assert_eq!(bits(fast_di.low()), bits(full_di.low()));
        }
    }

    #[test]
    fn skipping_walk_is_bit_identical_to_the_full_walk() {
        for seed in [1_u64, 2, 3, 4, 5, 6] {
            // 1 and 3 dimensions run the scalar tail alone, 4 the
            // vector lane alone, 6 and 9 both.
            let (t, points) = churned_tree::<1>(seed);
            assert_skip_matches_every_node(&t, &points, &queries(seed, &points));
            let (t, points) = churned_tree::<3>(seed);
            assert_skip_matches_every_node(&t, &points, &queries(seed, &points));
            let (t, points) = churned_tree::<4>(seed);
            assert_skip_matches_every_node(&t, &points, &queries(seed, &points));
            let (t, points) = churned_tree::<6>(seed);
            assert_skip_matches_every_node(&t, &points, &queries(seed, &points));
            let (t, points) = churned_tree::<9>(seed);
            assert_skip_matches_every_node(&t, &points, &queries(seed, &points));
        }
    }

    #[test]
    fn skipped_nodes_are_the_zero_probability_head_of_the_path() {
        let (t, points) = churned_tree::<4>(11);
        let mut skipped = 0_usize;
        for q in queries(11, &points) {
            let (full, full_leaf) = t.traverse(&q, &points, ProbRecorder::new(false)).unwrap();
            let (kept, kept_leaf) = t.traverse(&q, &points, ProbRecorder::new(true)).unwrap();
            assert_eq!(full_leaf, kept_leaf);
            assert_eq!(full_leaf, Some(full.len()));
            let head = full.len() - kept.len();
            assert!(full[..head].iter().all(|&(_, prob)| prob == 0));
            assert_eq!(&full[head..], kept.as_slice());
            assert!(kept.first().is_none_or(|&(_, prob)| prob != 0));
            skipped += head;
        }
        assert!(skipped > 0);
    }

    #[test]
    fn skipping_walk_holds_on_a_long_chain() {
        // Points spaced by powers of two on both sides of zero: a
        // uniform cut over their range peels the largest ones off
        // first, so the tree is a long chain.
        let points: Vec<[f64; 1]> = (0..120_i32)
            .flat_map(|i| [[2.0_f64.powi(i)], [-(2.0_f64.powi(i))]])
            .collect();
        let mut rng = fresh_rng(99);
        let mut t = RandomCutTree::<1>::new(512).unwrap();
        for (i, p) in points.iter().enumerate() {
            t.add(i, p, &points, &mut rng).unwrap();
        }
        assert!(t.max_depth().unwrap() > 64);
        let mut qs = points.clone();
        qs.extend([[0.0], [-3.0], [1.5], [3.0e150], [f64::MAX]]);
        assert_skip_matches_every_node(&t, &points, &qs);
    }

    #[test]
    fn add_refuses_a_point_index_past_32_bits() {
        let mut t = RandomCutTree::<2>::new(4).unwrap();
        let points: Vec<[f64; 2]> = vec![[1.0, 2.0]];
        let mut rng = fresh_rng(0);
        let Ok(too_big) = usize::try_from(u64::from(u32::MAX) + 1) else {
            return;
        };
        assert!(matches!(
            t.add(too_big, &points[0], &points, &mut rng).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert!(t.root().is_none());
    }

    #[test]
    fn deterministic_tree_under_fixed_seed() {
        fn build(seed: u64) -> RandomCutTree<3> {
            let mut t = RandomCutTree::<3>::new(64).unwrap();
            let mut rng = fresh_rng(seed);
            let mut points: Vec<[f64; 3]> = Vec::new();
            for i in 0_u32..16 {
                let f = f64::from(i);
                let p = [f, f * 2.0, f * 0.25 + 1.0];
                points.push(p);
                t.add(i as usize, &p, &points, &mut rng).unwrap();
            }
            t
        }
        let t1 = build(42);
        let t2 = build(42);
        assert_eq!(t1.store().live_count(), t2.store().live_count());
        assert_eq!(t1.distinct_point_count(), t2.distinct_point_count());
        assert_eq!(
            t1.store().live_internal_count(),
            t2.store().live_internal_count()
        );
        assert_eq!(t1.store().live_leaf_count(), t2.store().live_leaf_count());
    }

    #[test]
    fn isolates_point_above_separated() {
        let mut bbox = BoundingBox::<2>::from_point(&[0.0, 0.0]).unwrap();
        bbox.extend(&[1.0, 1.0]).unwrap();
        assert!(isolates_point(&Cut::new(0, 5.0), &[10.0, 0.5], &bbox));
        assert!(!isolates_point(&Cut::new(0, 0.5), &[10.0, 0.5], &bbox));
    }

    #[test]
    fn isolates_point_below_separated() {
        let mut bbox = BoundingBox::<2>::from_point(&[0.0, 0.0]).unwrap();
        bbox.extend(&[1.0, 1.0]).unwrap();
        assert!(isolates_point(&Cut::new(1, -2.0), &[0.5, -10.0], &bbox));
    }

    #[test]
    fn isolates_point_inside_never() {
        let mut bbox = BoundingBox::<2>::from_point(&[0.0, 0.0]).unwrap();
        bbox.extend(&[10.0, 10.0]).unwrap();
        assert!(!isolates_point(&Cut::new(0, 5.0), &[5.0, 5.0], &bbox));
    }

    // Property test: under uniform-random insertions, the tree depth
    // stays within `4 · ⌈log₂ N⌉ + 4` - the "expected `O(log n)`"
    // bound from Guha 2016 §2 with a generous constant to absorb
    // the natural variance of random cuts.
    proptest::proptest! {
        #![proptest_config(proptest::test_runner::Config { cases: 32, ..proptest::test_runner::Config::default() })]
        #[test]
        fn depth_bounded_under_uniform_inserts(seed in 0_u64..10_000) {
            const N: usize = 64;
            const D: usize = 4;
            #[allow(clippy::cast_possible_truncation)]
            let mut t = RandomCutTree::<D>::new(N as u32).unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut points: Vec<[f64; D]> = Vec::with_capacity(N);

            for i in 0..N {
                let mut p = [0.0_f64; D];
                for slot in &mut p {
                    *slot = <ChaCha8Rng as rand::RngExt>::random::<f64>(&mut rng) * 100.0;
                }
                points.push(p);
                t.add(i, &p, &points, &mut rng).unwrap();
            }

            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let log2_n = (N as f64).log2().ceil() as usize;
            let bound = 4 * log2_n + 4;
            let depth = t.max_depth().expect("non-empty tree");
            proptest::prop_assert!(
                depth <= bound,
                "depth = {} exceeds bound 4·⌈log₂ {}⌉ + 4 = {} (seed={})",
                depth, N, bound, seed,
            );
        }
    }
}
