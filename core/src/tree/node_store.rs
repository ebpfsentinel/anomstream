//! Flat-array node storage with `O(1)` allocation and deallocation.
//!
//! Internal nodes live in `internals[0..capacity)`, leaves live in
//! `leaves[0..capacity)`. Each arena owns its own free list (LIFO
//! stack of freed slot indices) so allocations reuse the most-recently
//! freed slot first - which keeps the live working set compact and
//! cache-friendly.
//!
//! An internal node is stored in two parallel arrays. `internals`
//! holds the hot record a descent reads at every level (cut,
//! children, parent, mass: 32 bytes), `boxes` holds the bounding
//! box (`16 * D` bytes), which only the cut-probability and
//! insertion steps load. A walk that merely follows the cuts
//! therefore touches two records per cache line instead of one
//! record spread over several lines.
//!
//! Bounding-box semantics: only internal nodes carry a cached
//! bounding box. Leaves know their point only through `point_idx`
//! into the [`crate::forest::PointStore`]; when a caller needs a
//! leaf bounding box it builds a degenerate one from the point
//! itself. This keeps leaf storage at 12 bytes (idx + parent +
//! mass) instead of duplicating per-leaf coordinate data.
//!
//! A slot that holds no node is marked in the record itself, so no
//! slot pays for an `Option` discriminant.

use alloc::format;
use alloc::vec::Vec;

use crate::domain::{BoundingBox, Cut};
use crate::error::{RcfError, RcfResult};
use crate::tree::node::{InternalData, LeafData, NodeRef, NodeView, NodeViewMut};

/// Flat-array storage for [`NodeRef`]-addressed nodes with `O(1)` allocation and
/// deallocation via per-arena free lists.
///
/// # Examples
///
/// ```
/// use anomstream_core::NodeStore;
///
/// let mut store = NodeStore::<2>::new(4).unwrap();
/// let leaf = store.add_leaf(0, None, 1).unwrap();
/// assert!(leaf.is_leaf());
/// assert_eq!(store.live_count(), 1);
/// ```
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeStore<const D: usize> {
    /// Hot internal-node records, one per slot. An unused slot
    /// carries the vacant marker.
    internals: Vec<InternalData>,
    /// Bounding boxes of the internal nodes, parallel to
    /// `internals`. The box of an unused slot is left as it was and
    /// never read.
    boxes: Vec<BoundingBox<D>>,
    /// Leaf records, one per slot. An unused slot carries the vacant
    /// marker.
    leaves: Vec<LeafData>,
    /// LIFO stack of free internal slot indices.
    internal_free: Vec<u32>,
    /// LIFO stack of free leaf slot indices.
    leaf_free: Vec<u32>,
    /// Per-arena capacity (each arena holds at most this many slots).
    capacity: u32,
}

impl<const D: usize> NodeStore<D> {
    /// Bytes one internal node occupies across the two parallel
    /// arrays: the hot record plus its bounding box.
    pub const INTERNAL_NODE_BYTES: usize =
        core::mem::size_of::<InternalData>() + core::mem::size_of::<BoundingBox<D>>();

    /// Bytes one leaf occupies in the leaf arena.
    pub const LEAF_NODE_BYTES: usize = core::mem::size_of::<LeafData>();

    /// Heap bytes held by a store of `capacity` slots per arena: the
    /// three node arrays and the two free lists, all sized once at
    /// construction and never grown. Computed from the real storage
    /// types, so it follows `D` and the `packed-cut` feature.
    #[must_use]
    pub const fn heap_bytes_for(capacity: usize) -> usize {
        let per_slot =
            Self::INTERNAL_NODE_BYTES + Self::LEAF_NODE_BYTES + 2 * core::mem::size_of::<u32>();
        capacity.saturating_mul(per_slot)
    }

    /// Heap bytes held by this store, see [`Self::heap_bytes_for`].
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        Self::heap_bytes_for(self.capacity as usize)
    }

    /// Build a store with `capacity` internal slots and `capacity`
    /// leaf slots, all initially free.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::InvalidConfig`] when `capacity == 0` or
    /// `capacity > NodeRef::MAX_INDEX`.
    pub fn new(capacity: u32) -> RcfResult<Self> {
        if capacity == 0 {
            return Err(RcfError::InvalidConfig(
                "NodeStore capacity must be > 0".into(),
            ));
        }
        if capacity > NodeRef::MAX_INDEX {
            return Err(RcfError::InvalidConfig(
                format!(
                    "NodeStore capacity {capacity} exceeds NodeRef::MAX_INDEX {}",
                    NodeRef::MAX_INDEX
                )
                .into(),
            ));
        }
        let cap = capacity as usize;
        let internals = alloc::vec![InternalData::vacant(); cap];
        let boxes = alloc::vec![BoundingBox::<D>::origin(); cap];
        let leaves = alloc::vec![LeafData::vacant(); cap];
        // Free list pre-populated in descending order so `pop()` hands
        // out index 0 first - keeps the live set front-loaded.
        let internal_free = (0..capacity).rev().collect();
        let leaf_free = (0..capacity).rev().collect();
        Ok(Self {
            internals,
            boxes,
            leaves,
            internal_free,
            leaf_free,
            capacity,
        })
    }

    /// Per-arena slot capacity.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Number of live nodes (internals + leaves).
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.live_internal_count() + self.live_leaf_count()
    }

    /// Number of live internal nodes.
    #[must_use]
    pub fn live_internal_count(&self) -> usize {
        self.capacity as usize - self.internal_free.len()
    }

    /// Number of live leaf nodes.
    #[must_use]
    pub fn live_leaf_count(&self) -> usize {
        self.capacity as usize - self.leaf_free.len()
    }

    /// Error naming a slot that is empty or past the arena.
    #[inline]
    fn missing(&self, idx: usize) -> RcfError {
        RcfError::OutOfBounds {
            index: idx,
            len: self.capacity as usize,
        }
    }

    /// Allocate an internal node.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::InvalidConfig`] when the internal arena is
    /// exhausted (every slot is live), when `parent` is a leaf
    /// reference, or when `mass` does not fit the 32-bit mass field.
    pub fn add_internal(
        &mut self,
        cut: Cut,
        bbox: BoundingBox<D>,
        left: NodeRef,
        right: NodeRef,
        parent: Option<NodeRef>,
        mass: u64,
    ) -> RcfResult<NodeRef> {
        let mass = narrow_mass(mass)?;
        ensure_internal_parent(parent)?;
        let idx = self
            .internal_free
            .pop()
            .ok_or_else(|| RcfError::InvalidConfig("NodeStore internal arena exhausted".into()))?;
        self.internals[idx as usize] = InternalData::new(cut, left, right, parent, mass);
        self.boxes[idx as usize] = bbox;
        Ok(NodeRef::internal(idx))
    }

    /// Allocate a leaf node.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::InvalidConfig`] when the leaf arena is
    /// exhausted (every slot is live), when `parent` is a leaf
    /// reference, or when `point_idx` or `mass` does not fit its
    /// 32-bit field.
    pub fn add_leaf(
        &mut self,
        point_idx: usize,
        parent: Option<NodeRef>,
        mass: u64,
    ) -> RcfResult<NodeRef> {
        let mass = narrow_mass(mass)?;
        let point_idx = narrow_point_idx(point_idx)?;
        ensure_internal_parent(parent)?;
        let idx = self
            .leaf_free
            .pop()
            .ok_or_else(|| RcfError::InvalidConfig("NodeStore leaf arena exhausted".into()))?;
        self.leaves[idx as usize] = LeafData::new(point_idx, parent, mass);
        Ok(NodeRef::leaf(idx))
    }

    /// Free a node back to its arena. The slot becomes available for
    /// the next allocation.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::OutOfBounds`] when the slot is empty
    /// (double-free) or `n.index() >= capacity()`.
    pub fn delete(&mut self, n: NodeRef) -> RcfResult<()> {
        let idx = n.index();
        // A live slot index is below `capacity`, itself a `u32`.
        let slot = u32::try_from(idx).map_err(|_| self.missing(idx))?;
        if n.is_leaf() {
            *self.leaf_mut(n)? = LeafData::vacant();
            self.leaf_free.push(slot);
        } else {
            *self.internal_mut(n)? = InternalData::vacant();
            self.internal_free.push(slot);
        }
        Ok(())
    }

    /// Zero-copy immutable view of a node. Pattern-match on the
    /// returned [`NodeView`] to branch on internal-vs-leaf without
    /// cloning the underlying record.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::OutOfBounds`] when the slot is empty or
    /// `n.index() >= capacity()`.
    #[inline]
    pub fn view(&self, n: NodeRef) -> RcfResult<NodeView<'_>> {
        let idx = n.index();
        if n.is_leaf() {
            match self.leaves.get(idx) {
                Some(l) if l.is_live() => Ok(NodeView::Leaf(l)),
                _ => Err(self.missing(idx)),
            }
        } else {
            match self.internals.get(idx) {
                Some(i) if i.is_live() => Ok(NodeView::Internal(i)),
                _ => Err(self.missing(idx)),
            }
        }
    }

    /// Zero-copy mutable view of a node - see [`Self::view`].
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::OutOfBounds`] when the slot is empty or
    /// `n.index() >= capacity()`.
    #[inline]
    pub fn view_mut(&mut self, n: NodeRef) -> RcfResult<NodeViewMut<'_>> {
        if n.is_leaf() {
            self.leaf_mut(n).map(NodeViewMut::Leaf)
        } else {
            self.internal_mut(n).map(NodeViewMut::Internal)
        }
    }

    /// Typed immutable accessor for an internal node. Prefer this
    /// when the caller already knows the node is internal -
    /// one-level shallower than going through [`Self::view`] + match.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the slot is empty or OOB.
    /// - [`RcfError::InvalidConfig`] when called on a leaf reference.
    #[inline]
    pub fn internal(&self, n: NodeRef) -> RcfResult<&InternalData> {
        if n.is_leaf() {
            return Err(RcfError::InvalidConfig(
                "NodeStore::internal: called on a leaf reference".into(),
            ));
        }
        let idx = n.index();
        match self.internals.get(idx) {
            Some(i) if i.is_live() => Ok(i),
            _ => Err(self.missing(idx)),
        }
    }

    /// Typed mutable accessor for an internal node - see
    /// [`Self::internal`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::internal`].
    #[inline]
    pub fn internal_mut(&mut self, n: NodeRef) -> RcfResult<&mut InternalData> {
        if n.is_leaf() {
            return Err(RcfError::InvalidConfig(
                "NodeStore::internal_mut: called on a leaf reference".into(),
            ));
        }
        let idx = n.index();
        let len = self.capacity as usize;
        match self.internals.get_mut(idx) {
            Some(i) if i.is_live() => Ok(i),
            _ => Err(RcfError::OutOfBounds { index: idx, len }),
        }
    }

    /// Hot record and bounding box of an internal node in one
    /// checked fetch, for the steps that read both.
    ///
    /// # Errors
    ///
    /// Same as [`Self::internal`].
    #[inline]
    pub fn internal_with_bbox(&self, n: NodeRef) -> RcfResult<(&InternalData, &BoundingBox<D>)> {
        let data = self.internal(n)?;
        let idx = n.index();
        let bbox = self.boxes.get(idx).ok_or_else(|| self.missing(idx))?;
        Ok((data, bbox))
    }

    /// Mutable counterpart of [`Self::internal_with_bbox`], for the
    /// ancestor updates that touch the mass and the box of a node
    /// together.
    ///
    /// # Errors
    ///
    /// Same as [`Self::internal`].
    #[inline]
    pub fn internal_with_bbox_mut(
        &mut self,
        n: NodeRef,
    ) -> RcfResult<(&mut InternalData, &mut BoundingBox<D>)> {
        if n.is_leaf() {
            return Err(RcfError::InvalidConfig(
                "NodeStore::internal_with_bbox_mut: called on a leaf reference".into(),
            ));
        }
        let idx = n.index();
        let len = self.capacity as usize;
        match (self.internals.get_mut(idx), self.boxes.get_mut(idx)) {
            (Some(data), Some(bbox)) if data.is_live() => Ok((data, bbox)),
            _ => Err(RcfError::OutOfBounds { index: idx, len }),
        }
    }

    /// Typed immutable accessor for a leaf node.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the slot is empty or OOB.
    /// - [`RcfError::InvalidConfig`] when called on an internal reference.
    #[inline]
    pub fn leaf(&self, n: NodeRef) -> RcfResult<&LeafData> {
        if !n.is_leaf() {
            return Err(RcfError::InvalidConfig(
                "NodeStore::leaf: called on an internal reference".into(),
            ));
        }
        let idx = n.index();
        match self.leaves.get(idx) {
            Some(l) if l.is_live() => Ok(l),
            _ => Err(self.missing(idx)),
        }
    }

    /// Typed mutable accessor for a leaf node - see [`Self::leaf`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::leaf`].
    #[inline]
    pub fn leaf_mut(&mut self, n: NodeRef) -> RcfResult<&mut LeafData> {
        if !n.is_leaf() {
            return Err(RcfError::InvalidConfig(
                "NodeStore::leaf_mut: called on an internal reference".into(),
            ));
        }
        let idx = n.index();
        let len = self.capacity as usize;
        match self.leaves.get_mut(idx) {
            Some(l) if l.is_live() => Ok(l),
            _ => Err(RcfError::OutOfBounds { index: idx, len }),
        }
    }

    /// Parent reference of a node (`None` for the root).
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::OutOfBounds`] when the node does not exist.
    #[inline]
    pub fn parent(&self, n: NodeRef) -> RcfResult<Option<NodeRef>> {
        Ok(self.view(n)?.parent())
    }

    /// Sibling of a node.
    ///
    /// Returns `None` when `n` is the root (no parent, hence no
    /// sibling).
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when `n` does not exist.
    /// - [`RcfError::InvalidConfig`] when the parent is a leaf
    ///   (impossible state - internal data structure invariant violated)
    ///   or when `n` is not registered as a child of its parent
    ///   (orphan).
    pub fn sibling(&self, n: NodeRef) -> RcfResult<Option<NodeRef>> {
        let Some(parent_ref) = self.parent(n)? else {
            return Ok(None);
        };
        let parent = self.internal(parent_ref)?;
        let n_raw = n.raw();
        if parent.left.raw() == n_raw {
            Ok(Some(parent.right))
        } else if parent.right.raw() == n_raw {
            Ok(Some(parent.left))
        } else {
            Err(RcfError::InvalidConfig(
                "NodeStore::sibling: child not registered with parent".into(),
            ))
        }
    }

    /// Cached bounding box of an *internal* node.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the node does not exist.
    /// - [`RcfError::InvalidConfig`] when called on a leaf - leaf
    ///   bounding boxes are degenerate single-point boxes; build them
    ///   from the underlying point store entry on the consumer side.
    #[inline]
    pub fn internal_bbox(&self, n: NodeRef) -> RcfResult<&BoundingBox<D>> {
        Ok(self.internal_with_bbox(n)?.1)
    }

    /// Set the parent of a node.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the node does not exist.
    /// - [`RcfError::InvalidConfig`] when `parent` is a leaf
    ///   reference: only an internal node has children.
    pub fn set_parent(&mut self, n: NodeRef, parent: Option<NodeRef>) -> RcfResult<()> {
        ensure_internal_parent(parent)?;
        match self.view_mut(n)? {
            NodeViewMut::Internal(i) => i.set_parent(parent),
            NodeViewMut::Leaf(l) => l.set_parent(parent),
        }
        Ok(())
    }

    /// Replace the mass of a node.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the node does not exist.
    /// - [`RcfError::InvalidConfig`] when `mass` does not fit the
    ///   32-bit mass field.
    pub fn set_mass(&mut self, n: NodeRef, mass: u64) -> RcfResult<()> {
        let mass = narrow_mass(mass)?;
        match self.view_mut(n)? {
            NodeViewMut::Internal(i) => {
                i.mass = mass;
            }
            NodeViewMut::Leaf(l) => {
                l.mass = mass;
            }
        }
        Ok(())
    }

    /// Replace the cached bounding box of an internal node.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the node does not exist.
    /// - [`RcfError::InvalidConfig`] when called on a leaf.
    pub fn set_internal_bbox(&mut self, n: NodeRef, bbox: BoundingBox<D>) -> RcfResult<()> {
        *self.internal_with_bbox_mut(n)?.1 = bbox;
        Ok(())
    }

    /// Replace the children of an internal node. Used by
    /// [`crate::RandomCutTree`] `delete` when merging a sibling
    /// into its grandparent's slot.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the node does not exist.
    /// - [`RcfError::InvalidConfig`] when called on a leaf.
    pub fn set_internal_children(
        &mut self,
        n: NodeRef,
        new_left: NodeRef,
        new_right: NodeRef,
    ) -> RcfResult<()> {
        let i = self.internal_mut(n)?;
        i.left = new_left;
        i.right = new_right;
        Ok(())
    }

    /// Replace the cut of an internal node. Used when a tree
    /// rearrangement preserves the slot but swaps in a new cut.
    ///
    /// # Errors
    ///
    /// - [`RcfError::OutOfBounds`] when the node does not exist.
    /// - [`RcfError::InvalidConfig`] when called on a leaf.
    pub fn set_internal_cut(&mut self, n: NodeRef, new_cut: Cut) -> RcfResult<()> {
        self.internal_mut(n)?.cut = new_cut;
        Ok(())
    }
}

/// Narrow a mass to its 32-bit field.
fn narrow_mass(mass: u64) -> RcfResult<u32> {
    u32::try_from(mass).map_err(|_| {
        RcfError::InvalidConfig(format!("NodeStore: mass {mass} exceeds u32::MAX").into())
    })
}

/// Narrow a point-store index to its 32-bit field.
fn narrow_point_idx(point_idx: usize) -> RcfResult<u32> {
    u32::try_from(point_idx).map_err(|_| {
        RcfError::InvalidConfig(format!("NodeStore: point_idx {point_idx} exceeds u32::MAX").into())
    })
}

/// Refuse a leaf reference as a parent: only internal nodes have
/// children, and the parent field relies on it.
fn ensure_internal_parent(parent: Option<NodeRef>) -> RcfResult<()> {
    if parent.is_some_and(NodeRef::is_leaf) {
        return Err(RcfError::InvalidConfig(
            "NodeStore: a leaf reference cannot be a parent".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "serde")]
impl<const D: usize> NodeStore<D> {
    /// Check the arena shape of a store rebuilt from a snapshot:
    /// the three node arrays hold exactly `capacity` slots, and each
    /// free list names every unused slot of its arena once and
    /// nothing else. Every indexed access in this module trusts that
    /// shape, so a payload breaking it would otherwise panic on
    /// first use.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::DeserializationFailed`] naming the first
    /// broken invariant.
    pub(crate) fn validate_layout(&self) -> RcfResult<()> {
        let cap = self.capacity as usize;
        if self.capacity == 0 || self.capacity > NodeRef::MAX_INDEX {
            return Err(RcfError::DeserializationFailed(format!(
                "NodeStore capacity {} outside 1..={}",
                self.capacity,
                NodeRef::MAX_INDEX
            )));
        }
        if self.internals.len() != cap || self.boxes.len() != cap || self.leaves.len() != cap {
            return Err(RcfError::DeserializationFailed(format!(
                "NodeStore arenas hold {} internal, {} box and {} leaf slot(s), capacity is {cap}",
                self.internals.len(),
                self.boxes.len(),
                self.leaves.len()
            )));
        }
        check_free_list(
            &self.internals,
            InternalData::is_live,
            &self.internal_free,
            "internal",
        )?;
        check_free_list(&self.leaves, LeafData::is_live, &self.leaf_free, "leaf")
    }
}

/// Assert `free` lists every unused slot of `slots` exactly once.
#[cfg(feature = "serde")]
fn check_free_list<T>(
    slots: &[T],
    is_live: impl Fn(&T) -> bool,
    free: &[u32],
    arena: &str,
) -> RcfResult<()> {
    let mut listed = alloc::vec![false; slots.len()];
    for &idx in free {
        let i = idx as usize;
        match slots.get(i) {
            Some(slot) if is_live(slot) => {
                return Err(RcfError::DeserializationFailed(format!(
                    "NodeStore {arena} free list names live slot {i}"
                )));
            }
            Some(_) if listed[i] => {
                return Err(RcfError::DeserializationFailed(format!(
                    "NodeStore {arena} free list names slot {i} twice"
                )));
            }
            Some(_) => listed[i] = true,
            None => {
                return Err(RcfError::DeserializationFailed(format!(
                    "NodeStore {arena} free list names slot {i} past capacity {}",
                    slots.len()
                )));
            }
        }
    }
    let empty = slots.iter().filter(|s| !is_live(s)).count();
    if empty != free.len() {
        return Err(RcfError::DeserializationFailed(format!(
            "NodeStore {arena} arena has {empty} empty slot(s) but its free list names {}",
            free.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Tests assert exact equality on integer-valued masses.
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Bytes the `packed-cut` feature takes off an internal record.
    #[cfg(not(feature = "packed-cut"))]
    const PACKED_SAVING: usize = 0;
    /// Bytes the `packed-cut` feature takes off an internal record.
    #[cfg(feature = "packed-cut")]
    const PACKED_SAVING: usize = 8;

    fn unit_bbox<const D: usize>() -> BoundingBox<D> {
        let mut b = BoundingBox::<D>::from_point(&vec![0.0; D]).unwrap();
        b.extend(&vec![1.0; D]).unwrap();
        b
    }

    #[test]
    fn new_rejects_zero_capacity() {
        assert!(matches!(
            NodeStore::<2>::new(0).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn new_rejects_capacity_above_max() {
        // u32::MAX is > MAX_INDEX (1 << 31).
        assert!(matches!(
            NodeStore::<2>::new(u32::MAX).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn new_starts_empty() {
        let s = NodeStore::<2>::new(8).unwrap();
        assert_eq!(s.capacity(), 8);
        assert_eq!(s.live_count(), 0);
        assert_eq!(s.live_internal_count(), 0);
        assert_eq!(s.live_leaf_count(), 0);
    }

    #[test]
    fn add_leaf_increments_live() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let l = s.add_leaf(7, None, 1).unwrap();
        assert!(l.is_leaf());
        assert_eq!(s.live_leaf_count(), 1);
        assert_eq!(s.live_internal_count(), 0);
    }

    #[test]
    fn add_internal_increments_live() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let cut = Cut::new(0, 0.5);
        let i = s
            .add_internal(cut, unit_bbox::<2>(), l1, l2, None, 2)
            .unwrap();
        assert!(i.is_internal());
        assert_eq!(s.live_internal_count(), 1);
        assert_eq!(s.live_leaf_count(), 2);
        assert_eq!(s.live_count(), 3);
    }

    #[test]
    fn add_leaf_capacity_exhausted() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        s.add_leaf(0, None, 1).unwrap();
        s.add_leaf(1, None, 1).unwrap();
        assert!(matches!(
            s.add_leaf(2, None, 1).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn add_internal_capacity_exhausted() {
        let mut s = NodeStore::<2>::new(1).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1);
        // capacity=1: only one leaf slot.
        assert!(matches!(l2.unwrap_err(), RcfError::InvalidConfig(_)));
        let i = s
            .add_internal(Cut::new(0, 0.0), unit_bbox::<2>(), l1, l1, None, 1)
            .unwrap();
        assert!(
            s.add_internal(Cut::new(0, 0.0), unit_bbox::<2>(), i, i, None, 1)
                .is_err()
        );
    }

    #[test]
    fn delete_frees_slot_for_reuse() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(7, None, 1).unwrap();
        let l_idx = l.index();
        s.delete(l).unwrap();
        assert_eq!(s.live_leaf_count(), 0);
        // Same slot reused on next allocation (LIFO).
        let l2 = s.add_leaf(99, None, 1).unwrap();
        assert_eq!(l2.index(), l_idx);
    }

    #[test]
    fn delete_oob_index_rejected() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let bogus = NodeRef::leaf(99);
        assert!(matches!(
            s.delete(bogus).unwrap_err(),
            RcfError::OutOfBounds { .. }
        ));
    }

    #[test]
    fn delete_double_free_rejected() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(0, None, 1).unwrap();
        s.delete(l).unwrap();
        assert!(matches!(
            s.delete(l).unwrap_err(),
            RcfError::OutOfBounds { .. }
        ));
    }

    #[test]
    fn leaf_returns_inserted_value() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(42, None, 1).unwrap();
        let data = s.leaf(l).unwrap();
        assert_eq!(data.point_idx, 42);
        assert_eq!(data.mass, 1);
    }

    #[test]
    fn leaf_mut_allows_inplace_update() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(1, None, 1).unwrap();
        s.leaf_mut(l).unwrap().mass = 5;
        assert_eq!(s.view(l).unwrap().mass(), 5);
    }

    #[test]
    fn view_oob_returns_err() {
        let s = NodeStore::<2>::new(2).unwrap();
        assert!(matches!(
            s.view(NodeRef::leaf(7)).unwrap_err(),
            RcfError::OutOfBounds { .. }
        ));
    }

    #[test]
    fn parent_and_sibling_lookup() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let i = s
            .add_internal(Cut::new(0, 0.5), unit_bbox::<2>(), l1, l2, None, 2)
            .unwrap();
        s.set_parent(l1, Some(i)).unwrap();
        s.set_parent(l2, Some(i)).unwrap();

        assert_eq!(s.parent(l1).unwrap(), Some(i));
        assert_eq!(s.parent(i).unwrap(), None);
        assert_eq!(s.sibling(l1).unwrap(), Some(l2));
        assert_eq!(s.sibling(l2).unwrap(), Some(l1));
        // Root has no sibling.
        assert_eq!(s.sibling(i).unwrap(), None);
    }

    #[test]
    fn sibling_orphan_detected() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let real_l = s.add_leaf(0, None, 1).unwrap();
        let fake_l = s.add_leaf(1, None, 1).unwrap();
        let other = s.add_leaf(2, None, 1).unwrap();
        let i = s
            .add_internal(Cut::new(0, 0.5), unit_bbox::<2>(), real_l, other, None, 2)
            .unwrap();
        // fake_l claims `i` as its parent without being one of its children.
        s.set_parent(fake_l, Some(i)).unwrap();
        assert!(matches!(
            s.sibling(fake_l).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn leaf_reference_refused_as_parent() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let leaf_parent = s.add_leaf(0, None, 1).unwrap();
        let child = s.add_leaf(1, None, 1).unwrap();
        assert!(matches!(
            s.set_parent(child, Some(leaf_parent)).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert!(matches!(
            s.add_leaf(2, Some(leaf_parent), 1).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert_eq!(s.parent(child).unwrap(), None);
        assert_eq!(s.live_leaf_count(), 2);
    }

    #[test]
    fn mass_and_point_idx_past_32_bits_are_refused() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let too_big = u64::from(u32::MAX) + 1;
        assert!(matches!(
            s.add_leaf(0, None, too_big).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        let l = s.add_leaf(0, None, 1).unwrap();
        assert!(matches!(
            s.set_mass(l, too_big).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert_eq!(s.view(l).unwrap().mass(), 1);
        assert_eq!(s.live_leaf_count(), 1);
    }

    #[test]
    fn deleted_internal_slot_is_reused_with_its_new_box() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let i = s
            .add_internal(Cut::new(0, 0.5), unit_bbox::<2>(), l1, l2, None, 2)
            .unwrap();
        s.delete(i).unwrap();
        assert!(s.internal(i).is_err());
        assert!(s.internal_bbox(i).is_err());
        let mut wide = BoundingBox::<2>::from_point(&[-1.0, -1.0]).unwrap();
        wide.extend(&[4.0, 4.0]).unwrap();
        let again = s
            .add_internal(Cut::new(1, 2.0), wide.clone(), l2, l1, None, 2)
            .unwrap();
        assert_eq!(again.index(), i.index());
        let (data, bbox) = s.internal_with_bbox(again).unwrap();
        assert_eq!(data.left, l2);
        assert_eq!(bbox, &wide);
    }

    #[test]
    fn heap_bytes_follow_the_storage_types() {
        let s = NodeStore::<16>::new(8).unwrap();
        let per_slot = core::mem::size_of::<InternalData>()
            + core::mem::size_of::<BoundingBox<16>>()
            + core::mem::size_of::<LeafData>()
            + 8;
        assert_eq!(s.heap_bytes(), 8 * per_slot);
        assert_eq!(
            NodeStore::<16>::INTERNAL_NODE_BYTES,
            32 + 256 - PACKED_SAVING
        );
    }

    #[test]
    fn internal_bbox_returns_cached_box() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let bbox = unit_bbox::<2>();
        let i = s
            .add_internal(Cut::new(0, 0.5), bbox.clone(), l1, l2, None, 2)
            .unwrap();
        assert_eq!(s.internal_bbox(i).unwrap(), &bbox);
    }

    #[test]
    fn internal_bbox_on_leaf_rejected() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(0, None, 1).unwrap();
        assert!(matches!(
            s.internal_bbox(l).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
    }

    #[test]
    fn set_mass_updates_leaf_and_internal() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(0, None, 1).unwrap();
        s.set_mass(l, 9).unwrap();
        assert_eq!(s.view(l).unwrap().mass(), 9);
    }

    #[test]
    fn set_internal_bbox_replaces_cached() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let i = s
            .add_internal(Cut::new(0, 0.5), unit_bbox::<2>(), l1, l2, None, 2)
            .unwrap();
        let mut new_bbox = BoundingBox::<2>::from_point(&[0.0, 0.0]).unwrap();
        new_bbox.extend(&[10.0, 10.0]).unwrap();
        s.set_internal_bbox(i, new_bbox.clone()).unwrap();
        assert_eq!(s.internal_bbox(i).unwrap(), &new_bbox);
    }

    #[test]
    fn set_internal_children_swaps_refs() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let l3 = s.add_leaf(2, None, 1).unwrap();
        let i = s
            .add_internal(Cut::new(0, 0.5), unit_bbox::<2>(), l1, l2, None, 2)
            .unwrap();
        s.set_internal_children(i, l1, l3).unwrap();
        let data = s.internal(i).unwrap();
        assert_eq!(data.left, l1);
        assert_eq!(data.right, l3);
    }

    #[test]
    fn set_internal_cut_replaces_cut() {
        let mut s = NodeStore::<2>::new(4).unwrap();
        let l1 = s.add_leaf(0, None, 1).unwrap();
        let l2 = s.add_leaf(1, None, 1).unwrap();
        let i = s
            .add_internal(Cut::new(0, 0.5), unit_bbox::<2>(), l1, l2, None, 2)
            .unwrap();
        s.set_internal_cut(i, Cut::new(1, 9.0)).unwrap();
        let data = s.internal(i).unwrap();
        assert_eq!(data.cut.dim(), 1);
        assert_eq!(data.cut.value(), 9.0);
    }

    #[test]
    fn setters_reject_oob_or_wrong_kind() {
        let mut s = NodeStore::<2>::new(2).unwrap();
        let l = s.add_leaf(0, None, 1).unwrap();
        assert!(matches!(
            s.set_internal_bbox(l, unit_bbox::<2>()).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert!(matches!(
            s.set_internal_children(l, l, l).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert!(matches!(
            s.set_internal_cut(l, Cut::new(0, 0.0)).unwrap_err(),
            RcfError::InvalidConfig(_)
        ));
        assert!(matches!(
            s.set_parent(NodeRef::leaf(99), None).unwrap_err(),
            RcfError::OutOfBounds { .. }
        ));
        assert!(matches!(
            s.set_mass(NodeRef::leaf(99), 1).unwrap_err(),
            RcfError::OutOfBounds { .. }
        ));
    }

    // Property test: random sequences of add/delete keep the
    // invariant `live_count = capacity − free_list.len()` and never
    // produce duplicate live indices.
    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]
        #[test]
        fn invariants_under_random_ops(ops in proptest::collection::vec(0u32..20, 0..200)) {
            const CAP: u32 = 16;
            let mut s = NodeStore::<2>::new(CAP).unwrap();
            let mut live_leaves: Vec<NodeRef> = Vec::new();
            let mut live_internals: Vec<NodeRef> = Vec::new();

            for op in ops {
                match op % 4 {
                    0 => {
                        if let Ok(r) = s.add_leaf(0, None, 1) {
                            // No duplicate live ref for the same slot.
                            prop_assert!(!live_leaves.iter().any(|x| x.raw() == r.raw()));
                            live_leaves.push(r);
                        }
                    }
                    1 => {
                        if live_leaves.len() >= 2 {
                            let l1 = live_leaves[live_leaves.len() - 1];
                            let l2 = live_leaves[live_leaves.len() - 2];
                            if let Ok(r) = s.add_internal(
                                Cut::new(0, 0.0), unit_bbox::<2>(), l1, l2, None, 2,
                            ) {
                                prop_assert!(!live_internals.iter().any(|x| x.raw() == r.raw()));
                                live_internals.push(r);
                            }
                        }
                    }
                    2 => {
                        if let Some(l) = live_leaves.pop() {
                            s.delete(l).unwrap();
                        }
                    }
                    _ => {
                        if let Some(i) = live_internals.pop() {
                            s.delete(i).unwrap();
                        }
                    }
                }
                prop_assert_eq!(s.live_leaf_count(), live_leaves.len());
                prop_assert_eq!(s.live_internal_count(), live_internals.len());
                prop_assert_eq!(s.live_count(), live_leaves.len() + live_internals.len());
            }
        }
    }
}
