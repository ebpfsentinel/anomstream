//! Tree node algebraic type and packed `NodeRef` reference.
//!
//! [`NodeRef`] packs an internal-vs-leaf discriminator and a slot
//! index into a single `u32`. The high bit (`1 << 31`) marks leaves;
//! the low 31 bits hold the slot index in the corresponding storage
//! arena owned by [`NodeStore`].
//!
//! [`NodeStore`]: crate::tree::NodeStore

use crate::domain::Cut;

/// Packed reference to a tree node.
///
/// The high bit discriminates internal (`0`) from leaf (`1`) so node
/// identity is a single 4-byte field - useful for cache-friendly
/// storage in [`NodeStore`].
///
/// [`NodeStore`]: crate::tree::NodeStore
///
/// # Examples
///
/// ```
/// use anomstream_core::ForestBuilder;
///
/// let forest = ForestBuilder::<2>::new()
///     .num_trees(50)
///     .sample_size(8)
///     .seed(1)
///     .build()
///     .unwrap();
/// for (tree, _, _) in forest.trees() {
///     assert!(tree.root().is_none()); // empty forest has no root yet
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeRef(u32);

impl NodeRef {
    /// Bit set on a leaf reference.
    pub(crate) const LEAF_BIT: u32 = 1 << 31;
    /// Mask covering the slot-index bits.
    pub(crate) const INDEX_MASK: u32 = !Self::LEAF_BIT;
    /// Largest representable slot index (`(1 << 31) − 1`).
    pub const MAX_INDEX: u32 = Self::INDEX_MASK;

    /// Build an internal reference from a slot index.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when `idx > MAX_INDEX`. Internal callers
    /// always size-check first via the store's capacity.
    #[must_use]
    pub(crate) fn internal(idx: u32) -> Self {
        debug_assert!(idx <= Self::MAX_INDEX, "internal index overflow");
        Self(idx)
    }

    /// Build a leaf reference from a slot index.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when `idx > MAX_INDEX`. Internal callers
    /// always size-check first via the store's capacity.
    #[must_use]
    pub(crate) fn leaf(idx: u32) -> Self {
        debug_assert!(idx <= Self::MAX_INDEX, "leaf index overflow");
        Self(idx | Self::LEAF_BIT)
    }

    /// Whether this reference points to a leaf.
    #[must_use]
    #[inline]
    pub fn is_leaf(self) -> bool {
        self.0 & Self::LEAF_BIT != 0
    }

    /// Whether this reference points to an internal node.
    #[must_use]
    #[inline]
    pub fn is_internal(self) -> bool {
        !self.is_leaf()
    }

    /// Slot index in the corresponding storage arena.
    #[must_use]
    #[inline]
    pub fn index(self) -> usize {
        (self.0 & Self::INDEX_MASK) as usize
    }

    /// Raw packed `u32` representation. Used by [`NodeStore`] for
    /// child-equality comparisons during sibling lookup.
    ///
    /// [`NodeStore`]: crate::tree::NodeStore
    #[must_use]
    #[inline]
    pub(crate) fn raw(self) -> u32 {
        self.0
    }
}

/// Packed slot header: the parent of a live node, or the marker of
/// an unused slot, in one `u32`.
///
/// A parent is always an internal node, so its reference never has
/// the leaf bit set. The two values at the top of the `u32` range
/// both carry that bit and are therefore free to mean "live, no
/// parent" and "slot unused". Folding the liveness flag in here is
/// what keeps a record free of an `Option` wrapper and its padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Link(u32);

impl Link {
    /// Live node without a parent (the root).
    const ROOT: Self = Self(u32::MAX);
    /// Slot holding no node.
    const VACANT: Self = Self(u32::MAX - 1);

    /// Encode an optional parent reference. The caller has checked
    /// that the parent is an internal reference.
    #[inline]
    fn from_parent(parent: Option<NodeRef>) -> Self {
        parent.map_or(Self::ROOT, |p| Self(p.raw()))
    }

    /// Decode the parent reference (`None` for the root and for an
    /// unused slot).
    #[inline]
    fn parent(self) -> Option<NodeRef> {
        if self == Self::ROOT || self == Self::VACANT {
            None
        } else {
            Some(NodeRef(self.0))
        }
    }
}

/// Hot internal-node record: everything a descent reads to pick the
/// next child, and nothing else. One entry per slot of the
/// [`crate::NodeStore`] internal arena, 32 bytes with the default
/// cut layout (24 under `packed-cut`), so two records share a cache
/// line. The bounding box lives in a parallel array of the store
/// ([`crate::NodeStore::internal_bbox`]) and is only loaded by the
/// steps that need it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InternalData {
    /// The hyperplane partitioning the subtree.
    pub cut: Cut,
    /// Left child (`point[cut.dim] <= cut.value`).
    pub left: NodeRef,
    /// Right child (`point[cut.dim] > cut.value`).
    pub right: NodeRef,
    /// Parent reference, or the unused-slot marker.
    #[cfg_attr(feature = "serde", serde(rename = "parent"))]
    link: Link,
    /// Number of points below this node, copies included. A tree
    /// holds at most `u32::MAX` of them: the forest caps a tree at
    /// [`crate::config::MAX_SAMPLE_SIZE`] points, and a tree driven
    /// directly gets a typed error past the bound.
    pub mass: u32,
}

impl InternalData {
    /// Build a live record.
    #[inline]
    pub(crate) fn new(
        cut: Cut,
        left: NodeRef,
        right: NodeRef,
        parent: Option<NodeRef>,
        mass: u32,
    ) -> Self {
        Self {
            cut,
            left,
            right,
            link: Link::from_parent(parent),
            mass,
        }
    }

    /// Content of an unused slot.
    #[inline]
    pub(crate) fn vacant() -> Self {
        Self {
            cut: Cut::new(0, 0.0),
            left: NodeRef(0),
            right: NodeRef(0),
            link: Link::VACANT,
            mass: 0,
        }
    }

    /// Whether the slot holds a node.
    #[inline]
    pub(crate) fn is_live(&self) -> bool {
        self.link != Link::VACANT
    }

    /// Parent reference (`None` only at the root).
    #[must_use]
    #[inline]
    pub fn parent(&self) -> Option<NodeRef> {
        self.link.parent()
    }

    /// Replace the parent reference.
    #[inline]
    pub(crate) fn set_parent(&mut self, parent: Option<NodeRef>) {
        self.link = Link::from_parent(parent);
    }

    /// The child a descent towards `point` follows.
    #[must_use]
    #[inline]
    pub fn child_towards(&self, point: &[f64]) -> NodeRef {
        if self.cut.left_of(point) {
            self.left
        } else {
            self.right
        }
    }
}

/// Leaf-node record: 12 bytes, one entry per slot of the
/// [`crate::NodeStore`] leaf arena. A leaf carries no bounding box
/// and no cut, it resolves its coordinates through `point_idx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LeafData {
    /// Index into the forest point store. Stored on 32 bits: the
    /// store refuses an index that does not fit with a typed error.
    pub point_idx: u32,
    /// Parent reference, or the unused-slot marker.
    #[cfg_attr(feature = "serde", serde(rename = "parent"))]
    link: Link,
    /// Number of stored copies of this point. Always `>= 1`.
    pub mass: u32,
}

impl LeafData {
    /// Build a live record.
    #[inline]
    pub(crate) fn new(point_idx: u32, parent: Option<NodeRef>, mass: u32) -> Self {
        Self {
            point_idx,
            link: Link::from_parent(parent),
            mass,
        }
    }

    /// Content of an unused slot.
    #[inline]
    pub(crate) fn vacant() -> Self {
        Self {
            point_idx: 0,
            link: Link::VACANT,
            mass: 0,
        }
    }

    /// Whether the slot holds a node.
    #[inline]
    pub(crate) fn is_live(&self) -> bool {
        self.link != Link::VACANT
    }

    /// Parent reference (`None` only when the tree is a single leaf).
    #[must_use]
    #[inline]
    pub fn parent(&self) -> Option<NodeRef> {
        self.link.parent()
    }

    /// Replace the parent reference.
    #[inline]
    pub(crate) fn set_parent(&mut self, parent: Option<NodeRef>) {
        self.link = Link::from_parent(parent);
    }

    /// `point_idx` widened to the index type of the point store.
    #[must_use]
    #[inline]
    pub fn point_index(&self) -> usize {
        self.point_idx as usize
    }
}

/// Zero-copy immutable view of a tree node. Returned by
/// [`crate::NodeStore::view`] - pattern-match to branch on
/// internal-vs-leaf without cloning the underlying record.
#[derive(Debug)]
pub enum NodeView<'a> {
    /// Reference to an internal node's record.
    Internal(&'a InternalData),
    /// Reference to a leaf node's record.
    Leaf(&'a LeafData),
}

impl NodeView<'_> {
    /// Mass of the node (points below an internal node, copy count
    /// for a leaf).
    #[must_use]
    #[inline]
    pub fn mass(&self) -> u64 {
        match self {
            Self::Internal(i) => u64::from(i.mass),
            Self::Leaf(l) => u64::from(l.mass),
        }
    }

    /// Parent reference (`None` only for the root).
    #[must_use]
    #[inline]
    pub fn parent(&self) -> Option<NodeRef> {
        match self {
            Self::Internal(i) => i.parent(),
            Self::Leaf(l) => l.parent(),
        }
    }

    /// Whether this is an internal node.
    #[must_use]
    #[inline]
    pub fn is_internal(&self) -> bool {
        matches!(self, Self::Internal(_))
    }

    /// Whether this is a leaf.
    #[must_use]
    #[inline]
    pub fn is_leaf(&self) -> bool {
        matches!(self, Self::Leaf(_))
    }
}

/// Zero-copy mutable view of a tree node. Mirrors [`NodeView`] but
/// hands out `&mut` references for in-place field updates.
#[derive(Debug)]
pub enum NodeViewMut<'a> {
    /// Mutable reference to an internal node's record.
    Internal(&'a mut InternalData),
    /// Mutable reference to a leaf node's record.
    Leaf(&'a mut LeafData),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref_internal_round_trip() {
        let r = NodeRef::internal(42);
        assert!(r.is_internal());
        assert!(!r.is_leaf());
        assert_eq!(r.index(), 42);
    }

    #[test]
    fn ref_leaf_round_trip() {
        let r = NodeRef::leaf(7);
        assert!(r.is_leaf());
        assert!(!r.is_internal());
        assert_eq!(r.index(), 7);
    }

    #[test]
    fn ref_internal_and_leaf_with_same_index_differ() {
        let i = NodeRef::internal(0);
        let l = NodeRef::leaf(0);
        assert_ne!(i, l);
        assert_eq!(i.index(), l.index());
    }

    #[test]
    fn ref_max_index_round_trips() {
        let r = NodeRef::internal(NodeRef::MAX_INDEX);
        assert_eq!(r.index(), NodeRef::MAX_INDEX as usize);
        assert!(r.is_internal());
    }

    #[test]
    fn leaf_view_mass_and_parent() {
        let data = LeafData::new(0, Some(NodeRef::internal(5)), 3);
        let view = NodeView::Leaf(&data);
        assert_eq!(view.mass(), 3);
        assert!(view.is_leaf());
        assert!(!view.is_internal());
        assert_eq!(view.parent(), Some(NodeRef::internal(5)));
        assert_eq!(data.point_index(), 0);
    }

    #[test]
    fn internal_record_round_trips_its_parent() {
        let (l, r) = (NodeRef::leaf(0), NodeRef::leaf(1));
        let mut data = InternalData::new(Cut::new(1, 0.5), l, r, None, 2);
        assert!(data.is_live());
        assert_eq!(data.parent(), None);
        data.set_parent(Some(NodeRef::internal(3)));
        assert_eq!(data.parent(), Some(NodeRef::internal(3)));
        assert_eq!(NodeView::Internal(&data).mass(), 2);
        assert_eq!(data.child_towards(&[0.0, 0.0]), l);
        assert_eq!(data.child_towards(&[0.0, 1.0]), r);
    }

    #[test]
    fn vacant_slots_are_not_live_and_name_no_parent() {
        assert!(!InternalData::vacant().is_live());
        assert!(!LeafData::vacant().is_live());
        assert_eq!(InternalData::vacant().parent(), None);
        assert_eq!(LeafData::vacant().parent(), None);
    }

    #[test]
    fn records_stay_compact() {
        assert_eq!(core::mem::size_of::<LeafData>(), 12);
        #[cfg(not(feature = "packed-cut"))]
        assert_eq!(core::mem::size_of::<InternalData>(), 32);
        #[cfg(feature = "packed-cut")]
        assert_eq!(core::mem::size_of::<InternalData>(), 24);
    }
}
