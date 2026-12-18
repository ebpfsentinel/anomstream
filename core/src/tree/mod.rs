//! Tree algorithm primitives.
//!
//! - [`node::InternalData`] - compact internal-node record (cut,
//!   children, parent, mass), without the bounding box
//! - [`node::LeafData`] - raw leaf-node record
//! - [`node::NodeView`] / [`node::NodeViewMut`] - zero-copy enums
//!   over references into the arenas
//! - [`node::NodeRef`] - `u32` packed reference (high bit
//!   discriminates internal from leaf, low bits hold the slot index)
//! - [`node_store::NodeStore`] - split-typed backing store, one
//!   arena per node kind (`InternalData` vs `LeafData`) so leaves
//!   don't pay the internal-variant worst case, and the bounding
//!   boxes of the internal nodes in an array of their own so a
//!   descent that only follows the cuts never loads them
//!
//! [`random_cut_tree::RandomCutTree`] sits on top of
//! [`node_store::NodeStore`] and provides `add` / `delete` /
//! `traverse` for the actual cut tree.

pub mod node;
pub mod node_store;
pub mod random_cut_tree;

pub use node::{InternalData, LeafData, NodeRef, NodeView, NodeViewMut};
pub use node_store::NodeStore;
pub use random_cut_tree::{PointAccessor, RandomCutTree};
