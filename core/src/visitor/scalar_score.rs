//! Scalar anomaly score visitor - expected inverse depth per Guha
//! et al. (2016), as the AWS reference implementation computes it.
//!
//! Walks the path from the root to the leaf the queried point lands
//! on, carrying the probability `survival` that no ancestor separated
//! the point. At an internal node a random cut separates it with
//! probability `p`:
//!
//! ```text
//! accumulated += survival * p * score_unseen(depth)
//! survival    *= 1 - p
//! ```
//!
//! and the leaf closes the sum with `survival * leaf_score`, damped
//! when the leaf holds the queried point itself. The final score is
//! `accumulated * log2(total_mass + 1)`.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::domain::{AnomalyScore, BoundingBox, Cut};
use crate::visitor::Visitor;
use crate::visitor::scoring::{leaf_score, normalizer, score_unseen};

/// Visitor that produces a non-negative scalar [`AnomalyScore`].
///
/// `total_mass` is the number of points the *whole tree* holds (the
/// root's mass) - the [`crate::RandomCutForest`] reads it from its
/// trees and forwards it to every per-tree visitor.
///
/// # Examples
///
/// ```
/// use anomstream_core::ScalarScoreVisitor;
///
/// let v = ScalarScoreVisitor::new(64);
/// assert_eq!(v.accumulated(), 0.0);
/// assert_eq!(v.total_mass(), 64);
/// ```
#[derive(Debug, Clone)]
pub struct ScalarScoreVisitor {
    /// Expected inverse depth accumulated so far.
    accumulated: f64,
    /// Probability that no ancestor visited so far separated the point.
    survival: f64,
    /// Tree-wide leaf-mass total used for damping and normalisation.
    total_mass: u64,
}

impl ScalarScoreVisitor {
    /// Build a fresh visitor for a tree whose root holds `total_mass`
    /// distinct leaves (counting duplicates via leaf mass).
    #[inline]
    #[must_use]
    pub fn new(total_mass: u64) -> Self {
        Self {
            accumulated: 0.0,
            survival: 1.0,
            total_mass,
        }
    }

    /// Read-only access to the accumulated raw score before
    /// normalisation. Used by tests and diagnostics.
    #[inline]
    #[must_use]
    pub fn accumulated(&self) -> f64 {
        self.accumulated
    }

    /// Probability that no ancestor visited so far separated the
    /// point: the weight the rest of the walk still carries.
    #[inline]
    #[must_use]
    pub fn survival(&self) -> f64 {
        self.survival
    }

    /// Tree-wide leaf-mass total this visitor was built with.
    #[inline]
    #[must_use]
    pub fn total_mass(&self) -> u64 {
        self.total_mass
    }
}

impl<const D: usize> Visitor<D> for ScalarScoreVisitor {
    type Output = AnomalyScore;

    #[inline]
    fn accept_internal(
        &mut self,
        depth: usize,
        _mass: u64,
        _cut: &Cut,
        _bbox: &BoundingBox<D>,
        prob_cut: f64,
        _per_dim_prob: &[f64],
    ) {
        let p = prob_cut.clamp(0.0, 1.0);
        self.accumulated += self.survival * p * score_unseen(depth);
        self.survival *= 1.0 - p;
    }

    #[inline]
    fn accept_leaf(
        &mut self,
        depth: usize,
        mass: u64,
        _point_idx: usize,
        _leaf_point: &[f64; D],
        matches: bool,
    ) {
        self.accumulated += self.survival * leaf_score(depth, mass, self.total_mass, matches);
        self.survival = 0.0;
    }

    // A zero probability adds `survival * 0.0` to a non-negative
    // accumulator and multiplies the survival by `1.0`.
    #[inline]
    fn skips_zero_probability_nodes(&self) -> bool {
        true
    }

    #[inline]
    fn result(self) -> AnomalyScore {
        let score = self.accumulated * normalizer(self.total_mass);
        let clamped = if score.is_finite() {
            score.max(0.0)
        } else {
            0.0
        };
        AnomalyScore::new(clamped).expect("clamped score is finite and non-negative")
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Tests compare exact closed-form constants.
mod tests {
    use super::*;
    use crate::domain::BoundingBox;

    fn unit_bbox<const D: usize>() -> BoundingBox<D> {
        let mut b = BoundingBox::<D>::from_point(&vec![0.0; D]).unwrap();
        b.extend(&vec![1.0; D]).unwrap();
        b
    }

    fn internal(v: &mut ScalarScoreVisitor, depth: usize, p: f64) {
        v.accept_internal(depth, 4, &Cut::new(0, 0.5), &unit_bbox::<2>(), p, &[]);
    }

    fn leaf(v: &mut ScalarScoreVisitor, depth: usize, mass: u64, matches: bool) {
        <ScalarScoreVisitor as Visitor<2>>::accept_leaf(v, depth, mass, 0, &[0.0, 0.0], matches);
    }

    fn score(v: ScalarScoreVisitor) -> f64 {
        <ScalarScoreVisitor as Visitor<2>>::result(v).into()
    }

    #[test]
    fn fresh_visitor_starts_at_zero() {
        let v = ScalarScoreVisitor::new(8);
        assert_eq!(v.accumulated(), 0.0);
        assert_eq!(v.survival(), 1.0);
        assert_eq!(v.total_mass(), 8);
    }

    #[test]
    fn an_internal_node_takes_its_share_and_passes_the_rest_down() {
        let mut v = ScalarScoreVisitor::new(8);
        internal(&mut v, 1, 0.5);
        // survival 1, p 0.5, unseen(1) = 1/2.
        assert!((v.accumulated() - 0.25).abs() < 1e-12);
        assert!((v.survival() - 0.5).abs() < 1e-12);
        internal(&mut v, 2, 0.5);
        // survival 0.5, p 0.5, unseen(2) = 1/3.
        assert!((v.accumulated() - (0.25 + 0.25 / 3.0)).abs() < 1e-12);
        assert!((v.survival() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn a_leaf_holding_the_point_is_damped() {
        let mut v = ScalarScoreVisitor::new(8);
        leaf(&mut v, 3, 1, true);
        // seen(3, 1) = 1/(3 + log2 2) = 1/4, damp(1, 8) = 15/16.
        assert!((v.accumulated() - 0.25 * 0.9375).abs() < 1e-12);
    }

    #[test]
    fn a_leaf_holding_another_point_scores_as_unseen() {
        let mut v = ScalarScoreVisitor::new(8);
        leaf(&mut v, 3, 1, false);
        assert!((v.accumulated() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn the_leaf_only_weighs_what_survived_the_ancestors() {
        let mut v = ScalarScoreVisitor::new(8);
        internal(&mut v, 0, 1.0);
        leaf(&mut v, 1, 1, false);
        // The root separated the point with certainty: unseen(0) = 1.
        assert!((v.accumulated() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn result_multiplies_by_the_balanced_height() {
        let mut v = ScalarScoreVisitor::new(3);
        leaf(&mut v, 1, 1, false);
        // accumulated 1/2, normalizer(3) = log2 4 = 2.
        assert!((score(v) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_point_isolated_at_the_root_scores_the_full_height() {
        let mut v = ScalarScoreVisitor::new(255);
        internal(&mut v, 0, 1.0);
        leaf(&mut v, 1, 1, false);
        assert!((score(v) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn result_returns_non_negative() {
        let v = ScalarScoreVisitor::new(8);
        assert!(score(v) >= 0.0);
    }

    #[test]
    fn prob_cut_outside_range_is_clamped() {
        let mut v = ScalarScoreVisitor::new(8);
        internal(&mut v, 1, 1.5);
        assert!((v.accumulated() - 0.5).abs() < 1e-12);
        assert_eq!(v.survival(), 0.0);
        let mut w = ScalarScoreVisitor::new(8);
        internal(&mut w, 1, -0.5);
        assert_eq!(w.accumulated(), 0.0);
        assert_eq!(w.survival(), 1.0);
    }

    #[test]
    fn higher_prob_cut_yields_higher_score() {
        let mut low = ScalarScoreVisitor::new(64);
        let mut high = ScalarScoreVisitor::new(64);
        internal(&mut low, 2, 0.0);
        internal(&mut high, 2, 1.0);
        leaf(&mut low, 9, 1, true);
        leaf(&mut high, 9, 1, true);
        assert!(score(high) > score(low));
    }
}
