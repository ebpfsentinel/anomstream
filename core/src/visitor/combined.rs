//! Single-walk visitor producing both [`AnomalyScore`] and
//! [`DiVector`] attribution.
//!
//! Rationale: the score and attribution paths walk the same root→leaf
//! sequence, touch the same bounding boxes, and compute the same
//! `survival * score_unseen(depth)` per internal node. The only
//! difference is how they spread it - the scalar score weighs it by
//! the cut probability, attribution by each dimension's share of that
//! probability. Walking the tree twice costs a second round of cache
//! loads + bounding-box probability SIMD passes.
//!
//! [`ScoreAttributionVisitor`] folds both accumulators in a single
//! traversal. At the leaf, a leaf holding another point is attributed
//! by the coordinate gap; a leaf holding the queried point adds its
//! damped share to the scalar only, having no direction to attribute.

use crate::domain::{AnomalyScore, BoundingBox, Cut, DiVector, ensure_finite};
use crate::error::{RcfError, RcfResult};
use crate::visitor::Visitor;
use crate::visitor::attribution::{scale_to_score, split_over_box, split_over_gap};
use crate::visitor::scoring::{leaf_score, normalizer, score_unseen};

/// Visitor producing the `(score, attribution)` tuple from one
/// root→leaf walk.
///
/// `total_mass` is the per-tree leaf-mass total, read from the tree
/// root before traversal (same convention as
/// [`crate::ScalarScoreVisitor`] / [`crate::AttributionVisitor`]).
///
/// # Examples
///
/// ```
/// use anomstream_core::visitor::combined::ScoreAttributionVisitor;
///
/// let q = [0.5_f64, 0.5];
/// let v = ScoreAttributionVisitor::new(&q, 16).unwrap();
/// assert_eq!(v.total_mass(), 16);
/// ```
#[derive(Debug, Clone)]
pub struct ScoreAttributionVisitor<'a> {
    /// Expected inverse depth accumulated so far - matches
    /// [`crate::ScalarScoreVisitor::accumulated`].
    accumulated: f64,
    /// Per-dimension attribution accumulator.
    di: DiVector,
    /// Queried point - borrowed for the walk.
    point: &'a [f64],
    /// Probability that no ancestor visited so far separated the point.
    survival: f64,
    /// Tree-wide leaf-mass total used for damping + normalisation.
    total_mass: u64,
}

impl<'a> ScoreAttributionVisitor<'a> {
    /// Build a visitor that borrows `point` for the duration of one
    /// traversal.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite component.
    /// - [`RcfError::InvalidConfig`] when `point.is_empty()`.
    pub fn new(point: &'a [f64], total_mass: u64) -> RcfResult<Self> {
        if point.is_empty() {
            return Err(RcfError::InvalidConfig(
                "ScoreAttributionVisitor: point must not be empty".into(),
            ));
        }
        ensure_finite(point)?;
        Ok(Self {
            accumulated: 0.0,
            di: DiVector::zeros(point.len()),
            point,
            survival: 1.0,
            total_mass,
        })
    }

    /// Tree-wide leaf-mass total.
    #[must_use]
    pub fn total_mass(&self) -> u64 {
        self.total_mass
    }

    /// Partial scalar accumulator snapshot (pre-normalisation).
    #[must_use]
    pub fn accumulated(&self) -> f64 {
        self.accumulated
    }
}

impl<const D: usize> Visitor<D> for ScoreAttributionVisitor<'_> {
    type Output = (AnomalyScore, DiVector);

    fn accept_internal(
        &mut self,
        depth: usize,
        _mass: u64,
        _cut: &Cut,
        bbox: &BoundingBox<D>,
        prob_cut: f64,
        per_dim_prob: &[f64],
    ) {
        let p = prob_cut.clamp(0.0, 1.0);
        if p <= 0.0 {
            return;
        }
        // Scalar accumulator - identical to ScalarScoreVisitor.
        let level = self.survival * score_unseen(depth);
        self.accumulated += level * p;
        self.survival *= 1.0 - p;
        split_over_box(&mut self.di, self.point, bbox, level, per_dim_prob);
    }

    fn accept_leaf(
        &mut self,
        depth: usize,
        mass: u64,
        _point_idx: usize,
        leaf_point: &[f64; D],
        matches: bool,
    ) {
        self.accumulated += self.survival * leaf_score(depth, mass, self.total_mass, matches);
        if !matches {
            let amount = self.survival * score_unseen(depth);
            split_over_gap(&mut self.di, self.point, leaf_point, amount);
        }
        self.survival = 0.0;
    }

    fn needs_per_dim_prob(&self) -> bool {
        true
    }

    #[inline]
    fn skips_zero_probability_nodes(&self) -> bool {
        true
    }

    fn result(self) -> (AnomalyScore, DiVector) {
        let raw = self.accumulated * normalizer(self.total_mass);
        let clamped = if raw.is_finite() { raw.max(0.0) } else { 0.0 };
        let score = AnomalyScore::new(clamped).expect("clamped score is finite and non-negative");

        let mut di = self.di;
        scale_to_score(&mut di, self.total_mass);
        (score, di)
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::visitor::{AttributionVisitor, ScalarScoreVisitor};

    fn unit_bbox<const D: usize>() -> BoundingBox<D> {
        let mut b = BoundingBox::<D>::from_point(&vec![0.0; D]).unwrap();
        b.extend(&vec![1.0; D]).unwrap();
        b
    }

    #[test]
    fn new_rejects_empty_point() {
        let err = ScoreAttributionVisitor::new(&[], 4).unwrap_err();
        assert!(matches!(err, RcfError::InvalidConfig(_)));
    }

    #[test]
    fn new_rejects_non_finite() {
        assert!(matches!(
            ScoreAttributionVisitor::new(&[1.0, f64::NAN], 4).unwrap_err(),
            RcfError::NaNValue
        ));
    }

    #[test]
    fn merged_scalar_matches_scalar_visitor() {
        // Same sequence of accept_internal / accept_leaf calls should
        // produce a scalar component identical to ScalarScoreVisitor
        // when consumed by result().
        let probe = [100.0_f64, 0.5];
        let bbox = unit_bbox::<2>();

        let mut scalar = ScalarScoreVisitor::new(8);
        let mut merged = ScoreAttributionVisitor::new(&probe, 8).unwrap();
        for (depth, mass, p, per_dim) in [
            (1_usize, 4_u64, 0.5_f64, [0.4_f64, 0.1]),
            (2, 2, 0.3, [0.3, 0.0]),
        ] {
            scalar.accept_internal(depth, mass, &Cut::new(0, 0.5), &bbox, p, &per_dim);
            <ScoreAttributionVisitor<'_> as Visitor<2>>::accept_internal(
                &mut merged,
                depth,
                mass,
                &Cut::new(0, 0.5),
                &bbox,
                p,
                &per_dim,
            );
        }
        <ScalarScoreVisitor as Visitor<2>>::accept_leaf(&mut scalar, 3, 1, 0, &[0.0, 0.5], false);
        <ScoreAttributionVisitor<'_> as Visitor<2>>::accept_leaf(
            &mut merged,
            3,
            1,
            0,
            &[0.0, 0.5],
            false,
        );

        let s_scalar = <ScalarScoreVisitor as Visitor<2>>::result(scalar);
        let (s_merged, _di) = <ScoreAttributionVisitor<'_> as Visitor<2>>::result(merged);
        assert!((f64::from(s_scalar) - f64::from(s_merged)).abs() < 1e-12);
    }

    #[test]
    fn merged_attribution_matches_attribution_visitor() {
        let probe = [100.0_f64, 0.5];
        let bbox = unit_bbox::<2>();

        let mut attr = AttributionVisitor::new(&probe, 8).unwrap();
        let mut merged = ScoreAttributionVisitor::new(&probe, 8).unwrap();
        for (depth, mass, p, per_dim) in [
            (1_usize, 4_u64, 0.5_f64, [0.4_f64, 0.1]),
            (2, 2, 0.3, [0.3, 0.0]),
        ] {
            attr.accept_internal(depth, mass, &Cut::new(0, 0.5), &bbox, p, &per_dim);
            <ScoreAttributionVisitor<'_> as Visitor<2>>::accept_internal(
                &mut merged,
                depth,
                mass,
                &Cut::new(0, 0.5),
                &bbox,
                p,
                &per_dim,
            );
        }
        <AttributionVisitor<'_> as Visitor<2>>::accept_leaf(&mut attr, 3, 1, 0, &[0.0, 0.5], false);
        <ScoreAttributionVisitor<'_> as Visitor<2>>::accept_leaf(
            &mut merged,
            3,
            1,
            0,
            &[0.0, 0.5],
            false,
        );

        let di_attr = <AttributionVisitor<'_> as Visitor<2>>::result(attr);
        let (_s, di_merged) = <ScoreAttributionVisitor<'_> as Visitor<2>>::result(merged);
        for d in 0..2 {
            assert!((di_attr.high()[d] - di_merged.high()[d]).abs() < 1e-12);
            assert!((di_attr.low()[d] - di_merged.low()[d]).abs() < 1e-12);
        }
    }

    #[test]
    fn needs_per_dim_prob_is_true() {
        let v = ScoreAttributionVisitor::new(&[1.0, 2.0], 4).unwrap();
        assert!(<ScoreAttributionVisitor<'_> as Visitor<2>>::needs_per_dim_prob(&v));
    }
}
