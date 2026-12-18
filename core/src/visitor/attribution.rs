//! Per-dimension attribution visitor producing a [`DiVector`].
//!
//! At every internal node the visitor takes what that level adds to
//! the scalar score and splits it across the dimensions that carry
//! the cut probability, routing each share into `high[d]` (when the
//! queried point lies above the subtree's bounding box on dim `d`) or
//! `low[d]` (when below). A dimension on which the point lies inside
//! the box receives nothing at that depth. A leaf holding another
//! point is split by the coordinate gap between the two.
//!
//! The components sum to the scalar score, less the share of a leaf
//! holding the queried point itself, which has no direction. Summing
//! `high[d] + low[d]` per dimension identifies the dimensions that
//! drove the score; the argmax of that sum is the most anomalous
//! feature.

use crate::domain::{BoundingBox, Cut, DiVector, ensure_finite};
use crate::error::{RcfError, RcfResult};
use crate::visitor::Visitor;
use crate::visitor::scoring::{normalizer, score_unseen};

/// Visitor that produces a per-dimension [`DiVector`] attribution.
///
/// Construction validates the queried `point` (rejects `NaN` / `±∞`)
/// and pre-allocates a [`DiVector`] of matching dimensionality.
///
/// # Examples
///
/// ```
/// use anomstream_core::AttributionVisitor;
///
/// let query = [0.5_f64, 0.5, 100.0, 0.5];
/// let v = AttributionVisitor::new(&query, 16).unwrap();
/// assert_eq!(v.total_mass(), 16);
/// assert_eq!(v.current().dim(), 4);
/// ```
#[derive(Debug, Clone)]
pub struct AttributionVisitor<'a> {
    /// Per-dimension `(high, low)` accumulator.
    di: DiVector,
    /// Queried point - borrowed for the visitor's lifetime so the
    /// forest layer can build a fresh visitor per tree without
    /// cloning the point coordinates each time.
    point: &'a [f64],
    /// Probability that no ancestor visited so far separated the point.
    survival: f64,
    /// Tree-wide leaf-mass total used for normalisation.
    total_mass: u64,
}

impl<'a> AttributionVisitor<'a> {
    /// Build a fresh attribution visitor that borrows `point` for
    /// the duration of one traversal.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite component.
    /// - [`RcfError::InvalidConfig`] when `point.is_empty()`.
    pub fn new(point: &'a [f64], total_mass: u64) -> RcfResult<Self> {
        if point.is_empty() {
            return Err(RcfError::InvalidConfig(
                "AttributionVisitor: point must not be empty".into(),
            ));
        }
        ensure_finite(point)?;
        Ok(Self {
            di: DiVector::zeros(point.len()),
            point,
            survival: 1.0,
            total_mass,
        })
    }

    /// Snapshot of the in-progress attribution before the traversal
    /// completes. Useful for diagnostics; production callers consume
    /// the visitor via [`Visitor::result`].
    #[must_use]
    pub fn current(&self) -> &DiVector {
        &self.di
    }

    /// Tree-wide leaf-mass total this visitor was built with.
    #[must_use]
    pub fn total_mass(&self) -> u64 {
        self.total_mass
    }
}

impl<const D: usize> Visitor<D> for AttributionVisitor<'_> {
    type Output = DiVector;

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
        // What this level adds to the scalar score, split below by
        // the share of the cut probability each dimension carries.
        let level = self.survival * score_unseen(depth);
        self.survival *= 1.0 - p;
        split_over_box(&mut self.di, self.point, bbox, level, per_dim_prob);
    }

    fn accept_leaf(
        &mut self,
        depth: usize,
        _mass: u64,
        _point_idx: usize,
        leaf_point: &[f64; D],
        matches: bool,
    ) {
        // A leaf holding the point itself has no direction to
        // attribute. Any other leaf separates the point for certain,
        // along the dimensions the two differ on.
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

    fn result(self) -> DiVector {
        let mut di = self.di;
        scale_to_score(&mut di, self.total_mass);
        di
    }
}

/// Add `level * per_dim_prob[d]` to dimension `d`, on the side of
/// `bbox` the point sits beyond. `per_dim_prob` sums to the
/// probability that a random cut separates the point, so the amounts
/// sum to what the level adds to the scalar score.
pub(crate) fn split_over_box<const D: usize>(
    di: &mut DiVector,
    point: &[f64],
    bbox: &BoundingBox<D>,
    level: f64,
    per_dim_prob: &[f64],
) {
    let dim = di.dim().min(per_dim_prob.len()).min(bbox.dim());
    for (d, &dim_prob) in per_dim_prob.iter().take(dim).enumerate() {
        if dim_prob <= 0.0 {
            continue;
        }
        let contribution = level * dim_prob;
        // Inside the box on this dimension the probability is already
        // zero, so neither branch runs.
        if point[d] > bbox.max()[d] {
            let _ = di.add_high(d, contribution);
        } else if point[d] < bbox.min()[d] {
            let _ = di.add_low(d, contribution);
        }
    }
}

/// Split `amount` across the dimensions `point` and `leaf_point`
/// differ on, in proportion to the gap: the chance a random cut
/// between the two falls on each dimension.
pub(crate) fn split_over_gap<const D: usize>(
    di: &mut DiVector,
    point: &[f64],
    leaf_point: &[f64; D],
    amount: f64,
) {
    let dim = di.dim().min(point.len()).min(D);
    let total: f64 = (0..dim).map(|d| (point[d] - leaf_point[d]).abs()).sum();
    if total <= 0.0 || !total.is_finite() {
        return;
    }
    for d in 0..dim {
        let gap = point[d] - leaf_point[d];
        let contribution = amount * gap.abs() / total;
        if gap > 0.0 {
            let _ = di.add_high(d, contribution);
        } else if gap < 0.0 {
            let _ = di.add_low(d, contribution);
        }
    }
}

/// Multiply every component by the normaliser the scalar score is
/// multiplied by, so the attribution sums to the score less the share
/// of a leaf holding the point itself.
pub(crate) fn scale_to_score(di: &mut DiVector, total_mass: u64) {
    let norm = normalizer(total_mass);
    if norm > 0.0 {
        let _ = di.scale(1.0 / norm);
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Tests compare against intentional closed-form constants.
mod tests {
    use super::*;
    use crate::domain::BoundingBox;

    fn unit_bbox_2d() -> BoundingBox<2> {
        let mut b = BoundingBox::<2>::from_point(&[0.0, 0.0]).unwrap();
        b.extend(&[1.0, 1.0]).unwrap();
        b
    }

    #[test]
    fn new_rejects_empty_point() {
        let empty: &[f64] = &[];
        let err = AttributionVisitor::new(empty, 4).unwrap_err();
        assert!(matches!(err, RcfError::InvalidConfig(_)));
    }

    #[test]
    fn new_rejects_non_finite() {
        assert!(matches!(
            AttributionVisitor::new(&[1.0, f64::NAN], 4).unwrap_err(),
            RcfError::NaNValue
        ));
    }

    #[test]
    fn fresh_visitor_starts_zeroed() {
        let v = AttributionVisitor::new(&[1.0, 2.0, 3.0], 4).unwrap();
        assert_eq!(v.current().total(), 0.0);
        assert_eq!(v.total_mass(), 4);
    }

    #[test]
    fn zero_prob_cut_contributes_nothing() {
        let mut v = AttributionVisitor::new(&[0.5, 0.5], 4).unwrap();
        v.accept_internal(1, 2, &Cut::new(0, 0.5), &unit_bbox_2d(), 0.0, &[0.0, 0.0]);
        assert_eq!(v.current().total(), 0.0);
    }

    #[test]
    fn point_above_bbox_routes_to_high() {
        // Point above bbox on dim 0 only.
        let mut v = AttributionVisitor::new(&[100.0, 0.5], 8).unwrap();
        let bbox = unit_bbox_2d();
        // Synthesise prob_cut + per_dim_prob: all of the cut
        // probability concentrated on dim 0.
        v.accept_internal(1, 2, &Cut::new(0, 0.5), &bbox, 0.5, &[0.5, 0.0]);
        let cur = v.current();
        assert!(cur.high()[0] > 0.0, "dim 0 high should accumulate");
        assert_eq!(cur.high()[1], 0.0);
        assert_eq!(cur.low()[0], 0.0);
        assert_eq!(cur.low()[1], 0.0);
    }

    #[test]
    fn point_below_bbox_routes_to_low() {
        let mut v = AttributionVisitor::new(&[0.5, -100.0], 8).unwrap();
        let bbox = unit_bbox_2d();
        v.accept_internal(1, 2, &Cut::new(1, 0.5), &bbox, 0.5, &[0.0, 0.5]);
        let cur = v.current();
        assert!(cur.low()[1] > 0.0, "dim 1 low should accumulate");
        assert_eq!(cur.high()[1], 0.0);
        assert_eq!(cur.high()[0], 0.0);
        assert_eq!(cur.low()[0], 0.0);
    }

    #[test]
    fn argmax_identifies_anomalous_dim() {
        // Point anomalous on dim 2 (above bbox), normal otherwise.
        let mut v = AttributionVisitor::new(&[0.5, 0.5, 100.0, 0.5], 16).unwrap();
        let mut bbox = BoundingBox::<4>::from_point(&[0.0; 4]).unwrap();
        bbox.extend(&[1.0; 4]).unwrap();
        v.accept_internal(2, 8, &Cut::new(2, 0.5), &bbox, 0.6, &[0.0, 0.0, 0.6, 0.0]);
        let di = <AttributionVisitor<'_> as Visitor<4>>::result(v);
        assert_eq!(di.argmax(), Some(2));
    }

    #[test]
    fn result_scales_by_normalizer() {
        let mut v = AttributionVisitor::new(&[100.0, 0.5], 3).unwrap();
        let bbox = unit_bbox_2d();
        v.accept_internal(1, 2, &Cut::new(0, 0.5), &bbox, 0.5, &[0.5, 0.0]);
        let raw_high0 = v.current().high()[0];
        let di = <AttributionVisitor<'_> as Visitor<2>>::result(v);
        // result multiplies by normalizer(3) = log2(4) = 2.
        assert!((di.high()[0] - raw_high0 * 2.0).abs() < 1e-12);
    }

    #[test]
    fn point_inside_bbox_no_contribution() {
        // Point inside bbox on every dim → no attribution even with
        // a non-zero prob_cut (which itself wouldn't happen in
        // practice but the visitor must stay defensive).
        let mut v = AttributionVisitor::new(&[0.5, 0.5], 8).unwrap();
        let bbox = unit_bbox_2d();
        v.accept_internal(1, 2, &Cut::new(0, 0.5), &bbox, 0.4, &[0.2, 0.2]);
        assert_eq!(v.current().total(), 0.0);
    }

    #[test]
    fn a_level_attributes_what_it_adds_to_the_score() {
        let mut v = AttributionVisitor::new(&[100.0, -3.0], 8).unwrap();
        let bbox = unit_bbox_2d();
        v.accept_internal(1, 2, &Cut::new(0, 0.5), &bbox, 0.5, &[0.4, 0.1]);
        // survival 1, unseen(1) = 1/2: 0.2 on dim 0 high, 0.05 on dim 1 low.
        assert!((v.current().high()[0] - 0.2).abs() < 1e-12);
        assert!((v.current().low()[1] - 0.05).abs() < 1e-12);
        v.accept_internal(2, 2, &Cut::new(0, 0.5), &bbox, 0.5, &[0.5, 0.0]);
        // survival 0.5, unseen(2) = 1/3: 0.5 / 3 * 0.5 more on dim 0.
        assert!((v.current().high()[0] - (0.2 + 0.25 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn a_leaf_holding_another_point_is_split_by_the_gap() {
        let mut v = AttributionVisitor::new(&[4.0, -1.0], 8).unwrap();
        <AttributionVisitor<'_> as Visitor<2>>::accept_leaf(&mut v, 1, 1, 0, &[1.0, 0.0], false);
        // amount = unseen(1) = 1/2, gaps 3 and 1.
        assert!((v.current().high()[0] - 0.375).abs() < 1e-12);
        assert!((v.current().low()[1] - 0.125).abs() < 1e-12);
    }

    #[test]
    fn a_leaf_holding_the_point_attributes_nothing() {
        let mut v = AttributionVisitor::new(&[4.0, -1.0], 8).unwrap();
        <AttributionVisitor<'_> as Visitor<2>>::accept_leaf(&mut v, 1, 1, 0, &[4.0, -1.0], true);
        assert_eq!(v.current().total(), 0.0);
    }
}
