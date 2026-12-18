//! Shared scoring functions used by the production visitors.
//!
//! The expected-inverse-depth score of Guha et al. (2016), in the form
//! the AWS reference implementation computes it:
//!
//! ```text
//! score_seen(depth, mass)   = 1 / (depth + log2(mass + 1))
//! score_unseen(depth)       = 1 / (depth + 1)
//! damp(mass, total_mass)    = 1 - mass / (2 * total_mass)
//! normalizer(total_mass)    = log2(total_mass + 1)
//! ```
//!
//! A walk carries the probability that no ancestor separated the
//! probe. At each internal node a random cut separates it with
//! probability `p`, in which case the probe would have been a leaf at
//! that depth and scores `score_unseen`; the walk reaches the next
//! level with the remaining probability. A leaf holding the probe
//! itself scores `score_seen * damp`, any other leaf scores
//! `score_unseen`. The expectation is multiplied by `normalizer`, so a
//! point as deep as the tree is tall scores near one and a point
//! isolated near the root scores well above it.
//!
//! Every function returns a finite value for every input, so visitors
//! never observe NaN or infinity.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// Score of a probe equal to the point a leaf holds, before damping.
///
/// A leaf holding `mass` copies stands for a subtree of height
/// `log2(mass + 1)` below `depth`.
#[must_use]
pub fn score_seen(depth: usize, mass: u64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let denom = depth as f64 + (mass as f64 + 1.0).log2();
    if denom > 0.0 { 1.0 / denom } else { 1.0 }
}

/// Score of a probe a random cut isolates at `depth`: it would have
/// been a leaf one level below.
#[must_use]
pub fn score_unseen(depth: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let denom = depth as f64 + 1.0;
    1.0 / denom
}

/// Damping of a seen point by the share of the tree its leaf holds:
/// a value repeated across half the sample is the least anomalous
/// point there is. In `[0.5, 1]`.
#[must_use]
pub fn damp(mass: u64, total_mass: u64) -> f64 {
    if total_mass == 0 {
        return 1.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let share = mass as f64 / (2.0 * total_mass as f64);
    1.0 - share.clamp(0.0, 0.5)
}

/// Factor the expected inverse depth is multiplied by, the height of a
/// balanced tree over `total_mass` points.
#[must_use]
pub fn normalizer(total_mass: u64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    {
        (total_mass as f64 + 1.0).log2()
    }
}

/// Score of the leaf a walk ends on, by whether it holds the probe.
#[must_use]
pub fn leaf_score(depth: usize, mass: u64, total_mass: u64, matches: bool) -> f64 {
    if matches {
        score_seen(depth, mass) * damp(mass, total_mass)
    } else {
        score_unseen(depth)
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Tests compare exact closed-form values.
mod tests {
    use super::*;

    #[test]
    fn score_seen_is_the_inverse_of_depth_plus_leaf_height() {
        assert!((score_seen(2, 3) - 0.25).abs() < 1e-12);
        assert!((score_seen(0, 1) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn score_seen_stays_finite_on_an_empty_leaf() {
        assert_eq!(score_seen(0, 0), 1.0);
        assert!((score_seen(4, 0) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn score_unseen_is_the_inverse_of_the_next_depth() {
        assert_eq!(score_unseen(0), 1.0);
        assert!((score_unseen(3) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn damp_runs_from_one_down_to_a_half() {
        assert_eq!(damp(0, 8), 1.0);
        assert!((damp(1, 8) - 0.9375).abs() < 1e-12);
        assert_eq!(damp(8, 8), 0.5);
        assert_eq!(damp(64, 8), 0.5);
    }

    #[test]
    fn damp_of_an_empty_tree_is_neutral() {
        assert_eq!(damp(0, 0), 1.0);
        assert_eq!(damp(3, 0), 1.0);
    }

    #[test]
    fn normalizer_is_the_balanced_height() {
        assert_eq!(normalizer(0), 0.0);
        assert_eq!(normalizer(1), 1.0);
        assert!((normalizer(255) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn a_leaf_holding_the_probe_scores_below_one_that_does_not() {
        let seen = leaf_score(5, 1, 256, true);
        let unseen = leaf_score(5, 1, 256, false);
        assert!(seen < unseen);
        assert!((unseen - 1.0 / 6.0).abs() < 1e-12);
    }
}
