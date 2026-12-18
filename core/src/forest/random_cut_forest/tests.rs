//! Unit tests of the forest aggregate.

#[cfg(feature = "parallel")]
use super::fanout::codisp_fan_out_pays;
use super::*;
use crate::config::ForestBuilder;
use crate::visitor::ScalarScoreVisitor;
use rand::RngExt;

fn small_forest() -> RandomCutForest<2> {
    ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(16)
        .seed(2026)
        .build()
        .expect("AWS-conformant config")
}

#[test]
fn from_config_constructs_n_trees() {
    let forest = small_forest();
    assert_eq!(forest.num_trees(), 50);
    assert_eq!(forest.trees().len(), 50);
    assert_eq!(forest.sample_size(), 16);
    assert_eq!(forest.dimension(), 2);
    assert_eq!(forest.updates_seen(), 0);
}

#[cfg(feature = "parallel")]
#[test]
fn dedicated_thread_pool_runs_score_and_update() {
    let mut f = ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(16)
        .seed(2026)
        .num_threads(2)
        .build()
        .expect("custom pool builds");
    for i in 0..100 {
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let score: f64 = f.score(&[5.0, 5.0]).unwrap().into();
    assert!(score >= 0.0);
    assert_eq!(f.config().num_threads, Some(2));
}

#[cfg(feature = "parallel")]
#[test]
fn fan_out_gate_matches_calibrated_crossover() {
    // Below the crossover the ensemble walk stays serial.
    assert!(!fan_out_pays(100, 4)); // 400
    assert!(!fan_out_pays(50, 16)); // 800
    // At or above it, the rayon fan-out pays for itself.
    assert!(fan_out_pays(64, 16)); // 1024 - exact threshold
    assert!(fan_out_pays(100, 14)); // 1400 - Enterprise detector
    assert!(fan_out_pays(100, 16)); // 1600 - AWS default
    assert!(fan_out_pays(100, 64)); // 6400
}

/// The insert walk has its own gate. It is held on the read gate, so
/// no ensemble updates serially and then reads on rayon.
#[cfg(feature = "parallel")]
#[test]
fn update_fan_out_gate_follows_the_read_gate() {
    for (trees, d) in [
        (100, 4),
        (50, 16),
        (64, 16),
        (100, 14),
        (100, 16),
        (100, 64),
    ] {
        assert_eq!(update_fan_out_pays(trees, d), fan_out_pays(trees, d));
    }
    assert!(update_fan_out_pays(usize::MAX, 2));
    assert!(!update_fan_out_pays(0, usize::MAX));
}

#[cfg(feature = "parallel")]
#[test]
fn codisp_fan_out_gate_counts_trees_not_dimensions() {
    assert!(!codisp_fan_out_pays(100)); // AWS default, any D
    assert!(!codisp_fan_out_pays(199));
    assert!(codisp_fan_out_pays(200)); // exact threshold
    assert!(codisp_fan_out_pays(400));
}

#[cfg(feature = "parallel")]
#[test]
fn fan_out_gate_does_not_overflow_on_extreme_dims() {
    // `num_trees × D` must not wrap - AWS caps D at 10_000 but the
    // saturating multiply keeps any caller-supplied pair sound.
    assert!(fan_out_pays(usize::MAX, 2));
    assert!(!fan_out_pays(0, usize::MAX));
}

/// Both arms of the fan-out gate must produce identical scores -
/// the threshold is a scheduling decision, never a numeric one.
#[test]
fn serial_and_parallel_arms_agree() {
    // 60 trees × D=4 = 240 (serial arm) vs 60 trees × D=64 = 3840
    // (parallel arm) exercise both sides of the gate; each forest
    // is compared against an independently accumulated mean over
    // the same trees, which is what the aggregate must return.
    fn check<const D: usize>(num_trees: usize) {
        let mut f = ForestBuilder::<D>::new()
            .num_trees(num_trees)
            .sample_size(64)
            .seed(7)
            .build()
            .unwrap();
        for i in 0..500u32 {
            let mut p = [0.0_f64; D];
            for (d, v) in p.iter_mut().enumerate() {
                *v = f64::from(i).mul_add(0.01, d as f64 * 0.1);
            }
            f.update(p).unwrap();
        }
        let probe = [3.0_f64; D];
        let via_forest: f64 = f.score(&probe).unwrap().into();

        let mut total = 0.0;
        let mut count = 0usize;
        for (tree, _, _) in f.trees() {
            let Some(root) = tree.root() else { continue };
            let mass = tree.store().view(root).unwrap().mass();
            let s = tree
                .traverse(&probe, f.point_store(), ScalarScoreVisitor::new(mass))
                .unwrap();
            total += f64::from(s);
            count += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let expected = (total / count as f64).max(0.0);
        assert!(
            (via_forest - expected).abs() < 1e-12,
            "D={D} trees={num_trees}: {via_forest} != {expected}"
        );
    }
    check::<4>(60); // serial arm
    check::<64>(60); // parallel arm
}

#[cfg(feature = "parallel")]
#[test]
fn dedicated_thread_pool_zero_threads_rejected_at_validate() {
    let err = ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(16)
        .num_threads(0)
        .build()
        .unwrap_err();
    assert!(matches!(err, RcfError::InvalidConfig(_)));
}

#[cfg(not(feature = "parallel"))]
#[test]
fn num_threads_field_inert_without_parallel_feature() {
    let f = ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(16)
        .num_threads(4)
        .build()
        .expect("config with num_threads still validates without parallel feature");
    assert_eq!(f.config().num_threads, Some(4));
}

#[test]
fn update_rejects_non_finite() {
    let mut f = small_forest();
    assert!(matches!(
        f.update([1.0, f64::NAN]).unwrap_err(),
        RcfError::NaNValue
    ));
}

#[test]
fn first_update_inserts_in_every_tree() {
    let mut f = small_forest();
    f.update([0.0, 0.0]).unwrap();
    for (tree, sampler, _) in f.trees() {
        assert!(tree.root().is_some());
        assert_eq!(sampler.len(), 1);
    }
    assert_eq!(f.updates_seen(), 1);
}

#[test]
fn many_updates_keep_sample_size_bound() {
    let mut f = small_forest();
    for i in 0..500 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64;
        f.update([v, v + 1.0]).unwrap();
    }
    for (tree, sampler, _) in f.trees() {
        assert!(sampler.len() <= sampler.capacity());
        assert!(tree.distinct_point_count() <= sampler.capacity());
    }
}

#[test]
fn score_empty_forest_returns_err() {
    let f = small_forest();
    assert!(matches!(
        f.score(&[1.0, 2.0]).unwrap_err(),
        RcfError::EmptyForest
    ));
}

#[test]
fn score_returns_non_negative() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let score: f64 = f.score(&[0.5, 0.5]).unwrap().into();
    assert!(score >= 0.0);
    assert!(score.is_finite());
}

#[test]
fn score_with_confidence_matches_score_mean() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probe = [0.5, 0.5];
    let plain: f64 = f.score(&probe).unwrap().into();
    let ci = f.score_with_confidence(&probe).unwrap();
    assert_eq!(f64::from(ci.score), plain);
    assert!(ci.trees_evaluated > 0);
    assert!(ci.stderr >= 0.0);
    assert!(ci.stddev >= 0.0);
    let (lo, hi) = ci.ci95();
    assert!(lo <= plain);
    assert!(hi >= plain);
}

#[test]
fn score_and_attribution_matches_split_calls() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probe = [5.0, -3.0]; // clear outlier to produce non-zero attribution
    let s_split: f64 = f.score(&probe).unwrap().into();
    let di_split = f.attribution(&probe).unwrap();
    let (s_merged, di_merged) = f.score_and_attribution(&probe).unwrap();
    assert!((f64::from(s_merged) - s_split).abs() < 1e-9);
    for d in 0..2 {
        assert!((di_merged.high()[d] - di_split.high()[d]).abs() < 1e-9);
        assert!((di_merged.low()[d] - di_split.low()[d]).abs() < 1e-9);
    }
}

#[test]
fn score_trimmed_rejects_out_of_range_fraction() {
    let mut f = small_forest();
    for _ in 0..50 {
        f.update([0.1, 0.2]).unwrap();
    }
    assert!(matches!(
        f.score_trimmed(&[0.0, 0.0], -0.1).unwrap_err(),
        RcfError::InvalidConfig(_)
    ));
    assert!(matches!(
        f.score_trimmed(&[0.0, 0.0], 0.5).unwrap_err(),
        RcfError::InvalidConfig(_)
    ));
    assert!(matches!(
        f.score_trimmed(&[0.0, 0.0], f64::NAN).unwrap_err(),
        RcfError::InvalidConfig(_)
    ));
}

#[test]
fn score_trimmed_zero_fraction_matches_score() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probe = [5.0, -3.0];
    let plain: f64 = f.score(&probe).unwrap().into();
    let trimmed: f64 = f.score_trimmed(&probe, 0.0).unwrap().into();
    assert!((plain - trimmed).abs() < 1.0e-9);
}

#[test]
fn score_trimmed_drops_outlier_trees() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probe = [5.0, -3.0];
    let plain: f64 = f.score(&probe).unwrap().into();
    // 25 % trim drops the extreme quartiles - trimmed mean
    // must be finite, non-negative, and typically closer to
    // the distribution centre.
    let trimmed: f64 = f.score_trimmed(&probe, 0.25).unwrap().into();
    assert!(trimmed.is_finite());
    assert!(trimmed >= 0.0);
    // Sanity: trimmed mean should not explode beyond plain mean
    // by more than the mean itself (very loose bound; the real
    // contract is "robust to single-tree poisoning").
    assert!(trimmed <= plain.max(1.0) * 2.0);
}

#[test]
fn score_codisp_stateless_returns_non_negative_on_trained_forest() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let s: f64 = f.score_codisp_stateless(&[5.0, -3.0]).unwrap().into();
    assert!(s.is_finite());
    assert!(s >= 0.0);
}

#[test]
fn score_codisp_stateless_rejects_empty_forest() {
    let f = small_forest();
    assert!(matches!(
        f.score_codisp_stateless(&[0.0, 0.0]).unwrap_err(),
        RcfError::EmptyForest
    ));
}

#[test]
fn score_codisp_stateless_rejects_nan() {
    let mut f = small_forest();
    for _ in 0..50 {
        f.update([0.1, 0.2]).unwrap();
    }
    assert!(matches!(
        f.score_codisp_stateless(&[f64::NAN, 0.0]).unwrap_err(),
        RcfError::NaNValue
    ));
}

#[test]
fn score_codisp_stateless_many_empty_input() {
    let mut f = small_forest();
    for _ in 0..50 {
        f.update([0.1, 0.2]).unwrap();
    }
    let out = f.score_codisp_stateless_many(&[]).unwrap();
    assert_eq!(out.len(), 0);
}

#[test]
fn score_codisp_stateless_many_matches_single_probe_loop() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probes = [[0.5, 1.0], [5.0, -3.0], [0.2, 0.7]];
    let single: Vec<f64> = probes
        .iter()
        .map(|p| f64::from(f.score_codisp_stateless(p).unwrap()))
        .collect();
    let batched: Vec<f64> = f
        .score_codisp_stateless_many(&probes)
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    assert_eq!(single.len(), batched.len());
    for (a, b) in single.iter().zip(batched.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn score_codisp_stateless_many_handles_large_batch() {
    // The mutating score_codisp_many fails once the batch exceeds
    // sample_size (reservoir saturation). The stateless variant
    // must handle any batch size since it never inserts.
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let n_probes = 10_000; // far larger than sample_size
    let probes: Vec<[f64; 2]> = (0..n_probes)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let x = (i as f64) * 0.001;
            [x, x + 0.5]
        })
        .collect();
    let out = f.score_codisp_stateless_many(&probes).unwrap();
    assert_eq!(out.len(), n_probes);
    for s in &out {
        let v: f64 = (*s).into();
        assert!(v.is_finite() && v >= 0.0);
    }
}

#[test]
fn score_codisp_stateless_does_not_drift_across_many_probes() {
    // Repro of the mutating-codisp drift: `score_codisp` calls
    // displace reservoir baseline points permanently. The
    // stateless variant must return the exact same score
    // whether called once or 5 000 times.
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probe = [5.0, -3.0];
    let first: f64 = f.score_codisp_stateless(&probe).unwrap().into();
    for _ in 0..5_000 {
        let _ = f.score_codisp_stateless(&probe).unwrap();
    }
    let last: f64 = f.score_codisp_stateless(&probe).unwrap().into();
    assert!(
        (first - last).abs() < 1e-12,
        "stateless codisp drifted: first={first} last={last}"
    );
}

#[test]
fn score_codisp_many_empty_input() {
    let mut f = small_forest();
    for _ in 0..50 {
        f.update([0.1, 0.2]).unwrap();
    }
    let out = f.score_codisp_many(&[]).unwrap();
    assert_eq!(out.len(), 0);
}

#[test]
fn score_codisp_many_returns_one_score_per_probe() {
    let mut f = small_forest();
    for i in 0..200 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v + 0.5]).unwrap();
    }
    let probes = [[0.5, 1.0], [5.0, -3.0], [0.2, 0.7]];
    let scores = f.score_codisp_many(&probes).unwrap();
    assert_eq!(scores.len(), 3);
    for s in &scores {
        let v: f64 = (*s).into();
        assert!(v.is_finite() && v >= 0.0);
    }
}

#[test]
fn score_codisp_many_rejects_nan() {
    let mut f = small_forest();
    for _ in 0..50 {
        f.update([0.1, 0.2]).unwrap();
    }
    let err = f
        .score_codisp_many(&[[0.0, 0.0], [f64::NAN, 0.0]])
        .unwrap_err();
    assert!(matches!(err, RcfError::NaNValue));
}

#[test]
fn score_and_attribution_rejects_empty_forest() {
    let f = small_forest();
    assert!(matches!(
        f.score_and_attribution(&[0.0, 0.0]).unwrap_err(),
        RcfError::EmptyForest
    ));
}

#[test]
fn score_and_attribution_rejects_nan() {
    let mut f = small_forest();
    for _ in 0..10 {
        f.update([0.1, 0.2]).unwrap();
    }
    assert!(matches!(
        f.score_and_attribution(&[f64::NAN, 0.0]).unwrap_err(),
        RcfError::NaNValue
    ));
}

#[test]
fn score_with_confidence_rejects_empty_forest() {
    let f = small_forest();
    assert!(matches!(
        f.score_with_confidence(&[0.0, 0.0]).unwrap_err(),
        RcfError::EmptyForest
    ));
}

#[test]
fn score_with_confidence_rejects_nan_input() {
    let mut f = small_forest();
    for _ in 0..10 {
        f.update([0.1, 0.2]).unwrap();
    }
    assert!(matches!(
        f.score_with_confidence(&[f64::NAN, 0.0]).unwrap_err(),
        RcfError::NaNValue
    ));
}

#[test]
fn outlier_scores_higher_than_cluster_member() {
    let mut f = ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(64)
        .seed(7)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    for _ in 0..200 {
        let p = [rng.random::<f64>() * 0.1, rng.random::<f64>() * 0.1];
        f.update(p).unwrap();
    }
    let cluster_score: f64 = f.score(&[0.05, 0.05]).unwrap().into();
    let outlier_score: f64 = f.score(&[10.0, 10.0]).unwrap().into();
    assert!(
        outlier_score > cluster_score,
        "outlier {outlier_score} not > cluster {cluster_score}"
    );
}

#[test]
fn attribution_dim_matches_config() {
    let mut f = ForestBuilder::<4>::new()
        .num_trees(50)
        .sample_size(32)
        .seed(2026)
        .build()
        .unwrap();
    for i in 0..100 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64 * 0.01;
        f.update([v, v, v, v]).unwrap();
    }
    let di = f.attribution(&[0.5, 0.5, 0.5, 0.5]).unwrap();
    assert_eq!(di.dim(), 4);
}

#[test]
fn attribution_empty_forest_returns_err() {
    let f = small_forest();
    assert!(matches!(
        f.attribution(&[0.0, 0.0]).unwrap_err(),
        RcfError::EmptyForest
    ));
}

#[test]
fn deterministic_under_fixed_seed() {
    fn build_and_score(seed: u64) -> f64 {
        let mut f = ForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(16)
            .seed(seed)
            .build()
            .unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..100 {
            f.update([rng.random::<f64>(), rng.random::<f64>()])
                .unwrap();
        }
        f.score(&[5.0, 5.0]).unwrap().into()
    }
    let s1 = build_and_score(2026);
    let s2 = build_and_score(2026);
    assert_eq!(s1, s2);
}

#[test]
fn memory_estimate_within_16mb_at_default_config() {
    let mut f = ForestBuilder::<16>::new().seed(1).build().unwrap();
    for i in 0..(100 * 256) {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64;
        f.update([v; 16]).unwrap();
    }
    let bytes = f.memory_estimate();
    // The node arenas alone are 100 trees of 256 slots, each slot an
    // internal record, its 16-dimension box, a leaf record and two
    // free-list entries.
    let nodes = 100 * crate::tree::NodeStore::<16>::heap_bytes_for(256);
    assert!(bytes > nodes, "memory_estimate = {bytes}");
    assert!(bytes < 16 * 1024 * 1024, "memory_estimate = {bytes}");
}

#[test]
fn sub_f32_ulp_points_insert_without_error() {
    // Points separated by far less than an `f32` ULP near 1.0
    // (`f32` ULP ≈ 6e-8). Under the default `f64` cut every point is
    // distinct and gets isolated; under `packed-cut` the `f32` cut
    // cannot separate them so they collapse onto one leaf as
    // duplicates. Either way `update` must succeed - never surface
    // the "leaf reached without isolation" invariant error.
    let mut f = ForestBuilder::<4>::new().seed(7).build().unwrap();
    for i in 0..512 {
        #[allow(clippy::cast_precision_loss)]
        let v = 1.0 + (i as f64) * 1e-10;
        f.update([v, v, v, v]).unwrap();
    }
    // A clearly out-of-distribution probe still scores finite - the
    // forest stayed well-formed through the near-duplicate stream.
    let s = f.score(&[1000.0, 1000.0, 1000.0, 1000.0]).unwrap();
    assert!(f64::from(s).is_finite());
}

#[test]
fn point_store_capacity_stays_bounded() {
    let mut f = small_forest();
    for i in 0..1000 {
        #[allow(clippy::cast_precision_loss)]
        let v = i as f64;
        f.update([v, v]).unwrap();
    }
    let live = f.point_store().live_count();
    assert!(live <= f.num_trees() * f.sample_size());
}
