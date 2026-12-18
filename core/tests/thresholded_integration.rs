#![allow(clippy::unwrap_used, clippy::panic)]
//! End-to-end behaviour of the adaptive threshold layer.
//!
//! Asserts the properties that callers rely on:
//!
//! 1. Warmup: the detector never fires before `min_observations`.
//! 2. Steady state: a noisy baseline does not fire on its own noise
//!    once the threshold has adapted.
//! 3. Outlier detection: a point far outside the baseline fires with
//!    a high grade.
//! 4. Threshold drift: when the score distribution shifts upward, the
//!    adaptive threshold tracks it so the detector does not produce
//!    a sustained alarm.
//! 5. Learning policy: under `AnomalyLearning::Withhold` a shifted
//!    cluster keeps firing for the whole withheld run where the
//!    default policy absorbs it sooner, a burst shorter than the run
//!    leaves the baseline and the threshold untouched, and a lasting
//!    regime change is learned once the run is exhausted.

#![allow(clippy::cast_precision_loss)] // Tests cast small bounded counters.

use anomstream_core::{AnomalyLearning, ThresholdedForest, ThresholdedForestBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn noisy_point(rng: &mut ChaCha8Rng) -> [f64; 4] {
    [
        rng.random::<f64>() * 0.1,
        rng.random::<f64>() * 0.1,
        rng.random::<f64>() * 0.1,
        rng.random::<f64>() * 0.1,
    ]
}

#[test]
fn warmup_never_fires_before_min_observations() {
    let mut d = ThresholdedForestBuilder::<4>::new()
        .num_trees(50)
        .sample_size(64)
        .min_observations(64)
        .seed(1)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for _ in 0..40 {
        let v = d.process(noisy_point(&mut rng)).unwrap();
        assert!(!v.is_anomaly(), "fired during warmup: grade={}", v.grade());
        assert!(!v.ready());
    }
}

#[test]
fn noisy_baseline_does_not_fire_in_steady_state() {
    let mut d = ThresholdedForestBuilder::<4>::new()
        .num_trees(100)
        .sample_size(128)
        .z_factor(3.0)
        .min_observations(64)
        .min_threshold(0.5)
        .seed(2)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(2);

    // Warm the detector on 512 noisy baseline points.
    for _ in 0..512 {
        d.process(noisy_point(&mut rng)).unwrap();
    }

    // Probe the next 200 baseline points. Very few should fire.
    let mut fires = 0_u32;
    for _ in 0..200 {
        let v = d.process(noisy_point(&mut rng)).unwrap();
        if v.is_anomaly() {
            fires += 1;
        }
    }
    // z=3 on a Gaussian-ish stream: far less than 5% false-positive.
    assert!(fires < 20, "baseline fired too often: {fires}/200");
}

#[test]
fn outlier_fires_with_non_zero_grade() {
    let mut d = ThresholdedForestBuilder::<4>::new()
        .num_trees(100)
        .sample_size(128)
        .z_factor(3.0)
        .min_observations(32)
        .min_threshold(0.1)
        .seed(3)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    for _ in 0..512 {
        d.process(noisy_point(&mut rng)).unwrap();
    }
    let outlier = d.process([50.0, 50.0, 50.0, 50.0]).unwrap();
    assert!(outlier.ready());
    assert!(
        outlier.is_anomaly(),
        "outlier did not fire: score={} threshold={} grade={}",
        outlier.score(),
        outlier.threshold(),
        outlier.grade(),
    );
    assert!(outlier.grade() > 0.0);
    assert!(f64::from(outlier.score()) > outlier.threshold());
}

#[test]
fn score_only_does_not_train() {
    let mut d = ThresholdedForestBuilder::<4>::new()
        .num_trees(50)
        .sample_size(64)
        .min_observations(16)
        .seed(4)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    for _ in 0..128 {
        d.process(noisy_point(&mut rng)).unwrap();
    }
    let obs_before = d.stats().observations();
    let updates_before = d.forest().updates_seen();

    for _ in 0..50 {
        let _ = d.score_only(&[10.0, 10.0, 10.0, 10.0]).unwrap();
    }

    assert_eq!(d.stats().observations(), obs_before);
    assert_eq!(d.forest().updates_seen(), updates_before);
}

#[test]
fn threshold_adapts_to_shifted_distribution() {
    let mut d = ThresholdedForestBuilder::<4>::new()
        .num_trees(100)
        .sample_size(128)
        .z_factor(3.0)
        .min_observations(64)
        .min_threshold(0.1)
        .score_decay(0.05)
        .seed(5)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(5);

    // Phase 1: tight cluster near origin.
    for _ in 0..512 {
        d.process(noisy_point(&mut rng)).unwrap();
    }
    let threshold_phase1 = d.current_threshold();

    // Phase 2: the distribution shifts to a cluster fifty times
    // wider. The first points fire, then the reservoir absorbs the
    // new cluster. The score is scale-free, so the baseline the
    // threshold tracks comes back to where it was instead of staying
    // inflated by the burst.
    let mut fires_phase2 = 0_u32;
    for _ in 0..1024 {
        let p = [
            rng.random::<f64>() * 5.0,
            rng.random::<f64>() * 5.0,
            rng.random::<f64>() * 5.0,
            rng.random::<f64>() * 5.0,
        ];
        let v = d.process(p).unwrap();
        if v.is_anomaly() {
            fires_phase2 += 1;
        }
    }
    let threshold_phase2 = d.current_threshold();

    assert!(
        (threshold_phase2 - threshold_phase1).abs() < 0.2 * threshold_phase1,
        "threshold did not settle back: before={threshold_phase1} after={threshold_phase2}"
    );
    // After the drift has been absorbed, the tail of phase 2 should
    // fire much less often than the head. Not worth pinning a tight
    // number - just confirm we did not sustain an alarm for the full
    // run (which would indicate broken adaptation).
    assert!(
        fires_phase2 < 300,
        "detector never recovered from drift: {fires_phase2}/1024 fired"
    );
}

/// Same width as [`noisy_point`], shifted far outside the baseline.
fn shifted_point(rng: &mut ChaCha8Rng) -> [f64; 4] {
    noisy_point(rng).map(|v| v + 50.0)
}

/// A detector warmed on 512 baseline points under `policy` and left
/// outside any withheld run, with the generator that keeps producing
/// its baseline.
fn warmed(policy: AnomalyLearning, score_decay: f64) -> (ThresholdedForest<4>, ChaCha8Rng) {
    let mut d = ThresholdedForestBuilder::<4>::new()
        .num_trees(100)
        .sample_size(128)
        .z_factor(3.0)
        .min_observations(32)
        .min_threshold(0.1)
        .score_decay(score_decay)
        .anomaly_learning(policy)
        .seed(3)
        .build()
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    for _ in 0..512 {
        d.process(noisy_point(&mut rng)).unwrap();
    }
    settle(&mut d, &mut rng);
    (d, rng)
}

/// Feed baseline points until one is not graded anomalous, which ends
/// any withheld run.
fn settle(d: &mut ThresholdedForest<4>, rng: &mut ChaCha8Rng) {
    for _ in 0..256 {
        if !d.process(noisy_point(rng)).unwrap().is_anomaly() {
            return;
        }
    }
    panic!("the baseline never stopped grading anomalous");
}

#[test]
fn withhold_keeps_a_shifted_cluster_flagged_where_always_absorbs_it() {
    const RUN: u32 = 48;

    let fires = |policy: AnomalyLearning| {
        let (mut d, _) = warmed(policy, 0.05);
        let updates_before = d.forest().updates_seen();
        let mut cluster = ChaCha8Rng::seed_from_u64(11);
        let mut fired = 0_u32;
        for _ in 0..RUN {
            if d.process(shifted_point(&mut cluster)).unwrap().is_anomaly() {
                fired += 1;
            }
        }
        (
            fired,
            d.forest().updates_seen() - updates_before,
            d.withheld_run(),
        )
    };

    let (withheld_fires, withheld_updates, run) = fires(AnomalyLearning::Withhold {
        max_consecutive: RUN,
    });
    assert_eq!(
        withheld_fires, RUN,
        "the cluster stopped firing inside the withheld run"
    );
    assert_eq!(withheld_updates, 0, "a withheld point reached the forest");
    assert_eq!(run, RUN);

    // The default policy folds every cluster score into the running
    // statistics and every cluster point into the reservoirs, so the
    // threshold overtakes the cluster within a few points.
    let (always_fires, always_updates, run) = fires(AnomalyLearning::Always);
    assert_eq!(always_updates, u64::from(RUN));
    assert_eq!(run, 0);
    assert!(always_fires >= 1, "the shifted cluster never fired");
    assert!(
        always_fires < RUN / 2,
        "the default policy kept firing: {always_fires}/{RUN}"
    );
}

#[test]
fn withhold_leaves_the_baseline_untouched_by_a_short_burst() {
    let (mut d, mut rng) = warmed(
        AnomalyLearning::Withhold {
            max_consecutive: 16,
        },
        0.01,
    );
    let burst_point = [50.0, 50.0, 50.0, 50.0];
    let baseline_probe = [0.05, 0.05, 0.05, 0.05];

    let updates = d.forest().updates_seen();
    let observations = d.stats().observations();
    let threshold = d.current_threshold();
    let burst_score = f64::from(d.score_only(&burst_point).unwrap().score());
    let probe_score = f64::from(d.score_only(&baseline_probe).unwrap().score());

    // A burst half as long as the run the policy tolerates.
    for _ in 0..8 {
        let (idx, verdict) = d.process_indexed(burst_point).unwrap();
        assert!(verdict.is_anomaly());
        assert_eq!(idx, None);
    }
    assert_eq!(d.withheld_run(), 8);

    // Nothing the burst touched: same forest, same statistics, same
    // threshold, and both probes score as they did before it.
    assert_eq!(d.forest().updates_seen(), updates);
    assert_eq!(d.stats().observations(), observations);
    assert_eq!(d.current_threshold().to_bits(), threshold.to_bits());
    let burst_after = f64::from(d.score_only(&burst_point).unwrap().score());
    let probe_after = f64::from(d.score_only(&baseline_probe).unwrap().score());
    assert!((burst_after - burst_score).abs() < 1e-9);
    assert!((probe_after - probe_score).abs() < 1e-9);

    // Normal traffic resumes: the run ends and learning carries on.
    settle(&mut d, &mut rng);
    assert_eq!(d.withheld_run(), 0);
    assert!(d.forest().updates_seen() > updates);
}

#[test]
fn withhold_eventually_learns_a_lasting_regime_change() {
    const RUN: u32 = 32;
    let (mut d, _) = warmed(
        AnomalyLearning::Withhold {
            max_consecutive: RUN,
        },
        0.01,
    );
    let centre = [50.05, 50.05, 50.05, 50.05];
    let score_before = f64::from(d.score_only(&centre).unwrap().score());
    let updates = d.forest().updates_seen();
    let mut cluster = ChaCha8Rng::seed_from_u64(13);

    // The whole run fires and none of it is learned.
    for i in 0..RUN {
        let v = d.process(shifted_point(&mut cluster)).unwrap();
        assert!(v.is_anomaly(), "point {i} of the new regime did not fire");
    }
    assert_eq!(d.forest().updates_seen(), updates);

    // Past the run the regime is learned, whatever its verdict.
    let _ = d.process(shifted_point(&mut cluster)).unwrap();
    assert_eq!(d.forest().updates_seen(), updates + 1);

    let mut tail_fires = 0_u32;
    for i in 0..2_000_u32 {
        let v = d.process(shifted_point(&mut cluster)).unwrap();
        if i >= 1_744 && v.is_anomaly() {
            tail_fires += 1;
        }
    }

    // The new regime now fills the reservoirs: its centre scores
    // lower than when it was an outlier, and the detector no longer
    // holds a sustained alarm on it.
    let score_after = f64::from(d.score_only(&centre).unwrap().score());
    assert!(
        score_after < score_before,
        "the regime was never absorbed: before={score_before} after={score_after}"
    );
    assert!(
        tail_fires < 128,
        "sustained alarm after the regime change: {tail_fires}/256 fired"
    );
}

#[cfg(feature = "postcard")]
#[test]
fn withheld_run_survives_a_snapshot() {
    let (mut d, _) = warmed(AnomalyLearning::Withhold { max_consecutive: 4 }, 0.01);
    let outlier = [50.0, 50.0, 50.0, 50.0];
    for _ in 0..3 {
        assert!(d.process(outlier).unwrap().is_anomaly());
    }
    assert_eq!(d.withheld_run(), 3);

    let mut back = ThresholdedForest::<4>::from_bytes(&d.to_bytes().unwrap()).unwrap();
    assert_eq!(back.withheld_run(), 3);
    assert_eq!(
        back.thresholded_config().anomaly_learning,
        AnomalyLearning::Withhold { max_consecutive: 4 }
    );

    // One more anomalous point is withheld, the one after is learned:
    // the restored detector resumes the run where it stopped.
    let updates = back.forest().updates_seen();
    assert_eq!(back.process_indexed(outlier).unwrap().0, None);
    assert!(back.process_indexed(outlier).unwrap().0.is_some());
    assert_eq!(back.forest().updates_seen(), updates + 1);
}
