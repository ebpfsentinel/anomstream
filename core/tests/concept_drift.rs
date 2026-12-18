#![allow(clippy::unwrap_used, clippy::panic)]
//! Concept-drift integration test for [`anomstream_core::RandomCutForest`].
//!
//! A stream that switches from cluster A to cluster B should
//! initially flag cluster B as anomalous, then settle back to
//! baseline once the reservoir refreshes.

#![allow(clippy::cast_precision_loss)]

use anomstream_core::ForestBuilder;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[test]
fn distribution_shift_flagged_then_normalised() {
    const PER_PHASE: usize = 2000;
    let mut rng = ChaCha8Rng::seed_from_u64(2026);

    let mut forest = ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(64)
        // Pin time_decay=0 so drift absorption is driven purely by
        // reservoir refresh - the property this test exercises -
        // independent of the builder's AWS-style `0.1 / sample_size`
        // recency bias, which would change the deterministic
        // sampling trajectory for the seed below.
        .time_decay(0.0)
        .seed(7)
        .build()
        .expect("AWS-conformant config");

    // Phase 1: cluster A near the origin (uniform [-0.05, 0.05]).
    for _ in 0..PER_PHASE {
        let p = [
            <ChaCha8Rng as rand::RngExt>::random::<f64>(&mut rng) * 0.1 - 0.05,
            <ChaCha8Rng as rand::RngExt>::random::<f64>(&mut rng) * 0.1 - 0.05,
        ];
        forest.update(p).expect("update succeeds");
    }

    // Score a fresh cluster-B sample BEFORE we feed any cluster-B
    // points - cluster B should look anomalous to the forest now.
    let probe_b: [f64; 2] = [5.0, 5.0];
    let initial_b: f64 = forest.score(&probe_b).unwrap().into();

    // Phase 2: cluster B around (5, 5). Stream enough points that
    // the reservoir refreshes (PER_PHASE > num_trees × sample_size).
    for _ in 0..PER_PHASE {
        let p = [
            5.0 + <ChaCha8Rng as rand::RngExt>::random::<f64>(&mut rng) * 0.1 - 0.05,
            5.0 + <ChaCha8Rng as rand::RngExt>::random::<f64>(&mut rng) * 0.1 - 0.05,
        ];
        forest.update(p).expect("update succeeds");
    }

    let final_b: f64 = forest.score(&probe_b).unwrap().into();

    // After absorbing cluster B the same probe should score
    // strictly lower than it did before the shift.
    assert!(
        final_b < initial_b,
        "drift not absorbed: initial_b={initial_b}, final_b={final_b}"
    );

    // Without time decay the reservoir is a uniform sample of the
    // whole stream, so it holds both clusters and neither is an
    // anomaly any more: the origin scores like the new cluster, far
    // below what the unseen cluster scored before the shift.
    let probe_a: [f64; 2] = [0.0, 0.0];
    let final_a: f64 = forest.score(&probe_a).unwrap().into();
    assert!(
        final_a < initial_b / 2.0 && final_b < initial_b / 2.0,
        "post-drift: both clusters should be ordinary (a={final_a}, b={final_b}, initial_b={initial_b})"
    );
}
