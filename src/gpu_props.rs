//! Discovery suite: property tests for the GPU reductions selected by `fused_reductions_ok`. Needs a Metal device.

use crate::engine::*;
use crate::gpu_reduce_tests::{mismatch, router_bad, run_ctrl, CtrlCase, Rng};
use crate::metal::*;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use proptest::prelude::*;

thread_local! { static GPU: Gpu = crate::gpu_reduce_tests::gpu(); }

fn scaled(mut c: CtrlCase, su: f32, sm: f32) -> CtrlCase {
    c.u.iter_mut().for_each(|x| *x *= su);
    c.m.iter_mut().for_each(|x| *x *= sm);
    c
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 200, failure_persistence: None, ..ProptestConfig::default() })]

    /// Split path (k_ctrl_apply without its tail, then k_norm) equals the CPU reference for any job count,
    /// any mix of normed / un-normed jobs, input magnitudes from 1e-3 to 1e3, and repeated dispatches that
    /// reuse the same counters.
    #[test]
    fn split_ctrl_matches_reference(seed in any::<u64>(), norms in prop::collection::vec(any::<bool>(), 1..=4),
                                    eu in -3i32..=3, em in -3i32..=3, reps in 1usize..=4) {
        let mut r = Rng(seed);
        let cases: Vec<CtrlCase> = norms.iter().map(|&n| scaled(CtrlCase::random(&mut r, n), 10f32.powi(eu), 10f32.powi(em))).collect();
        let want: Vec<Vec<f32>> = cases.iter().map(|c| c.reference()).collect();
        let got = GPU.with(|g| run_ctrl(g, &cases, reps, false));
        for (rep, jobs) in got.iter().enumerate() {
            for (j, o) in jobs.iter().enumerate() {
                prop_assert!(mismatch(o, &want[j]).is_none(), "rep {rep} job {j} (norm {}): {:?}", norms[j], mismatch(o, &want[j]));
            }
        }
    }

    /// k_topk picks a valid top-TOPK by sigmoid(logit)+bias: distinct indices, none of the unpicked scores above
    /// the lowest picked (up to fast-math sigmoid error), exact ties broken toward the lower expert index, and
    /// weights = normalized sigmoid(logit) * wscale. Logits and biases come from small domains to force ties.
    #[test]
    fn topk_is_a_valid_top_k(lg in prop::collection::vec(prop_oneof![(-4i32..=4).prop_map(|x| x as f32 * 0.5), -6.0f32..6.0], NEXP),
                             bias in prop::collection::vec(prop_oneof![Just(0.0f32), (-2i32..=2).prop_map(|x| x as f32 * 0.25)], NEXP),
                             wscale in 0.5f32..4.0) {
        let (ids, ws) = GPU.with(|g| run_topk(g, &lg, &bias, wscale));
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let score: Vec<f32> = (0..NEXP).map(|e| sig(lg[e]) + bias[e]).collect();
        let mut seen = [false; NEXP];
        for &i in &ids { prop_assert!(i < NEXP && !seen[i], "bad/duplicate id {i} in {ids:?}"); seen[i] = true; }
        let min_pick = ids.iter().map(|&i| score[i]).fold(f32::INFINITY, f32::min);
        for e in 0..NEXP {
            if seen[e] { continue; }
            prop_assert!(score[e] <= min_pick + 1e-5, "expert {e} score {} beats picked min {min_pick} ({ids:?})", score[e]);
            // exact (bit-identical) inputs to a picked expert must lose only to a higher index
            for &i in &ids { if lg[i] == lg[e] && bias[i] == bias[e] { prop_assert!(i < e, "tie {i} vs {e} broke toward the higher index"); } }
        }
        let tot: f32 = ids.iter().map(|&i| sig(lg[i])).sum();
        for (k, &i) in ids.iter().enumerate() {
            let want = sig(lg[i]) / tot * wscale;
            prop_assert!((ws[k] - want).abs() <= 1e-4 * wscale, "weight {k}: {} vs {want}", ws[k]);
        }
    }
}

fn run_topk(gpu: &Gpu, lg: &[f32], bias: &[f32], wscale: f32) -> (Vec<usize>, Vec<f32>) {
    let le32 = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let pb = gpu.buffer_with(&le32(bias));
    let mut a_init = lg.to_vec();
    a_init.resize(NEXP + 2 * TOPK, -1.0);
    let ab = gpu.buffer_with(&le32(&a_init));
    let args = MoeArgs { logits_off: 0, bias_off: 0, sel_off: NEXP as u32, wscale, ..Default::default() };
    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.pso(&gpu.pso("k_topk"));
    e.buf(&pb, 0, 1);
    e.buf(&ab, 0, 2);
    e.bytes(&args, 5);
    e.dispatch((1, 1, 1), 32);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    let out = unsafe { std::slice::from_raw_parts(ab.contents().as_ptr() as *const f32, a_init.len()) };
    ((0..TOPK).map(|k| out[NEXP + k] as usize).collect(), out[NEXP + TOPK..].to_vec())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, failure_persistence: None, ..ProptestConfig::default() })]
    /// Separate k_topk picks the top-k of the logits k_mv actually wrote.
    #[test]
    fn split_router_topk_matches_logits(seed in any::<u64>()) {
        let (bad, checked) = GPU.with(|g| router_bad(g, false, seed, 16));
        prop_assert!(bad == 0, "{bad}/{checked} reps picked the wrong experts");
    }
}
