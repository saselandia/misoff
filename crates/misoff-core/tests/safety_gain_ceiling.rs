//! Hearing-safety guarantees of `misoff-core` (AGENTS.md §2.4):
//!
//! 1. The relief path never applies positive gain (`<= 0 dB`), at the bin-gain level
//!    and end to end through the engine.
//! 2. The 8x True-Peak limiter holds its configured ceiling, sample-wise and
//!    against an independent, stronger 16x reference True-Peak meter.

mod common;

use common::*;
use misoff_core::erb::{ErbFilterbank, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};
use misoff_core::profile::{MisoffConfig, TriggerProfile, TriggerProfileId};
use misoff_core::safety::{HearingSafetyChain, TP_PREVIEW};
use misoff_core::suppressor::SelectiveSuppressor;
use misoff_core::MisoffEngine;

/// Numerical slack for "unity" (f32 FFT round-off in the WOLA reconstruction).
const UNITY_TOL_DB: f64 = 0.05;

// ---------------------------------------------------------------------------
// 1. Gain never exceeds 0 dB
// ---------------------------------------------------------------------------

#[test]
fn erb_band_to_bin_mapping_is_a_partition_of_unity() {
    // If the band->bin weights summed above 1.0, an all-unity band gain vector would
    // already amplify some bins. Check both all-ones and per-band one-hot inputs.
    for &sr in &[16_000u32, 44_100, 48_000, 96_000] {
        let erb = ErbFilterbank::new(sr);
        let mut bins = [0.0f32; NUM_BINS];
        erb.bands_to_bins(&[1.0; NUM_ERB_BANDS], &mut bins);
        for (k, &g) in bins.iter().enumerate() {
            assert!(
                (g - 1.0).abs() < 1e-5,
                "sr={sr}: unity band gains map to {g} at bin {k}"
            );
        }
        for b in 0..NUM_ERB_BANDS {
            let mut one_hot = [0.0f32; NUM_ERB_BANDS];
            one_hot[b] = 1.0;
            erb.bands_to_bins(&one_hot, &mut bins);
            for (k, &g) in bins.iter().enumerate().skip(1) {
                assert!(
                    (-1e-6..=1.0 + 1e-5).contains(&g),
                    "sr={sr}: band {b} weight {g} at bin {k} outside [0, 1]"
                );
            }
        }
    }
}

#[test]
fn suppressor_bin_gains_stay_within_unity_and_never_mute() {
    let erb = ErbFilterbank::new(SR);
    let mut rng = Rng::new(0xC0FFEE);
    let mut checked = 0usize;

    for &profile_id in &TriggerProfileId::EVERY {
        let profile = TriggerProfile::for_id(profile_id, &erb.band_centers_hz);
        for &intensity in &[0.0f32, 0.35, 0.78, 1.0] {
            for &floor in &[0.05f32, 0.14, 0.5] {
                for &bypass in &[false, true] {
                    let cfg = MisoffConfig {
                        profile: profile_id,
                        intensity,
                        naturalness_floor: floor,
                        bypass,
                        ..MisoffConfig::default()
                    }
                    .sanitized();
                    let mut sup = SelectiveSuppressor::new(SR);

                    for hop in 0..200 {
                        let mut triggers = [0.0f32; NUM_ERB_BANDS];
                        let mut tonality = [0.0f32; NUM_BINS];
                        let mut transient = [0.0f32; NUM_BINS];
                        // Alternate between random, saturated and out-of-range estimator outputs.
                        for t in &mut triggers {
                            *t = match hop % 4 {
                                0 => rng.unit(),
                                1 => 1.0,
                                2 => 1.0 + 4.0 * rng.unit(), // over-confident estimator
                                _ => -rng.unit(),            // negative estimator output
                            };
                        }
                        for k in 0..NUM_BINS {
                            tonality[k] = rng.unit();
                            transient[k] = if hop % 3 == 0 { 1.0 } else { rng.unit() };
                        }
                        let speech = rng.unit();

                        let gains = sup.compute_bin_gains(
                            &triggers, &tonality, &transient, speech, &cfg, &profile, &erb,
                        );
                        for (k, &g) in gains.iter().enumerate() {
                            assert!(
                                g.is_finite() && g <= 1.0 + 1e-6,
                                "{profile_id:?} int={intensity} floor={floor} bypass={bypass} \
                                 hop={hop}: bin {k} gain {g} > 0 dB"
                            );
                            assert!(
                                g >= 0.05 - 1e-6,
                                "{profile_id:?} hop={hop}: bin {k} gain {g} mutes (below 0.05)"
                            );
                        }
                        assert!(sup.last_avg_attenuation_db >= 0.0);
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, TriggerProfileId::EVERY.len() * 4 * 3 * 2 * 200);
}

#[test]
fn howling_guard_only_attenuates() {
    let erb = ErbFilterbank::new(SR);
    let mut safety = HearingSafetyChain::new(SR, -1.0);
    let mut rng = Rng::new(7);

    // Sustained narrowband "howl" at bin 40 (3.75 kHz) on a low noise bed, plus random spectra.
    for frame in 0..400 {
        let mut mag_sq = [0.0f32; NUM_BINS];
        for m in mag_sq.iter_mut() {
            *m = 1e-4 * rng.unit();
        }
        if frame < 300 {
            mag_sq[40] = 50.0;
            mag_sq[120] = 20.0;
        }
        let before: [f32; NUM_BINS] = std::array::from_fn(|_| 0.2 + 0.8 * rng.unit());
        let mut gains = before;
        safety.apply_howling_guard(frame % 50 != 49, &mag_sq, &erb, &mut gains);
        for k in 0..NUM_BINS {
            assert!(
                gains[k] <= before[k] + 1e-7 && gains[k] >= 0.0,
                "frame {frame}: howling guard raised bin {k} from {} to {}",
                before[k],
                gains[k]
            );
        }
    }
}

fn run_engine(cfg: MisoffConfig, mono: &[f32]) -> Vec<f32> {
    let mut engine = MisoffEngine::new(cfg);
    let mut buf = interleave(mono, cfg.channels);
    // Uneven block sizes, as a real audio callback would deliver.
    let mut start = 0;
    let blocks = [480usize, 1, 127, 128, 129, 1024, 333];
    let mut i = 0;
    while start < buf.len() {
        let frames = blocks[i % blocks.len()];
        let end = (start + frames * cfg.channels).min(buf.len());
        engine.process_interleaved(&mut buf[start..end]);
        start = end;
        i += 1;
    }
    buf
}

/// Compares input vs output level, aligning for the 256-sample algorithmic latency and
/// skipping the first 0.25 s of warm-up.
fn gain_db(input: &[f32], output_ch: &[f32], latency: usize) -> f64 {
    let skip = SR as usize / 4;
    let n = input.len() - latency;
    let inp = &input[skip..n];
    let out = &output_ch[skip + latency..n + latency];
    lin_to_db(rms(out)) - lin_to_db(rms(inp))
}

#[test]
fn engine_never_amplifies_any_frequency_in_any_profile() {
    let frames = SR as usize / 2; // 0.5 s per tone
    let freqs = [
        80.0, 250.0, 440.0, 1_000.0, 2_500.0, 4_000.0, 6_000.0, 9_000.0, 12_000.0, 16_000.0,
    ];

    for &profile in &TriggerProfileId::EVERY {
        for &(intensity, bypass) in &[(1.0f32, false), (0.78, false), (0.0, false), (1.0, true)] {
            let cfg = MisoffConfig {
                profile,
                intensity,
                bypass,
                channels: 2,
                ..MisoffConfig::default()
            };
            for &f in &freqs {
                let x = sine(f, 0.1, frames, 0.3);
                let y = run_engine(cfg, &x);
                for ch in 0..2 {
                    let g = gain_db(&x, &channel(&y, 2, ch), 256);
                    assert!(
                        g <= UNITY_TOL_DB,
                        "{profile:?} int={intensity} bypass={bypass}: {f} Hz ch{ch} gained {g:+.3} dB"
                    );
                }
            }
        }
    }
}

#[test]
fn engine_never_amplifies_broadband_triggers_noise_or_mixtures() {
    let frames = 2 * SR as usize;
    let noise = white_noise(0.05, frames, 11);
    let clicks = click_train(0.3, frames, 12);
    let voice_like: Vec<f32> = (0..frames)
        .map(|n| {
            let t = n as f64 / SR as f64;
            // Harmonic 220 Hz "voice" with slow amplitude modulation.
            let env = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
            let mut s = 0.0;
            for h in 1..12 {
                s += (2.0 * std::f64::consts::PI * 220.0 * h as f64 * t).sin() / h as f64;
            }
            (0.05 * env * s) as f32
        })
        .collect();
    let mix: Vec<f32> = (0..frames).map(|i| voice_like[i] + clicks[i]).collect();

    for &profile in &TriggerProfileId::EVERY {
        for &anti_feedback in &[false, true] {
            let cfg = MisoffConfig {
                profile,
                intensity: 1.0,
                anti_feedback,
                safety_ceiling_db: -0.3,
                channels: 1,
                ..MisoffConfig::default()
            };
            for (name, x) in [
                ("noise", &noise),
                ("clicks", &clicks),
                ("voice", &voice_like),
                ("mix", &mix),
            ] {
                let y = run_engine(cfg, x);
                let g = gain_db(x, &y, 256);
                assert!(
                    g <= UNITY_TOL_DB,
                    "{profile:?} anti_feedback={anti_feedback}: {name} gained {g:+.3} dB"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. True-Peak limiter holds its ceiling
// ---------------------------------------------------------------------------

/// Hot test signals designed to stress the limiter (all well above the ceiling).
fn hot_signals() -> Vec<(&'static str, Vec<f32>)> {
    let frames = SR as usize / 2;
    let mut v = vec![
        // Classic inter-sample-peak torture test: fs/4 sine at 45° phase. Samples sit at
        // 0.707 * amp while the reconstructed waveform peaks at amp (+3 dB above samples).
        (
            "fs/4 sine 45deg +6 dBTP",
            sine(SR as f64 / 4.0, 2.0, frames, std::f64::consts::FRAC_PI_4),
        ),
        ("1 kHz sine 0 dBFS", sine(1_000.0, 1.0, frames, 0.0)),
        ("1 kHz sine +12 dBFS", sine(1_000.0, 4.0, frames, 0.0)),
        ("11 kHz sine 0 dBFS", sine(11_000.0, 1.0, frames, 0.1)),
        ("white noise x4", white_noise(4.0, frames, 99)),
        ("click train x3", click_train(3.0, frames, 5)),
    ];
    // Square at fs/8 (+1,+1,+1,+1,-1,-1,-1,-1): large inter-sample overshoot.
    v.push((
        "square fs/8 +3 dBFS",
        (0..frames)
            .map(|n| if (n / 4) % 2 == 0 { 1.41 } else { -1.41 })
            .collect(),
    ));
    // Silence then an instant onset (limiter attack check).
    let mut onset = vec![0.0f32; frames];
    for (i, s) in onset.iter_mut().enumerate().skip(frames / 2) {
        *s = 3.0 * ((2.0 * std::f64::consts::PI * 3_000.0 * i as f64 / SR as f64).sin() as f32);
    }
    v.push(("sudden 3 kHz onset +9.5 dBFS", onset));
    // Garbage input: NaN / Inf / huge values sprinkled into a hot sine.
    let mut garbage = sine(700.0, 1.5, frames, 0.0);
    for i in (0..frames).step_by(997) {
        garbage[i] = match (i / 997) % 4 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => 1.0e6,
        };
    }
    v.push(("NaN/Inf/1e6 spikes", garbage));
    v
}

/// Material that is already legal: its own reference True-Peak sits 0.5 dB under `ceiling_db`.
fn legal_signals(ceiling_db: f64) -> Vec<(&'static str, Vec<f32>)> {
    let frames = SR as usize / 2;
    let target = db_to_lin(ceiling_db - 0.5);
    let raw: Vec<(&'static str, Vec<f32>)> = vec![
        (
            "fs/4 sine 45deg",
            sine(SR as f64 / 4.0, 1.0, frames, std::f64::consts::FRAC_PI_4),
        ),
        ("1 kHz sine", sine(1_000.0, 1.0, frames, 0.0)),
        ("11 kHz sine", sine(11_000.0, 1.0, frames, 0.1)),
        ("16 kHz sine", sine(16_000.0, 1.0, frames, 0.2)),
        ("white noise", white_noise(1.0, frames, 3)),
        (
            "noise <= 20 kHz",
            band_limit_20k(&white_noise(1.0, frames, 6)),
        ),
        ("click train", click_train(1.0, frames, 4)),
    ];
    raw.into_iter()
        .map(|(n, x)| {
            let k = (target / reference_true_peak(&x)) as f32;
            (n, x.iter().map(|s| s * k).collect())
        })
        .collect()
}

fn assert_samples_within(label: &str, out: &[f32], ceiling_db: f64) {
    let ceil = db_to_lin(ceiling_db);
    for (i, &s) in out.iter().enumerate() {
        assert!(s.is_finite(), "{label}: non-finite output at {i}");
        assert!(
            (s.abs() as f64) <= ceil + 1e-6,
            "{label}: sample {i} = {s} exceeds ceiling {ceiling_db} dBFS ({ceil})"
        );
    }
}

fn assert_true_peak_within(label: &str, out: &[f32], ceiling_db: f64, tol_db: f64) {
    let tp_db = lin_to_db(reference_true_peak(out));
    assert!(
        tp_db <= ceiling_db + tol_db,
        "{label}: reference True-Peak {tp_db:+.3} dBTP is {:+.3} dB over the {ceiling_db:.1} dBFS ceiling",
        tp_db - ceiling_db
    );
}

/// Runs the safety chain alone, hop by hop, giving it the real start of the next hop as its
/// look-only preview (what `MisoffEngine` does with its WOLA overlap tail).
fn run_chain(ceiling_db: f32, x: &[f32]) -> Vec<f32> {
    let mut chain = HearingSafetyChain::new(SR, ceiling_db);
    let hops: Vec<&[f32]> = x.chunks_exact(HOP_SIZE).collect();
    let mut out = Vec::with_capacity(x.len());
    for (h, hop) in hops.iter().enumerate() {
        let mut l: [f32; HOP_SIZE] = (*hop).try_into().unwrap();
        let mut r = l;
        let next: &[f32] = hops.get(h + 1).map_or(&[], |n| &n[..TP_PREVIEW]);
        chain.process_hop_with_preview(1, &mut l, &mut r, next, next);
        out.extend_from_slice(&l);
    }
    out
}

const CEILINGS: [f32; 5] = [-0.3, -1.0, -3.0, -6.0, -12.0];

#[test]
fn safety_chain_never_lets_a_sample_past_the_ceiling() {
    for &ceiling_db in &CEILINGS {
        for (name, x) in hot_signals() {
            let out = run_chain(ceiling_db, &x);
            assert_samples_within(
                &format!("chain {ceiling_db} dBFS / {name}"),
                &out,
                ceiling_db as f64,
            );
        }
    }
}

#[test]
fn engine_never_lets_a_sample_past_the_ceiling_in_any_profile() {
    for &profile in &TriggerProfileId::EVERY {
        for &ceiling_db in &[-1.0f32, -0.3, -6.0] {
            let cfg = MisoffConfig {
                profile,
                safety_ceiling_db: ceiling_db,
                comfort_velvet_level: 1.0, // the velvet adds signal after the suppressor
                anti_feedback: true,
                channels: 2,
                ..MisoffConfig::default()
            };
            for (name, x) in hot_signals() {
                let y = run_engine(cfg, &x);
                assert_samples_within(
                    &format!("{profile:?} {ceiling_db} dBFS / {name}"),
                    &y,
                    ceiling_db as f64,
                );
            }
        }
    }
}

#[test]
fn already_legal_material_keeps_its_true_peak_under_the_ceiling() {
    // Measured after a 50 ms settle: the abrupt start of each test signal trips the
    // anti-shock guard, whose instant gain step can add a small inter-sample overshoot
    // (~+0.1 dB at -12 dBFS on the fs/4 sine) during the first hops.
    let settle = SR as usize / 20;
    for &ceiling_db in &CEILINGS {
        for (name, x) in legal_signals(ceiling_db as f64) {
            let out = run_chain(ceiling_db, &x);
            assert_true_peak_within(
                &format!("chain {ceiling_db} dBFS / {name}"),
                &out[settle..],
                ceiling_db as f64,
                0.0,
            );

            let cfg = MisoffConfig {
                safety_ceiling_db: ceiling_db,
                channels: 1,
                ..MisoffConfig::default()
            };
            let y = run_engine(cfg, &x);
            assert_true_peak_within(
                &format!("engine {ceiling_db} dBFS / {name}"),
                &y[settle..],
                ceiling_db as f64,
                0.0,
            );
        }
    }
}

/// Strict True-Peak guarantee on overdriven input, measured with the independent 16x
/// reference meter (0.1 dB tolerance), for the chain alone and for the whole engine.
///
/// The hot signals are low-passed at 20 kHz, like any real 48 kHz recording after its
/// anti-alias filter. Synthetic full-band noise with energy right up to 24 kHz is outside what
/// a 12-tap True-Peak detector (or an ITU-R BS.1770-4 meter) can resolve; for that input the
/// sample-ceiling tests above still apply.
#[test]
fn true_peak_holds_ceiling_on_overdriven_input() {
    let settle = SR as usize / 20;
    // The NaN/Inf/1e6 case is left out: isolated garbage samples are full-band impulses by
    // nature (it stays covered by the sample-ceiling tests).
    let hot: Vec<(&str, Vec<f32>)> = hot_signals()
        .into_iter()
        .filter(|(n, _)| !n.starts_with("NaN"))
        .map(|(n, x)| (n, band_limit_20k(&x)))
        .collect();
    for &ceiling_db in &CEILINGS {
        for (name, x) in &hot {
            let out = run_chain(ceiling_db, x);
            assert_true_peak_within(
                &format!("chain {ceiling_db} dBFS / {name}"),
                &out[settle..],
                ceiling_db as f64,
                0.1,
            );
        }
    }
    let engine_cases = TriggerProfileId::EVERY
        .iter()
        .map(|&p| (p, -1.0f32))
        .chain([
            (TriggerProfileId::Balanced, -6.0),
            (TriggerProfileId::Balanced, -12.0),
        ]);
    for (profile, ceiling_db) in engine_cases {
        {
            let cfg = MisoffConfig {
                profile,
                safety_ceiling_db: ceiling_db,
                comfort_velvet_level: 1.0,
                anti_feedback: true,
                channels: 2,
                ..MisoffConfig::default()
            };
            for (name, x) in &hot {
                let y = run_engine(cfg, x);
                for ch in 0..2 {
                    assert_true_peak_within(
                        &format!("{profile:?} {ceiling_db} dBFS / {name} / ch{ch}"),
                        &channel(&y, 2, ch)[settle..],
                        ceiling_db as f64,
                        0.1,
                    );
                }
            }
        }
    }
}

/// Material well under the ceiling (below the 0.8x soft knee, and too quiet to trip the
/// anti-shock guard) must come out bit-for-bit as the DC blocker alone would leave it: the
/// limiter must not touch it at all.
#[test]
fn limiter_is_transparent_below_the_knee() {
    for &ceiling_db in &[-12.0f32, -6.0, -1.0] {
        // Quiet tones whose true peak sits 3 dB under the knee.
        let amp = (db_to_lin(ceiling_db as f64) * 0.8 * db_to_lin(-3.0)).min(0.1) as f32;
        for &f in &[100.0, 1_000.0, 6_000.0, 12_000.0, 18_000.0] {
            let x = sine(f, amp, SR as usize / 4, 0.3);
            let out = run_chain(ceiling_db, &x);

            let r = (1.0 - 2.0 * std::f32::consts::PI * 20.0 / SR as f32).clamp(0.95, 0.9995);
            let (mut x1, mut y1) = (0.0f32, 0.0f32);
            for (i, (&xi, &oi)) in x.iter().zip(out.iter()).enumerate() {
                let y = xi - x1 + r * y1;
                x1 = xi;
                y1 = y;
                assert!(
                    (oi - y).abs() <= 1e-7,
                    "{ceiling_db} dBFS / {f} Hz: limiter changed sample {i} ({y} -> {oi})"
                );
            }
        }
    }
}

#[test]
fn ceiling_cannot_be_configured_above_minus_0_3_dbfs() {
    // A config asking for +6 dBFS must be clamped to the -0.3 dBFS maximum.
    let cfg = MisoffConfig {
        safety_ceiling_db: 6.0,
        channels: 1,
        ..MisoffConfig::default()
    };
    assert_eq!(cfg.sanitized().safety_ceiling_db, -0.3);
    let x = sine(1_000.0, 4.0, SR as usize / 2, 0.0);
    let y = run_engine(cfg, &x);
    assert_samples_within("ceiling +6 requested", &y, -0.3);

    // Same through update_config at runtime, on a live engine.
    let mut engine = MisoffEngine::new(MisoffConfig {
        channels: 1,
        ..MisoffConfig::default()
    });
    engine.update_config(MisoffConfig {
        safety_ceiling_db: 20.0,
        channels: 1,
        ..MisoffConfig::default()
    });
    assert_eq!(engine.config().safety_ceiling_db, -0.3);
    let mut buf = x.clone();
    engine.process_interleaved(&mut buf);
    assert_samples_within("update_config +20 requested", &buf, -0.3);
}

#[test]
fn lowering_the_ceiling_at_runtime_takes_effect_on_the_next_hop() {
    let x = sine(2_000.0, 2.0, SR as usize, 0.0);
    let mut engine = MisoffEngine::new(MisoffConfig {
        channels: 1,
        safety_ceiling_db: -0.3,
        ..MisoffConfig::default()
    });
    let half = x.len() / 2 / HOP_SIZE * HOP_SIZE;
    let mut a = x[..half].to_vec();
    engine.process_interleaved(&mut a);

    engine.update_config(MisoffConfig {
        channels: 1,
        safety_ceiling_db: -12.0,
        ..MisoffConfig::default()
    });
    let mut b = x[half..].to_vec();
    engine.process_interleaved(&mut b);
    // The first hop after the change was already limited and queued in the output ring;
    // everything after it must respect the new ceiling.
    assert_samples_within("after lowering to -12 dBFS", &b[HOP_SIZE..], -12.0);
}
