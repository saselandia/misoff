//! Shared deterministic signal generators and measurement helpers for the
//! hearing-safety integration tests.

#![allow(dead_code)]

use std::f64::consts::PI;

pub const SR: u32 = 48_000;

/// Deterministic xorshift64* generator (no external dependency, reproducible).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in [-1, 1).
    pub fn bipolar(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

pub fn sine(freq_hz: f64, amp: f32, frames: usize, phase: f64) -> Vec<f32> {
    (0..frames)
        .map(|n| amp * (2.0 * PI * freq_hz * n as f64 / SR as f64 + phase).sin() as f32)
        .collect()
}

pub fn white_noise(amp: f32, frames: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..frames).map(|_| amp * rng.bipolar()).collect()
}

/// Sparse wet-click / crunch-like bursts: short exponentially decaying noise grains.
pub fn click_train(amp: f32, frames: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut out = vec![0.0f32; frames];
    let mut pos = 200usize;
    while pos < frames {
        let len = 30 + (rng.unit() * 400.0) as usize;
        for i in 0..len.min(frames - pos) {
            let env = (-(i as f32) / (len as f32 * 0.2)).exp();
            out[pos + i] += amp * env * rng.bipolar();
        }
        pos += 900 + (rng.unit() * 4000.0) as usize;
    }
    out
}

/// Interleaves a mono signal into `channels` identical channels.
pub fn interleave(mono: &[f32], channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(mono.len() * channels);
    for &s in mono {
        for _ in 0..channels {
            out.push(s);
        }
    }
    out
}

pub fn channel(interleaved: &[f32], channels: usize, ch: usize) -> Vec<f32> {
    interleaved
        .iter()
        .skip(ch)
        .step_by(channels)
        .copied()
        .collect()
}

pub fn rms(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / x.len() as f64).sqrt()
}

pub fn lin_to_db(x: f64) -> f64 {
    20.0 * x.max(1e-12).log10()
}

pub fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Independent reference True-Peak meter, deliberately stronger than the engine's own
/// 48-tap 4x estimator: 16x oversampling with a 129-tap-per-phase Kaiser-windowed sinc
/// (computed in f64). Returns the maximum absolute sample or interpolated value (linear).
/// Interpolated points are only taken where the whole kernel fits inside `x`.
pub fn reference_true_peak(x: &[f32]) -> f64 {
    const OS: usize = 16;
    const HALF: isize = 48; // taps on each side of the interpolation point
    let beta = 9.0f64;
    let i0_beta = bessel_i0(beta);

    // Precompute kernels for each fractional phase.
    let mut kernels = vec![[0.0f64; (2 * HALF + 1) as usize]; OS];
    for (p, ker) in kernels.iter_mut().enumerate() {
        let frac = p as f64 / OS as f64;
        for (j, kv) in ker.iter_mut().enumerate() {
            let t = (j as isize - HALF) as f64 - frac;
            let sinc = if t.abs() < 1e-12 {
                1.0
            } else {
                (PI * t).sin() / (PI * t)
            };
            let r = t / (HALF as f64 + 1.0);
            let w = if r.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0(beta * (1.0 - r * r).sqrt()) / i0_beta
            };
            *kv = sinc * w;
        }
    }

    let n = x.len() as isize;
    let mut peak = 0.0f64;
    for i in 0..n {
        peak = peak.max((x[i as usize] as f64).abs());
        // Only interpolate where the kernel has full support: treating samples outside the
        // slice as zeros would add a fake edge discontinuity (Gibbs overshoot) to the reading.
        if i < HALF || i + HALF >= n {
            continue;
        }
        for ker in kernels.iter().skip(1) {
            let mut acc = 0.0f64;
            for (j, &kv) in ker.iter().enumerate() {
                acc += kv * x[(i + j as isize - HALF) as usize] as f64;
            }
            peak = peak.max(acc.abs());
        }
    }
    peak
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x * 0.5;
    for k in 1..50 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-14 * sum {
            break;
        }
    }
    sum
}

/// Low-passes `x` at 20 kHz (linear-phase 255-tap Kaiser-windowed sinc, ~-80 dB stopband from
/// ~21.5 kHz), mimicking the anti-alias filtering every real 48 kHz recording has been through.
pub fn band_limit_20k(x: &[f32]) -> Vec<f32> {
    const HALF: isize = 127;
    let fc = 20_000.0 / SR as f64; // cycles per sample
    let beta = 8.0;
    let i0_beta = bessel_i0(beta);
    let h: Vec<f64> = (-HALF..=HALF)
        .map(|k| {
            let t = k as f64;
            let sinc = if k == 0 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * t).sin() / (PI * t)
            };
            let r = t / (HALF as f64 + 1.0);
            sinc * bessel_i0(beta * (1.0 - r * r).sqrt()) / i0_beta
        })
        .collect();
    let n = x.len() as isize;
    (0..n)
        .map(|i| {
            let mut acc = 0.0f64;
            for (j, &hv) in h.iter().enumerate() {
                let idx = i + j as isize - HALF;
                if idx >= 0 && idx < n {
                    acc += hv * x[idx as usize] as f64;
                }
            }
            acc as f32
        })
        .collect()
}
