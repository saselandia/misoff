use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};
use crate::profile::{MisoffConfig, TriggerProfile, TriggerProfileId};

/// Stereo-linked organic spectral suppressor + zero-cost lookahead HF micro-transient softener
/// + optional Adaptive Velvet Comfort floor (warm low-level masking strictly during silent pauses).
pub struct SelectiveSuppressor {
    sample_rate: u32,
    band_gains: [f32; NUM_ERB_BANDS],
    band_hold_frames: [u16; NUM_ERB_BANDS],
    target_gains: [f32; NUM_ERB_BANDS],
    smoothed_band_gains: [f32; NUM_ERB_BANDS],
    bin_gains: [f32; NUM_BINS],
    bypass_blend: f32, // 1.0 = active, 0.0 = bypassed
    // Zero-latency / pre-detected HF (>2 kHz) transient softener state per channel
    hf_lp_alpha: f32,
    hf_lp_state: [f32; 2],
    hf_env: f32,
    hf_env_attack: f32,
    hf_env_release: f32,
    // Optional Adaptive Velvet Comfort warm noise generator (deterministic zero-alloc)
    velvet_rng: u64,
    velvet_lp_alpha: f32,
    velvet_hp_alpha: f32,
    velvet_lp_state: [f32; 2],
    velvet_hp_state: [f32; 2],
    velvet_env: f32,
    pub last_avg_attenuation_db: f32,
}

impl SelectiveSuppressor {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let dt = 1.0 / sr;
        Self {
            sample_rate,
            band_gains: [1.0; NUM_ERB_BANDS],
            band_hold_frames: [0; NUM_ERB_BANDS],
            target_gains: [1.0; NUM_ERB_BANDS],
            smoothed_band_gains: [1.0; NUM_ERB_BANDS],
            bin_gains: [1.0; NUM_BINS],
            bypass_blend: 1.0,
            hf_lp_alpha: 1.0 - (-2.0 * PI * 2000.0 / sr).exp(),
            hf_lp_state: [0.0; 2],
            hf_env: 0.0,
            hf_env_attack: 1.0 - (-dt / 0.00025).exp(),
            hf_env_release: 1.0 - (-dt / 0.018).exp(),
            velvet_rng: 0x9E37_79B9_7F4A_7C15,
            velvet_lp_alpha: 1.0 - (-2.0 * PI * 2200.0 / sr).exp(),
            velvet_hp_alpha: 1.0 - (-2.0 * PI * 180.0 / sr).exp(),
            velvet_lp_state: [0.0; 2],
            velvet_hp_state: [0.0; 2],
            velvet_env: 0.0,
            last_avg_attenuation_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.band_gains.fill(1.0);
        self.band_hold_frames.fill(0);
        self.target_gains.fill(1.0);
        self.smoothed_band_gains.fill(1.0);
        self.bin_gains.fill(1.0);
        self.hf_lp_state.fill(0.0);
        self.hf_env = 0.0;
        self.velvet_lp_state.fill(0.0);
        self.velvet_hp_state.fill(0.0);
        self.velvet_env = 0.0;
        self.last_avg_attenuation_db = 0.0;
    }

    #[inline]
    fn next_velvet_sample(&mut self, ch: usize) -> f32 {
        let mut x = self.velvet_rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.velvet_rng = x;
        let white = ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        // Band-limited warm brown/pink noise in 180 - 2200 Hz
        self.velvet_lp_state[ch] += self.velvet_lp_alpha * (white - self.velvet_lp_state[ch]);
        let lp = self.velvet_lp_state[ch];
        self.velvet_hp_state[ch] += self.velvet_hp_alpha * (lp - self.velvet_hp_state[ch]);
        lp - self.velvet_hp_state[ch]
    }

    /// Updates spectral gains from trigger probabilities while enforcing no-muting floors,
    /// harmonic speech protection, transient-vs-tonal bin refinement, organic hold/release,
    /// and neighbor-band smoothness.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_bin_gains(
        &mut self,
        band_triggers: &[f32; NUM_ERB_BANDS],
        bin_tonality: &[f32; NUM_BINS],
        bin_transient_ratio: &[f32; NUM_BINS],
        speech_protect: f32,
        config: &MisoffConfig,
        profile: &TriggerProfile,
        erb: &ErbFilterbank,
    ) -> &[f32; NUM_BINS] {
        let hop_ms = (HOP_SIZE as f32 / self.sample_rate.max(16_000) as f32) * 1000.0;
        let attack_alpha = 1.0 - (-hop_ms / profile.attack_ms.max(0.5)).exp();
        let release_alpha = 1.0 - (-hop_ms / profile.release_ms.max(5.0)).exp();
        let hold_frames = (profile.hold_ms / hop_ms).round() as u16;

        // Smooth 20 ms bypass ramp (no clicks)
        let bypass_step = hop_ms / 20.0;
        if config.bypass {
            self.bypass_blend = (self.bypass_blend - bypass_step).max(0.0);
        } else {
            self.bypass_blend = (self.bypass_blend + bypass_step).min(1.0);
        }

        let effective_intensity = config.intensity * self.bypass_blend;

        // 1. Target per-band gain with hard no-muting floor
        for b in 0..NUM_ERB_BANDS {
            let floor = profile.band_min_floor[b].max(config.naturalness_floor);
            let trig = (band_triggers[b] * effective_intensity).clamp(0.0, 1.0);
            let atten = trig.powf(0.85);
            let tgt = (1.0 - atten * (1.0 - floor)).clamp(floor, 1.0);
            self.target_gains[b] = tgt;
        }

        // 2. Asymmetric temporal smoothing + brief hold
        for b in 0..NUM_ERB_BANDS {
            let tgt = self.target_gains[b];
            let cur = self.band_gains[b];
            if tgt < cur {
                self.band_gains[b] = cur + attack_alpha * (tgt - cur);
                self.band_hold_frames[b] = hold_frames;
            } else if self.band_hold_frames[b] > 0 {
                self.band_hold_frames[b] -= 1;
            } else {
                self.band_gains[b] = cur + release_alpha * (tgt - cur);
            }
        }

        // 3. Neighbor spectral smoothing [0.15, 0.70, 0.15] prevents musical noise
        for b in 0..NUM_ERB_BANDS {
            let prev = if b == 0 {
                self.band_gains[0]
            } else {
                self.band_gains[b - 1]
            };
            let next = if b + 1 == NUM_ERB_BANDS {
                self.band_gains[b]
            } else {
                self.band_gains[b + 1]
            };
            self.smoothed_band_gains[b] =
                0.15 * prev + 0.70 * self.band_gains[b] + 0.15 * next;
        }

        // Telemetry: measure average attenuation in the active profile's critical bands
        let (f_lo, f_hi) = if profile.id == TriggerProfileId::SubBassImpact {
            (25.0, 165.0)
        } else {
            (1500.0, 12_000.0)
        };
        let mut atten_db_sum = 0.0f32;
        let mut crit_count = 0usize;
        for (b, &fc) in erb.band_centers_hz.iter().enumerate() {
            if fc >= f_lo && fc <= f_hi {
                let g = self.smoothed_band_gains[b].max(0.01);
                atten_db_sum += -20.0 * g.log10();
                crit_count += 1;
            }
        }
        self.last_avg_attenuation_db = if crit_count > 0 {
            (atten_db_sum / crit_count as f32).max(0.0)
        } else {
            0.0
        };

        // 4. Map ERB gains to 257 FFT bins + Causal Tonal/Transient surgical refinement
        erb.bands_to_bins(&self.smoothed_band_gains, &mut self.bin_gains);

        let harmonic_shield = (0.38 + 0.54 * speech_protect).clamp(0.38, 0.92);
        for k in 1..NUM_BINS {
            let fc = erb.bin_freqs_hz[k];
            // Protect harmonic peaks up to 4.8 kHz (covers female speech/laughter/singing formants)
            if fc < 4800.0 {
                let ton = bin_tonality[k] * harmonic_shield;
                self.bin_gains[k] =
                    (self.bin_gains[k] + ton * (1.0 - self.bin_gains[k])).clamp(0.05, 1.0);
            }
            // Extra surgical damping on non-tonal broadband transient bins > 1.8 kHz
            if profile.id != TriggerProfileId::SubBassImpact && fc >= 1800.0 && fc <= 12_500.0 {
                let tr = bin_transient_ratio[k] * (1.0 - bin_tonality[k]) * effective_intensity;
                if tr > 0.15 {
                    let floor = config.naturalness_floor.max(0.08);
                    let extra = (1.0 - 0.35 * tr).clamp(0.65, 1.0);
                    self.bin_gains[k] = (self.bin_gains[k] * extra).clamp(floor, 1.0);
                }
            }
        }

        &self.bin_gains
    }

    /// Zero-latency micro-transient softener with free 2.67 ms intra-hop pre-detection lookahead
    /// (`pre_impulse_score` from the incoming hop before WOLA emits the current hop), plus optional
    /// Adaptive Velvet Comfort noise injected strictly during attenuated triggers in silent pauses.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn soften_hf_transients_hop(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
        impulse_score: f32,
        pre_impulse_score: f32,
        neural_transient_sting: f32,
        speech_protect: f32,
        config: &MisoffConfig,
    ) {
        let combined_imp = impulse_score
            .max(pre_impulse_score * 0.92)
            .max(neural_transient_sting);
        let drive = (combined_imp
            * config.intensity
            * self.bypass_blend
            * (1.0 - 0.45 * speech_protect))
            .clamp(0.0, 1.0);

        if drive < 0.02 {
            for i in 0..HOP_SIZE {
                self.hf_lp_state[0] += self.hf_lp_alpha * (hop_l[i] - self.hf_lp_state[0]);
                if channels == 2 {
                    self.hf_lp_state[1] += self.hf_lp_alpha * (hop_r[i] - self.hf_lp_state[1]);
                }
            }
        } else {
            let min_hf_gain = (1.0 - 0.68 * drive).max(config.naturalness_floor.max(0.22));
            for i in 0..HOP_SIZE {
                let xl = hop_l[i];
                self.hf_lp_state[0] += self.hf_lp_alpha * (xl - self.hf_lp_state[0]);
                let hpl = xl - self.hf_lp_state[0];

                let (peak_hf, hpr_val) = if channels == 2 {
                    let xr = hop_r[i];
                    self.hf_lp_state[1] += self.hf_lp_alpha * (xr - self.hf_lp_state[1]);
                    let hpr = xr - self.hf_lp_state[1];
                    (hpl.abs().max(hpr.abs()), hpr)
                } else {
                    (hpl.abs(), 0.0)
                };

                let alpha = if peak_hf > self.hf_env {
                    self.hf_env_attack
                } else {
                    self.hf_env_release
                };
                self.hf_env += alpha * (peak_hf - self.hf_env);

                // Pre-triggered smooth ramp: when pre_impulse_score is active, lower threshold
                // slightly so the very first samples of a saliva click are already rounded.
                let thresh = if pre_impulse_score > 0.35 { 0.007 } else { 0.011 };
                let excess = ((self.hf_env - thresh) / 0.055).clamp(0.0, 1.0);
                let g_hf = 1.0 - excess * (1.0 - min_hf_gain);

                hop_l[i] = self.hf_lp_state[0] + hpl * g_hf;
                if channels == 2 {
                    hop_r[i] = self.hf_lp_state[1] + hpr_val * g_hf;
                }
            }
        }

        // Optional Adaptive Velvet Comfort Floor (Savard et al. source-veiling in silent pauses)
        // Never constant white noise: only gently fades in up to -42 dBFS (0.0079 linear) when
        // comfort_velvet_level > 0, active attenuation > 3 dB, and speech_protect is low.
        if config.comfort_velvet_level > 0.005 && self.bypass_blend > 0.05 {
            let atten_act = ((self.last_avg_attenuation_db - 2.5) / 10.0).clamp(0.0, 1.0);
            let pause_gate = (1.0 - speech_protect * 1.3).clamp(0.0, 1.0);
            let target_v =
                config.comfort_velvet_level * 0.0079 * atten_act * pause_gate * self.bypass_blend;
            for i in 0..HOP_SIZE {
                self.velvet_env += 0.015 * (target_v - self.velvet_env);
                if self.velvet_env > 1e-6 {
                    hop_l[i] += self.next_velvet_sample(0) * self.velvet_env;
                    if channels == 2 {
                        hop_r[i] += self.next_velvet_sample(1) * self.velvet_env;
                    }
                }
            }
        }
    }
}
