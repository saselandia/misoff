use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};
use crate::profile::{MisoffConfig, TriggerProfile};

/// Stereo-linked organic spectral suppressor + zero-latency HF micro-transient softener.
/// Never mutes: enforces naturalness floor and smooth temporal/spectral transitions.
pub struct SelectiveSuppressor {
    sample_rate: u32,
    band_gains: [f32; NUM_ERB_BANDS],
    band_hold_frames: [u16; NUM_ERB_BANDS],
    target_gains: [f32; NUM_ERB_BANDS],
    smoothed_band_gains: [f32; NUM_ERB_BANDS],
    bin_gains: [f32; NUM_BINS],
    bypass_blend: f32, // 1.0 = active, 0.0 = bypassed
    // Zero-latency HF (>2 kHz) transient softener state per channel
    hf_lp_alpha: f32,
    hf_lp_state: [f32; 2],
    hf_env: f32,
    hf_env_attack: f32,
    hf_env_release: f32,
    pub last_avg_attenuation_db: f32,
}

impl SelectiveSuppressor {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let fc = 2000.0f32;
        let hf_lp_alpha = 1.0 - (-2.0 * PI * fc / sr).exp();
        let dt = 1.0 / sr;
        Self {
            sample_rate,
            band_gains: [1.0; NUM_ERB_BANDS],
            band_hold_frames: [0; NUM_ERB_BANDS],
            target_gains: [1.0; NUM_ERB_BANDS],
            smoothed_band_gains: [1.0; NUM_ERB_BANDS],
            bin_gains: [1.0; NUM_BINS],
            bypass_blend: 1.0,
            hf_lp_alpha,
            hf_lp_state: [0.0; 2],
            hf_env: 0.0,
            hf_env_attack: 1.0 - (-dt / 0.0003).exp(),
            hf_env_release: 1.0 - (-dt / 0.018).exp(),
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
        self.last_avg_attenuation_db = 0.0;
    }

    /// Updates spectral gains from the trigger probabilities while enforcing no-muting floors,
    /// harmonic speech preservation, organic hold/release, and neighbor-band smoothness.
    pub fn compute_bin_gains(
        &mut self,
        band_triggers: &[f32; NUM_ERB_BANDS],
        bin_tonality: &[f32; NUM_BINS],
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
            // Exponential perception curve so moderate triggers already feel noticeably softer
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

        // 3. Neighbor spectral smoothing [0.15, 0.70, 0.15] prevents musical-noise artifacts
        for b in 0..NUM_ERB_BANDS {
            let prev = if b == 0 { self.band_gains[0] } else { self.band_gains[b - 1] };
            let next = if b + 1 == NUM_ERB_BANDS {
                self.band_gains[b]
            } else {
                self.band_gains[b + 1]
            };
            self.smoothed_band_gains[b] = 0.15 * prev + 0.70 * self.band_gains[b] + 0.15 * next;
        }

        // Measure average attenuation in critical 1.5 - 12 kHz bands for telemetry
        let mut atten_db_sum = 0.0f32;
        let mut crit_count = 0usize;
        for (b, &fc) in erb.band_centers_hz.iter().enumerate() {
            if (1500.0..=12_000.0).contains(&fc) {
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

        // 4. Map ERB gains to FFT bins, preserving harmonic voice/music peaks
        erb.bands_to_bins(&self.smoothed_band_gains, &mut self.bin_gains);

        let harmonic_shield = (0.35 + 0.55 * speech_protect).clamp(0.35, 0.90);
        for k in 1..NUM_BINS {
            let fc = erb.bin_freqs_hz[k];
            if fc < 4200.0 {
                let ton = bin_tonality[k] * harmonic_shield;
                self.bin_gains[k] = (self.bin_gains[k] + ton * (1.0 - self.bin_gains[k])).clamp(0.05, 1.0);
            }
        }

        &self.bin_gains
    }

    /// Zero-latency micro-transient softener on the >2 kHz component of the synthesized hop.
    /// Rounds off the initial sub-millisecond sting of wet smacks and crisp bites without adding delay.
    #[inline]
    pub fn soften_hf_transients_hop(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
        impulse_score: f32,
        speech_protect: f32,
        config: &MisoffConfig,
    ) {
        let drive = (impulse_score * config.intensity * self.bypass_blend * (1.0 - 0.50 * speech_protect))
            .clamp(0.0, 1.0);
        if drive < 0.02 {
            // Keep LP state warm without modifying audio
            for i in 0..HOP_SIZE {
                self.hf_lp_state[0] += self.hf_lp_alpha * (hop_l[i] - self.hf_lp_state[0]);
                if channels == 2 {
                    self.hf_lp_state[1] += self.hf_lp_alpha * (hop_r[i] - self.hf_lp_state[1]);
                }
            }
            return;
        }

        let min_hf_gain = (1.0 - 0.65 * drive).max(config.naturalness_floor.max(0.25));
        for i in 0..HOP_SIZE {
            let xl = hop_l[i];
            self.hf_lp_state[0] += self.hf_lp_alpha * (xl - self.hf_lp_state[0]);
            let hpl = xl - self.hf_lp_state[0];

            let peak_hf = if channels == 2 {
                let xr = hop_r[i];
                self.hf_lp_state[1] += self.hf_lp_alpha * (xr - self.hf_lp_state[1]);
                let hpr = xr - self.hf_lp_state[1];
                hpl.abs().max(hpr.abs())
            } else {
                hpl.abs()
            };

            let alpha = if peak_hf > self.hf_env {
                self.hf_env_attack
            } else {
                self.hf_env_release
            };
            self.hf_env += alpha * (peak_hf - self.hf_env);

            // Soft knee compression above low threshold during impulsive trigger
            let excess = ((self.hf_env - 0.012) / 0.06).clamp(0.0, 1.0);
            let g_hf = 1.0 - excess * (1.0 - min_hf_gain);

            hop_l[i] = self.hf_lp_state[0] + hpl * g_hf;
            if channels == 2 {
                let hpr = hop_r[i] - self.hf_lp_state[1];
                hop_r[i] = self.hf_lp_state[1] + hpr * g_hf;
            }
        }
    }
}
