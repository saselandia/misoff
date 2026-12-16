use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, HOP_SIZE, NUM_BINS};

const HOWLING_PERSIST_FRAMES: u16 = 12; // ~32 ms at 48 kHz

/// Hearing-safety protection stage applied to every output sample:
/// 1. NaN / Inf sanitization
/// 2. 20 Hz DC-blocking high-pass filter
/// 3. Optional anti-feedback narrowband howling suppression (mic transparency mode)
/// 4. Instantaneous soft-knee + peak limiter enforcing `safety_ceiling_db` (default -1.0 dBFS)
pub struct HearingSafetyChain {
    sample_rate: u32,
    dc_r: f32,
    dc_x_prev: [f32; 2],
    dc_y_prev: [f32; 2],
    ceiling_linear: f32,
    lim_env: f32,
    lim_release: f32,
    // Anti-feedback tracking per FFT bin
    howl_counter: [u16; NUM_BINS],
    howl_gain: [f32; NUM_BINS],
    min_howl_bin: usize,
    pub safety_limiting_active: bool,
    pub feedback_guard_active: bool,
    pub last_peak_out_dbfs: f32,
}

impl HearingSafetyChain {
    pub fn new(sample_rate: u32, safety_ceiling_db: f32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let dc_r = (1.0 - 2.0 * PI * 20.0 / sr).clamp(0.95, 0.9995);
        let lim_release = 1.0 - (-1.0 / (sr * 0.045)).exp();
        let min_howl_bin = ((400.0 * 256.0 / sr).round() as usize).clamp(2, NUM_BINS - 3);
        Self {
            sample_rate,
            dc_r,
            dc_x_prev: [0.0; 2],
            dc_y_prev: [0.0; 2],
            ceiling_linear: db_to_linear(safety_ceiling_db.clamp(-12.0, -0.3)),
            lim_env: 0.0,
            lim_release,
            howl_counter: [0; NUM_BINS],
            howl_gain: [1.0; NUM_BINS],
            min_howl_bin,
            safety_limiting_active: false,
            feedback_guard_active: false,
            last_peak_out_dbfs: -96.0,
        }
    }

    pub fn set_ceiling_db(&mut self, ceiling_db: f32) {
        self.ceiling_linear = db_to_linear(ceiling_db.clamp(-12.0, -0.3));
    }

    pub fn reset(&mut self) {
        self.dc_x_prev.fill(0.0);
        self.dc_y_prev.fill(0.0);
        self.lim_env = 0.0;
        self.howl_counter.fill(0);
        self.howl_gain.fill(1.0);
        self.safety_limiting_active = false;
        self.feedback_guard_active = false;
        self.last_peak_out_dbfs = -96.0;
    }

    /// Detects sustained narrowband howling peaks (>16 dB above local neighbors) and
    /// multiplies `bin_gains` by an automatic safety notch when `anti_feedback` is enabled.
    pub fn apply_howling_guard(
        &mut self,
        anti_feedback: bool,
        mag_sq: &[f32; NUM_BINS],
        erb: &ErbFilterbank,
        bin_gains: &mut [f32; NUM_BINS],
    ) {
        if !anti_feedback {
            self.feedback_guard_active = false;
            for g in &mut self.howl_gain {
                *g += 0.25 * (1.0 - *g);
            }
            self.howl_counter.fill(0);
            return;
        }

        let mut any_active = false;
        // FFT normalization scale: 256-sample window peak energy threshold (~ -38 dBFS tone)
        const TONE_POWER_THRESH: f32 = 0.25;
        const NEIGHBOR_RATIO_SQ: f32 = 36.0; // ~15.5 dB narrowband prominence

        for k in self.min_howl_bin..(NUM_BINS - 2) {
            let _ = erb;
            let p = mag_sq[k];
            let nbr = 0.5 * (mag_sq[k - 2] + mag_sq[k + 2]) + 1e-6;
            if p > TONE_POWER_THRESH && (p / nbr) > NEIGHBOR_RATIO_SQ {
                self.howl_counter[k] = self.howl_counter[k].saturating_add(1);
            } else {
                self.howl_counter[k] = self.howl_counter[k].saturating_sub(1);
            }

            if self.howl_counter[k] >= HOWLING_PERSIST_FRAMES {
                any_active = true;
                self.howl_gain[k] += 0.35 * (0.06 - self.howl_gain[k]);
                // Slightly notch immediate neighbors too for clean phase behavior
                self.howl_gain[k - 1] = self.howl_gain[k - 1].min(0.35);
                self.howl_gain[k + 1] = self.howl_gain[k + 1].min(0.35);
            } else {
                self.howl_gain[k] += 0.08 * (1.0 - self.howl_gain[k]);
            }

            bin_gains[k] *= self.howl_gain[k];
        }

        self.feedback_guard_active = any_active;
    }

    /// Processes a single output sample through sanitization, DC blocker, and peak limiter.
    #[inline]
    pub fn process_sample(&mut self, ch: usize, raw: f32) -> f32 {
        let clean = if raw.is_finite() { raw } else { 0.0 };

        // 1st-order 20 Hz DC blocking filter: y[n] = x[n] - x[n-1] + R * y[n-1]
        let y = clean - self.dc_x_prev[ch] + self.dc_r * self.dc_y_prev[ch];
        self.dc_x_prev[ch] = clean;
        self.dc_y_prev[ch] = if y.is_finite() { y } else { 0.0 };

        // Soft-knee saturation starting at 0.80 * ceiling_linear
        let knee = self.ceiling_linear * 0.80;
        let abs_y = y.abs();
        let soft = if abs_y <= knee {
            y
        } else {
            let excess = (abs_y - knee) / (self.ceiling_linear - knee + 1e-6);
            let compressed = knee + (self.ceiling_linear - knee) * excess.tanh();
            y.signum() * compressed
        };

        // Instantaneous envelope peak guard guarantees |out| <= ceiling_linear
        let abs_s = soft.abs();
        if abs_s > self.lim_env {
            self.lim_env = abs_s;
        } else {
            self.lim_env += self.lim_release * (abs_s - self.lim_env);
        }

        if self.lim_env > self.ceiling_linear {
            self.safety_limiting_active = true;
            let g = self.ceiling_linear / self.lim_env;
            (soft * g).clamp(-self.ceiling_linear, self.ceiling_linear)
        } else {
            soft.clamp(-self.ceiling_linear, self.ceiling_linear)
        }
    }

    /// Runs the hearing-safety chain across one stereo/mono hop and updates peak telemetry.
    pub fn process_hop(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
    ) {
        self.safety_limiting_active = false;
        let mut max_abs = 0.0f32;
        for i in 0..HOP_SIZE {
            let out_l = self.process_sample(0, hop_l[i]);
            hop_l[i] = out_l;
            max_abs = max_abs.max(out_l.abs());
            if channels == 2 {
                let out_r = self.process_sample(1, hop_r[i]);
                hop_r[i] = out_r;
                max_abs = max_abs.max(out_r.abs());
            }
        }
        let _ = self.sample_rate;
        self.last_peak_out_dbfs = if max_abs > 1e-5 {
            20.0 * max_abs.log10()
        } else {
            -100.0
        };
    }
}

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}
