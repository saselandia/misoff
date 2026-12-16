use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};

const HOWLING_PERSIST_FRAMES: u16 = 12; // ~32 ms at 48 kHz
const TP_TAPS: usize = 12; // 48-tap 4x polyphase FIR split into 4 phases of 12 taps
const REF_SPL_AT_0DBFS: f32 = 94.0; // Standard EBU/ITU consumer headphone calibration reference
const H870_SENSITIVE_PA2H_WEEKLY: f64 = 0.40; // 75 dBA x 40 h/week sensitive/hyperacusis budget

/// Hearing-safety protection stage applied to every output sample:
/// 1. NaN / Inf / subnormal sanitization
/// 2. 20 Hz DC-blocking high-pass filter
/// 3. Acoustic Slew-Rate / Anti-Shock Guard (ETSI EG 202 518 / TTTS protection)
/// 4. Optional narrowband anti-feedback howling suppression (mic transparency mode)
/// 5. 4x polyphase True-Peak (ITU-R BS.1770-4) soft-knee + instantaneous ceiling limiter
/// 6. WHO-ITU-T H.870 cumulative A-weighted sound dose estimator
pub struct HearingSafetyChain {
    sample_rate: u32,
    dc_r: f32,
    dc_x_prev: [f32; 2],
    dc_y_prev: [f32; 2],
    ceiling_linear: f32,
    lim_env: f32,
    lim_release: f32,
    // 4x polyphase True-Peak FIR filter (phases 0..4, 12 taps each)
    tp_coeffs: [[f32; TP_TAPS]; 4],
    tp_hist: [[f32; TP_TAPS]; 2],
    // Acoustic shock / TTTS slew-rate guard (1 - 8 kHz jump > +18 dB in <5 ms above -18 dBFS)
    shock_hp_alpha: f32,
    shock_lp_state: [f32; 2],
    shock_fast_rms: f32,
    shock_base_rms: f32,
    shock_gain: f32,
    shock_release: f32,
    // Anti-feedback tracking per FFT bin (512-pt FFT -> 93.75 Hz resolution)
    howl_counter: [u16; NUM_BINS],
    howl_gain: [f32; NUM_BINS],
    min_howl_bin: usize,
    // WHO-ITU-T H.870 dose tracking
    dose_pa2_hours: f64,
    pub safety_limiting_active: bool,
    pub shock_guard_active: bool,
    pub feedback_guard_active: bool,
    pub last_peak_out_dbfs: f32,
    pub last_true_peak_dbfs: f32,
    pub est_output_dba: f32,
    pub dose_pct_weekly_sensitive: f32,
}

impl HearingSafetyChain {
    pub fn new(sample_rate: u32, safety_ceiling_db: f32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let dc_r = (1.0 - 2.0 * PI * 20.0 / sr).clamp(0.95, 0.9995);
        let lim_release = 1.0 - (-1.0 / (sr * 0.045)).exp();
        let min_howl_bin = ((400.0 * FFT_SIZE as f32 / sr).round() as usize).clamp(2, NUM_BINS - 3);
        let shock_hp_alpha = 1.0 - (-2.0 * PI * 1000.0 / sr).exp();
        let shock_release = 1.0 - (-1.0 / (sr * 0.016)).exp();

        Self {
            sample_rate,
            dc_r,
            dc_x_prev: [0.0; 2],
            dc_y_prev: [0.0; 2],
            ceiling_linear: db_to_linear(safety_ceiling_db.clamp(-12.0, -0.3)),
            lim_env: 0.0,
            lim_release,
            tp_coeffs: build_polyphase_4x_sinc(),
            tp_hist: [[0.0; TP_TAPS]; 2],
            shock_hp_alpha,
            shock_lp_state: [0.0; 2],
            shock_fast_rms: 1e-4,
            shock_base_rms: 1e-4,
            shock_gain: 1.0,
            shock_release,
            howl_counter: [0; NUM_BINS],
            howl_gain: [1.0; NUM_BINS],
            min_howl_bin,
            dose_pa2_hours: 0.0,
            safety_limiting_active: false,
            shock_guard_active: false,
            feedback_guard_active: false,
            last_peak_out_dbfs: -96.0,
            last_true_peak_dbfs: -96.0,
            est_output_dba: 30.0,
            dose_pct_weekly_sensitive: 0.0,
        }
    }

    pub fn set_ceiling_db(&mut self, ceiling_db: f32) {
        self.ceiling_linear = db_to_linear(ceiling_db.clamp(-12.0, -0.3));
    }

    pub fn reset(&mut self) {
        self.dc_x_prev.fill(0.0);
        self.dc_y_prev.fill(0.0);
        self.lim_env = 0.0;
        self.tp_hist = [[0.0; TP_TAPS]; 2];
        self.shock_lp_state.fill(0.0);
        self.shock_fast_rms = 1e-4;
        self.shock_base_rms = 1e-4;
        self.shock_gain = 1.0;
        self.howl_counter.fill(0);
        self.howl_gain.fill(1.0);
        self.dose_pa2_hours = 0.0;
        self.safety_limiting_active = false;
        self.shock_guard_active = false;
        self.feedback_guard_active = false;
        self.last_peak_out_dbfs = -96.0;
        self.last_true_peak_dbfs = -96.0;
        self.est_output_dba = 30.0;
        self.dose_pct_weekly_sensitive = 0.0;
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
        // Scaled for 512-point asymmetric window (~4x power vs 256-point)
        const TONE_POWER_THRESH: f32 = 0.85;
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
                self.howl_gain[k] += 0.35 * (0.05 - self.howl_gain[k]);
                self.howl_gain[k - 1] = self.howl_gain[k - 1].min(0.32);
                self.howl_gain[k + 1] = self.howl_gain[k + 1].min(0.32);
            } else {
                self.howl_gain[k] += 0.08 * (1.0 - self.howl_gain[k]);
            }

            bin_gains[k] *= self.howl_gain[k];
        }

        self.feedback_guard_active = any_active;
    }

    /// Updates WHO-ITU-T H.870 sound dose estimate from post-gain ERB band energies.
    pub fn update_sound_dose(
        &mut self,
        band_energy: &[f32; NUM_ERB_BANDS],
        band_gains: &[f32; NUM_ERB_BANDS],
        erb: &ErbFilterbank,
    ) {
        let mut a_weighted_pow = 0.0f32;
        let mut w_sum = 0.0f32;
        for b in 0..NUM_ERB_BANDS {
            let g = band_gains[b];
            let aw = erb.band_a_weight_power[b];
            a_weighted_pow += band_energy[b] * g * g * aw;
            w_sum += aw;
        }
        // Normalize FFT power to approximate time-domain linear RMS squared
        let fft_norm = (FFT_SIZE as f32 * 0.38).powi(2);
        let rms_sq = (a_weighted_pow / (w_sum.max(1.0) * fft_norm)).max(1e-12);
        let dbfs_a = 10.0 * rms_sq.log10();
        let est_dba = (REF_SPL_AT_0DBFS + dbfs_a).clamp(30.0, 115.0);
        self.est_output_dba = est_dba;

        // Pressure squared (Pa^2) relative to 20 uPa reference
        let p_pa = 20e-6_f64 * 10.0_f64.powf(est_dba as f64 / 20.0);
        let hop_hours = (HOP_SIZE as f64 / self.sample_rate.max(16_000) as f64) / 3600.0;
        self.dose_pa2_hours += p_pa * p_pa * hop_hours;
        self.dose_pct_weekly_sensitive =
            ((self.dose_pa2_hours / H870_SENSITIVE_PA2H_WEEKLY) * 100.0).min(999.9) as f32;
    }

    #[inline]
    fn estimate_true_peak_4x(&mut self, ch: usize, sample: f32) -> f32 {
        let hist = &mut self.tp_hist[ch];
        hist.copy_within(0..(TP_TAPS - 1), 1);
        hist[0] = sample;

        let mut tp = sample.abs();
        for phase in 0..4 {
            let c = &self.tp_coeffs[phase];
            let mut acc = 0.0f32;
            for t in 0..TP_TAPS {
                acc += c[t] * hist[t];
            }
            tp = tp.max(acc.abs());
        }
        tp
    }

    /// Processes a single output sample through sanitization, DC blocker, anti-shock slew-rate guard,
    /// and 4x polyphase True-Peak soft-knee limiter.
    #[inline]
    pub fn process_sample(&mut self, ch: usize, raw: f32) -> (f32, f32) {
        let clean = if raw.is_finite() && raw.abs() > 1e-30 {
            raw
        } else {
            0.0
        };

        // 1. 20 Hz DC blocking filter
        let mut y = clean - self.dc_x_prev[ch] + self.dc_r * self.dc_y_prev[ch];
        self.dc_x_prev[ch] = clean;
        self.dc_y_prev[ch] = if y.is_finite() { y } else { 0.0 };

        // 2. Acoustic Shock / TTTS Slew-Rate Guard (> +18 dB jump in < 5 ms above -18 dBFS in >1 kHz)
        self.shock_lp_state[ch] += self.shock_hp_alpha * (y - self.shock_lp_state[ch]);
        let hp_shock = (y - self.shock_lp_state[ch]).abs();
        // Fast (~1.5 ms) vs slow (~85 ms) envelope
        self.shock_fast_rms += 0.014 * (hp_shock - self.shock_fast_rms);
        let base_a = if hp_shock > self.shock_base_rms {
            0.00025
        } else {
            0.0012
        };
        self.shock_base_rms += base_a * (hp_shock - self.shock_base_rms);

        // Threshold: > -18 dBFS (0.125) AND > +18 dB (7.94x) sudden onset jump
        if self.shock_fast_rms > 0.125 && self.shock_fast_rms > self.shock_base_rms * 7.94 {
            self.shock_guard_active = true;
            let tgt_g = (self.shock_base_rms * 3.5 / self.shock_fast_rms).clamp(0.18, 0.85);
            if tgt_g < self.shock_gain {
                self.shock_gain = tgt_g;
            }
        } else {
            self.shock_gain += self.shock_release * (1.0 - self.shock_gain);
        }
        y *= self.shock_gain;

        // 3. Soft-knee saturation starting at 0.80 * ceiling_linear
        let knee = self.ceiling_linear * 0.80;
        let abs_y = y.abs();
        let soft = if abs_y <= knee {
            y
        } else {
            let excess = (abs_y - knee) / (self.ceiling_linear - knee + 1e-6);
            let compressed = knee + (self.ceiling_linear - knee) * excess.tanh();
            y.signum() * compressed
        };

        // 4. 4x True-Peak oversampled envelope guard prevents inter-sample DAC clipping
        let tp = self.estimate_true_peak_4x(ch, soft);
        if tp > self.lim_env {
            self.lim_env = tp;
        } else {
            self.lim_env += self.lim_release * (tp - self.lim_env);
        }

        if self.lim_env > self.ceiling_linear {
            self.safety_limiting_active = true;
            let g = self.ceiling_linear / self.lim_env;
            let out = (soft * g).clamp(-self.ceiling_linear, self.ceiling_linear);
            (out, (tp * g).min(self.ceiling_linear))
        } else {
            let out = soft.clamp(-self.ceiling_linear, self.ceiling_linear);
            (out, tp.min(self.ceiling_linear))
        }
    }

    /// Runs the full hearing-safety chain across one stereo/mono hop and updates peak telemetry.
    pub fn process_hop(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
    ) {
        self.safety_limiting_active = false;
        self.shock_guard_active = false;
        let mut max_abs = 0.0f32;
        let mut max_tp = 0.0f32;
        for i in 0..HOP_SIZE {
            let (out_l, tp_l) = self.process_sample(0, hop_l[i]);
            hop_l[i] = out_l;
            max_abs = max_abs.max(out_l.abs());
            max_tp = max_tp.max(tp_l);
            if channels == 2 {
                let (out_r, tp_r) = self.process_sample(1, hop_r[i]);
                hop_r[i] = out_r;
                max_abs = max_abs.max(out_r.abs());
                max_tp = max_tp.max(tp_r);
            }
        }
        self.last_peak_out_dbfs = if max_abs > 1e-5 {
            20.0 * max_abs.log10()
        } else {
            -100.0
        };
        self.last_true_peak_dbfs = if max_tp > 1e-5 {
            20.0 * max_tp.log10()
        } else {
            -100.0
        };
    }
}

/// Builds a 48-tap Blackman-windowed sinc low-pass filter (`fc = 0.25` at 4x rate) split
/// into 4 DC-normalized 12-tap polyphase branches for ITU-R BS.1770-4 True-Peak estimation.
fn build_polyphase_4x_sinc() -> [[f32; TP_TAPS]; 4] {
    let total_taps = TP_TAPS * 4; // 48
    let center = (total_taps as f64 - 1.0) * 0.5;
    let mut phases = [[0.0f32; TP_TAPS]; 4];

    for p in 0..4 {
        let mut sum = 0.0f64;
        let mut raw = [0.0f64; TP_TAPS];
        for t in 0..TP_TAPS {
            let idx = (t * 4 + p) as f64;
            let x = (idx - center) * 0.25;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            let w_pos = idx / (total_taps as f64 - 1.0);
            let blackman = 0.42
                - 0.5 * (2.0 * std::f64::consts::PI * w_pos).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * w_pos).cos();
            let h = sinc * blackman;
            raw[t] = h;
            sum += h;
        }
        let inv = if sum.abs() > 1e-9 { 1.0 / sum } else { 1.0 };
        for t in 0..TP_TAPS {
            phases[p][t] = (raw[t] * inv) as f32;
        }
    }
    phases
}

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}
