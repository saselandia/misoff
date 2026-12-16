use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};

const HOWLING_PERSIST_FRAMES: u16 = 12; // ~32 ms at 48 kHz
const TP_TAPS: usize = 16; // taps per phase: flat (0 / +0.14 dB) up to 20 kHz with Kaiser beta 4
const TP_OS: usize = 8; // True-Peak oversampling factor (8x grid: <= 0.12 dB grid under-read)
const TP_DELAY: usize = 8; // interpolation points sit 7..8 samples behind the newest sample
const TP_KAISER_BETA: f64 = 4.0;
// Limiter lookahead (samples). Inside the hop it is free; across the hop boundary it uses the
// optional next-hop preview, so it adds no latency.
const TP_LOOKAHEAD: usize = 16;
/// Length of the optional next-hop preview accepted by `process_hop_with_preview`.
pub const TP_PREVIEW: usize = 2 * TP_DELAY;
// The limiter aims 0.13 dB under the ceiling: the worst-case under-read of an 8x grid at 20 kHz.
const TP_MARGIN: f32 = 0.985;
const TP_FIX_PASSES: usize = 6; // max output True-Peak correction passes per hop
const REF_SPL_AT_0DBFS: f32 = 94.0; // Standard EBU/ITU consumer headphone calibration reference
const H870_SENSITIVE_PA2H_WEEKLY: f64 = 0.40; // 75 dBA x 40 h/week sensitive/hyperacusis budget

/// Hearing-safety protection stage applied to every output sample:
/// 1. NaN / Inf / subnormal sanitization
/// 2. 20 Hz DC-blocking high-pass filter
/// 3. Acoustic Slew-Rate / Anti-Shock Guard (ETSI EG 202 518 / TTTS protection)
/// 4. Optional narrowband anti-feedback howling suppression (mic transparency mode)
/// 5. Stereo-linked True-Peak gain limiter (8x oversampled detector, ITU-R BS.1770-4 style)
///    with zero-latency intra-hop lookahead and a soft knee on the gain; hard clamp as last resort
/// 6. WHO-ITU-T H.870 cumulative A-weighted sound dose estimator
pub struct HearingSafetyChain {
    sample_rate: u32,
    dc_r: f32,
    dc_x_prev: [f32; 2],
    dc_y_prev: [f32; 2],
    ceiling_linear: f32,
    lim_env: f32,
    lim_release: f32,
    // 8x polyphase True-Peak interpolator (8 phases, 12 taps each)
    tp_coeffs: [[f32; TP_TAPS]; TP_OS],
    tp_hist: [TpHistory; 2],
    tp_out_hist: [TpHistory; 2],
    tp_out_next: [TpHistory; 2],
    out_work: [[f32; HOP_SIZE]; 2],
    /// True when the last hop left the limiter input untouched (output == input).
    prev_hop_transparent: bool,
    pre_lim: [[f32; HOP_SIZE]; 2],
    tp_detect: [f32; HOP_SIZE + TP_PREVIEW],
    pre_preview: [[f32; TP_PREVIEW]; 2],
    lim_gain: [f32; HOP_SIZE],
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
            tp_coeffs: build_polyphase_sinc(),
            tp_hist: [TpHistory::new(); 2],
            tp_out_hist: [TpHistory::new(); 2],
            tp_out_next: [TpHistory::new(); 2],
            out_work: [[0.0; HOP_SIZE]; 2],
            prev_hop_transparent: true,
            pre_lim: [[0.0; HOP_SIZE]; 2],
            tp_detect: [0.0; HOP_SIZE + TP_PREVIEW],
            pre_preview: [[0.0; TP_PREVIEW]; 2],
            lim_gain: [1.0; HOP_SIZE],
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
        self.tp_hist = [TpHistory::new(); 2];
        self.tp_out_hist = [TpHistory::new(); 2];
        self.prev_hop_transparent = true;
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

    /// Input stages that do not depend on the limiter: sanitization, 20 Hz DC blocker and
    /// the Acoustic Shock / TTTS slew-rate guard.
    #[inline]
    fn pre_limiter_stage(&mut self, ch: usize, raw: f32) -> f32 {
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
        y
    }

    /// Soft-knee limiter gain for a True-Peak envelope `env`: unity up to the knee at
    /// `0.80 * ceiling` (minus the detector margin), then the same tanh curve the chain has always used, but applied to the
    /// level instead of to individual samples. Scaling the waveform (instead of bending it) adds
    /// no harmonics, so it cannot create new inter-sample peaks above the ceiling.
    #[inline]
    fn knee_gain(&self, env: f32) -> f32 {
        let c = self.ceiling_linear * TP_MARGIN;
        let knee = c * 0.80;
        if env <= knee {
            1.0
        } else {
            let excess = (env - knee) / (c - knee + 1e-6);
            (knee + (c - knee) * excess.tanh()) / env
        }
    }

    /// Runs the full hearing-safety chain across one stereo/mono hop and updates peak telemetry.
    ///
    /// The True-Peak limiter is a stereo-linked *gain* stage driven by an 8x polyphase
    /// (ITU-R BS.1770-4 style) estimate of the input, with lookahead taken from inside the hop
    /// (the whole hop is already available, so this adds no latency). The soft knee acts on that
    /// gain, so overdriven input is scaled rather than clipped into a distorted waveform whose
    /// inter-sample peaks would overshoot the ceiling.
    pub fn process_hop(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
    ) {
        self.process_hop_with_preview(channels, hop_l, hop_r, &[], &[]);
    }

    /// Same as [`Self::process_hop`], plus a best-effort preview of the first samples of the
    /// *next* hop (up to [`TP_PREVIEW`]; shorter or empty slices are fine). The preview is only
    /// looked at, never output: it lets the True-Peak limiter see peaks that straddle the hop
    /// boundary without adding latency. `MisoffEngine` passes the WOLA overlap tail, which
    /// already holds ~98% of those samples.
    pub fn process_hop_with_preview(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
        next_l: &[f32],
        next_r: &[f32],
    ) {
        self.safety_limiting_active = false;
        self.shock_guard_active = false;
        let stereo = channels == 2;

        // A. Pre-limiter stages + stereo-linked 8x True-Peak detector on the limiter input.
        for i in 0..HOP_SIZE {
            let yl = self.pre_limiter_stage(0, hop_l[i]);
            self.pre_lim[0][i] = yl;
            let mut d = self.tp_hist[0].push_peak(&self.tp_coeffs, yl);
            if stereo {
                let yr = self.pre_limiter_stage(1, hop_r[i]);
                self.pre_lim[1][i] = yr;
                d = d.max(self.tp_hist[1].push_peak(&self.tp_coeffs, yr));
            }
            self.tp_detect[i] = d;
        }

        // A'. Preview of the next hop through copies of the detector history (state untouched).
        //     The DC blocker is skipped (20 Hz: negligible for peaks); the current anti-shock
        //     gain is applied. Missing preview samples count as silence.
        let n_prev = if stereo {
            next_l.len().min(next_r.len())
        } else {
            next_l.len()
        }
        .min(TP_PREVIEW);
        let mut hist_l = self.tp_hist[0];
        let mut hist_r = self.tp_hist[1];
        for m in 0..TP_PREVIEW {
            let sanitize = |v: f32| if v.is_finite() { v } else { 0.0 };
            let yl = if m < n_prev {
                sanitize(next_l[m]) * self.shock_gain
            } else {
                0.0
            };
            self.pre_preview[0][m] = yl;
            let mut d = hist_l.push_peak(&self.tp_coeffs, yl);
            if stereo {
                let yr = if m < n_prev {
                    sanitize(next_r[m]) * self.shock_gain
                } else {
                    0.0
                };
                self.pre_preview[1][m] = yr;
                d = d.max(hist_r.push_peak(&self.tp_coeffs, yr));
            }
            self.tp_detect[HOP_SIZE + m] = d;
        }

        // B. Linked gain: instant attack on the intra-hop lookahead peak, smooth release,
        //    soft-knee level mapping.
        let c = self.ceiling_linear;
        for i in 0..HOP_SIZE {
            let end = i + TP_LOOKAHEAD;
            let mut peak = 0.0f32;
            for &d in &self.tp_detect[i..=end] {
                peak = peak.max(d);
            }
            if peak > self.lim_env {
                self.lim_env = peak;
            } else {
                self.lim_env += self.lim_release * (peak - self.lim_env);
            }
            if self.lim_env > c {
                self.safety_limiting_active = true;
            }
            self.lim_gain[i] = self.knee_gain(self.lim_env);
        }

        // C. Output True-Peak check. Gain changes inside the interpolation span can still push
        //    an inter-sample peak over the ceiling. Measure the would-be output (continuing from
        //    the real output history and into the preview) and, where an interpolated peak
        //    exceeds the aim, pull the gain down with a short raised-cosine dip around it.
        //    A pass that changes nothing is final and doubles as the output meter, so on
        //    material under the ceiling this costs one pass.
        let c_aim = c * TP_MARGIN;
        let n_ch = if stereo { 2 } else { 1 };
        let mut max_tp = 0.0f32;
        // Fast path (the common case): unity gain everywhere, nothing near the aim, and the
        // previous hop was also untouched. Then output == limiter input, so the input detector
        // already *is* the output meter and the correction passes have nothing to do.
        let transparent = self.prev_hop_transparent
            && self.lim_gain.iter().all(|&g| g == 1.0)
            && self.tp_detect.iter().all(|&d| d <= c_aim);
        self.prev_hop_transparent = transparent;
        let passes = if transparent {
            for ch in 0..n_ch {
                self.out_work[ch] = self.pre_lim[ch];
            }
            self.tp_out_next = self.tp_hist;
            for &d in &self.tp_detect[..HOP_SIZE] {
                max_tp = max_tp.max(d);
            }
            0..0
        } else {
            0..TP_FIX_PASSES + 1
        };
        for pass in passes {
            let last = pass == TP_FIX_PASSES; // measure only, no more corrections
            let mut changed = false;
            max_tp = 0.0;
            for ch in 0..n_ch {
                let mut hist = self.tp_out_hist[ch];
                let g_tail = self.lim_gain[HOP_SIZE - 1];
                for j in 0..HOP_SIZE + TP_PREVIEW {
                    if j == HOP_SIZE {
                        self.tp_out_next[ch] = hist;
                        if last {
                            break;
                        }
                    }
                    // Past the hop, assume the next hop keeps the current tail gain.
                    let out = if j < HOP_SIZE {
                        let o = (self.pre_lim[ch][j] * self.lim_gain[j]).clamp(-c, c);
                        self.out_work[ch][j] = o;
                        o
                    } else {
                        (self.pre_preview[ch][j - HOP_SIZE] * g_tail).clamp(-c, c)
                    };
                    let d = hist.push_peak(&self.tp_coeffs, out);
                    if j < HOP_SIZE {
                        max_tp = max_tp.max(d);
                    }
                    // Interpolation points of index j sit between j - TP_DELAY and j - TP_DELAY + 1.
                    let center = j as f32 - TP_DELAY as f32 + 0.5;
                    if !last && d > c_aim && center < HOP_SIZE as f32 {
                        changed = true;
                        self.safety_limiting_active = true;
                        let f = c_aim / d * 0.998;
                        let half = TP_DELAY as f32 + 1.5;
                        let lo = (center - half).ceil().max(0.0) as usize;
                        let hi = ((center + half).floor().max(0.0) as usize).min(HOP_SIZE - 1);
                        for k in lo..=hi {
                            let w = 0.5 * (1.0 + (PI * (k as f32 - center) / half).cos());
                            self.lim_gain[k] *= 1.0 - (1.0 - f) * w;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // D. Commit the final pass: outputs (hard sample clamp already applied as a last
        //    resort) and the output meter history.
        hop_l.copy_from_slice(&self.out_work[0]);
        if stereo {
            hop_r.copy_from_slice(&self.out_work[1]);
        }
        self.tp_out_hist = self.tp_out_next;
        let mut max_abs = 0.0f32;
        for ch in 0..n_ch {
            for &o in &self.out_work[ch] {
                max_abs = max_abs.max(o.abs());
            }
        }

        self.last_peak_out_dbfs = if max_abs > 1e-5 {
            20.0 * max_abs.log10()
        } else {
            -100.0
        };
        // Measured on the actual output (not clamped), so telemetry shows any overshoot.
        self.last_true_peak_dbfs = if max_tp > 1e-5 {
            20.0 * max_tp.log10()
        } else {
            -100.0
        };
    }
}

/// True-Peak interpolator history: a doubled ring buffer, so the newest `TP_TAPS` samples are
/// always one contiguous slice (newest first) without shifting memory on every sample.
#[derive(Clone, Copy)]
struct TpHistory {
    buf: [f32; 2 * TP_TAPS],
    pos: usize,
}

impl TpHistory {
    const fn new() -> Self {
        Self {
            buf: [0.0; 2 * TP_TAPS],
            pos: 0,
        }
    }

    /// Pushes `sample` and returns the oversampled True-Peak estimate of the newest
    /// interpolation points (and the sample itself). Phase 0 (the sample `TP_DELAY` ago) is
    /// skipped: it was already counted as `|sample|` when that sample was pushed.
    #[inline]
    fn push_peak(&mut self, coeffs: &[[f32; TP_TAPS]; TP_OS], sample: f32) -> f32 {
        self.pos = if self.pos == 0 {
            TP_TAPS - 1
        } else {
            self.pos - 1
        };
        self.buf[self.pos] = sample;
        self.buf[self.pos + TP_TAPS] = sample;
        let w = &self.buf[self.pos..self.pos + TP_TAPS];

        let mut tp = sample.abs();
        for c in &coeffs[1..] {
            let mut acc = 0.0f32;
            for t in 0..TP_TAPS {
                acc += c[t] * w[t];
            }
            tp = tp.max(acc.abs());
        }
        tp
    }
}

/// Builds the `TP_OS`-phase True-Peak interpolator: phase `p` evaluates the waveform at
/// `TP_DELAY - p / TP_OS` samples before the newest one (phase 0 is the sample itself), using a
/// Blackman-windowed sinc over `TP_TAPS` taps, DC-normalized per phase. The phases sit on an
/// exact `1 / TP_OS` grid between two samples, so the worst-case under-read stays small.
fn build_polyphase_sinc() -> [[f32; TP_TAPS]; TP_OS] {
    let half_span = TP_TAPS as f64 * 0.5;
    let mut phases = [[0.0f32; TP_TAPS]; TP_OS];
    for (p, phase) in phases.iter_mut().enumerate() {
        let frac = p as f64 / TP_OS as f64;
        let mut raw = [0.0f64; TP_TAPS];
        let mut sum = 0.0f64;
        for (t, r) in raw.iter_mut().enumerate() {
            // Distance (in samples) between tap t and the interpolation point.
            let x = t as f64 - TP_DELAY as f64 + frac;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            // Kaiser window over the tap span (flatter passband up to ~20 kHz than Blackman).
            let r_norm = (x / (half_span + 0.5)).clamp(-1.0, 1.0);
            let kaiser = bessel_i0(TP_KAISER_BETA * (1.0 - r_norm * r_norm).sqrt())
                / bessel_i0(TP_KAISER_BETA);
            *r = sinc * kaiser;
            sum += *r;
        }
        let inv = if sum.abs() > 1e-9 { 1.0 / sum } else { 1.0 };
        for (dst, &r) in phase.iter_mut().zip(raw.iter()) {
            *dst = (r * inv) as f32;
        }
    }
    phases
}

/// Zeroth-order modified Bessel function of the first kind (for the Kaiser window).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x * 0.5;
    for k in 1..40 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-14 * sum {
            break;
        }
    }
    sum
}

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}
