use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};

const MONO_HIST_LEN: usize = 1024;
const DECIM_LEN: usize = MONO_HIST_LEN / 2; // 512 samples at fs/2 (~24 kHz)
const SUBBLOCK_LEN: usize = 32; // 0.67 ms at 48 kHz

/// Causal psychoacoustic features extracted per 128-sample hop with zero allocations.
#[derive(Debug, Clone)]
pub struct FrameFeatures {
    pub band_energy: [f32; NUM_ERB_BANDS],
    pub bin_tonality: [f32; NUM_BINS],
    /// Normalized pitch autocorrelation peak in [0.0, 1.0] across 75 - 500 Hz.
    pub voicing: f32,
    /// Syllabic speech protection context in [0.0, 1.0] (protects consonants adjacent to vowels).
    pub speech_context: f32,
    /// F1: High-frequency (>1.5 kHz) sub-millisecond impulse & crest jump score in [0.0, 1.0].
    pub impulse_score: f32,
    /// F2: Positive spectral flux in 1.5 - 12 kHz ERB bands in [0.0, 1.0].
    pub hf_flux: f32,
    /// F3: Wet broadband flatness in 1.2 - 9 kHz (discriminates chewing/crunch vs /s/) in [0.0, 1.0].
    pub wet_flatness: f32,
    /// F4: 15 - 120 Hz envelope modulation roughness in 1.5 - 10 kHz in [0.0, 1.0].
    pub roughness_score: f32,
    /// F5: Leaky temporal density of unvoiced micro-impulses in [0.0, 1.0].
    pub burst_density: f32,
    /// F6: Sustained unvoiced turbulent airflow (600 Hz - 6 kHz) in [0.0, 1.0].
    pub airflow_score: f32,
    /// Total frame RMS energy in linear units.
    pub frame_rms: f32,
}

impl Default for FrameFeatures {
    fn default() -> Self {
        Self {
            band_energy: [0.0; NUM_ERB_BANDS],
            bin_tonality: [0.0; NUM_BINS],
            voicing: 0.0,
            speech_context: 0.0,
            impulse_score: 0.0,
            hf_flux: 0.0,
            wet_flatness: 0.0,
            roughness_score: 0.0,
            burst_density: 0.0,
            airflow_score: 0.0,
            frame_rms: 0.0,
        }
    }
}

/// 2nd-order biquad filter for causal high-pass impulse sensing.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn highpass(fc_hz: f32, sample_rate: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * (fc_hz / sample_rate).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

pub struct FeatureExtractor {
    sample_rate: u32,
    mono_hist: [f32; MONO_HIST_LEN],
    decim_buf: [f32; DECIM_LEN],
    hpf_1500: Biquad,
    prev_band_mag: [f32; NUM_ERB_BANDS],
    hf_bg_rms: f32,
    hf_env_fast: f32,
    hf_env_med: f32,
    burst_integrator: f32,
    speech_context: f32,
    room_turbulence_floor: f32,
    // Precomputed bin index ranges for current sample_rate
    bin_600: usize,
    bin_1200: usize,
    bin_4200: usize,
    bin_6000: usize,
    bin_9000: usize,
    band_low_end: usize,
    band_hf_start: usize,
    band_hf_end: usize,
    lag_min: usize,
    lag_max: usize,
}

impl FeatureExtractor {
    pub fn new(sample_rate: u32, erb: &ErbFilterbank) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let hz_to_bin = |hz: f32| -> usize {
            ((hz * 256.0 / sr).round() as usize).clamp(1, NUM_BINS - 1)
        };

        let mut band_low_end = 0;
        let mut band_hf_start = 0;
        let mut band_hf_end = NUM_ERB_BANDS - 1;
        for (b, &fc) in erb.band_centers_hz.iter().enumerate() {
            if fc <= 1800.0 {
                band_low_end = b;
            }
            if fc < 1500.0 {
                band_hf_start = b + 1;
            }
            if fc <= 12_000.0 {
                band_hf_end = b;
            }
        }
        band_hf_start = band_hf_start.min(NUM_ERB_BANDS - 1);
        band_hf_end = band_hf_end.max(band_hf_start);

        // Decimated sample rate is sr / 2. Pitch range: 75 Hz to 500 Hz.
        let dec_sr = sr * 0.5;
        let lag_min = ((dec_sr / 500.0).floor() as usize).clamp(16, 120);
        let lag_max = ((dec_sr / 75.0).ceil() as usize).clamp(lag_min + 10, DECIM_LEN - 160);

        Self {
            sample_rate,
            mono_hist: [0.0; MONO_HIST_LEN],
            decim_buf: [0.0; DECIM_LEN],
            hpf_1500: Biquad::highpass(1500.0, sr, 0.707),
            prev_band_mag: [0.0; NUM_ERB_BANDS],
            hf_bg_rms: 1e-4,
            hf_env_fast: 1e-5,
            hf_env_med: 1e-5,
            burst_integrator: 0.0,
            speech_context: 0.0,
            room_turbulence_floor: 1e-6,
            bin_600: hz_to_bin(600.0),
            bin_1200: hz_to_bin(1200.0),
            bin_4200: hz_to_bin(4200.0),
            bin_6000: hz_to_bin(6000.0),
            bin_9000: hz_to_bin(9000.0),
            band_low_end,
            band_hf_start,
            band_hf_end,
            lag_min,
            lag_max,
        }
    }

    pub fn reset(&mut self) {
        self.mono_hist.fill(0.0);
        self.decim_buf.fill(0.0);
        self.hpf_1500.reset();
        self.prev_band_mag.fill(0.0);
        self.hf_bg_rms = 1e-4;
        self.hf_env_fast = 1e-5;
        self.hf_env_med = 1e-5;
        self.burst_integrator = 0.0;
        self.speech_context = 0.0;
        self.room_turbulence_floor = 1e-6;
    }

    /// Extracts all causal features from the latest 128 mono samples and current FFT spectrum.
    pub fn extract(
        &mut self,
        new_mono_hop: &[f32; HOP_SIZE],
        mag_sq: &[f32; NUM_BINS],
        erb: &ErbFilterbank,
        out: &mut FrameFeatures,
    ) {
        // 1. Shift causal mono history and compute frame RMS
        self.mono_hist.copy_within(HOP_SIZE..MONO_HIST_LEN, 0);
        self.mono_hist[MONO_HIST_LEN - HOP_SIZE..].copy_from_slice(new_mono_hop);

        let mut frame_sq_sum = 0.0f32;
        for &s in new_mono_hop {
            frame_sq_sum += s * s;
        }
        out.frame_rms = (frame_sq_sum / HOP_SIZE as f32).sqrt();

        // 2. ERB band energy
        erb.bins_to_bands(mag_sq, &mut out.band_energy);

        // 3. Harmonic bin tonality (local spectral peak vs 4-neighbor median/mean)
        out.bin_tonality.fill(0.0);
        for k in 2..(NUM_BINS - 2) {
            let center = mag_sq[k];
            let neighbors = 0.25 * (mag_sq[k - 2] + mag_sq[k - 1] + mag_sq[k + 1] + mag_sq[k + 2]);
            let ratio = center / (neighbors + 1e-9);
            // Smooth mapping from ratio > 2.0 to [0, 1]
            out.bin_tonality[k] = ((ratio - 1.8) / 4.5).clamp(0.0, 1.0);
        }

        // 4. F1: High-frequency (>1.5 kHz) micro-impulse & roughness modulation
        let hop_dt = HOP_SIZE as f32 / self.sample_rate.max(16_000) as f32;
        let alpha_fast = 1.0 - (-hop_dt / 0.0028).exp();
        let alpha_med = 1.0 - (-hop_dt / 0.024).exp();
        let alpha_bg_up = 1.0 - (-hop_dt / 0.055).exp();
        let alpha_bg_down = 1.0 - (-hop_dt / 0.140).exp();

        let mut max_sub_rms = 0.0f32;
        let mut hf_sq_total = 0.0f32;
        let mut hf_abs_peak = 0.0f32;

        for chunk in new_mono_hop.chunks_exact(SUBBLOCK_LEN) {
            let mut sub_sq = 0.0f32;
            for &s in chunk {
                let hp = self.hpf_1500.process(s);
                let a = hp.abs();
                if a > hf_abs_peak {
                    hf_abs_peak = a;
                }
                sub_sq += hp * hp;
            }
            hf_sq_total += sub_sq;
            let sub_rms = (sub_sq / SUBBLOCK_LEN as f32).sqrt();
            if sub_rms > max_sub_rms {
                max_sub_rms = sub_rms;
            }
        }
        let hf_rms = (hf_sq_total / HOP_SIZE as f32).sqrt();

        // Update background HF floor asymmetrically (slow rise so transients stand out)
        let bg_alpha = if hf_rms > self.hf_bg_rms {
            alpha_bg_up
        } else {
            alpha_bg_down
        };
        self.hf_bg_rms += bg_alpha * (hf_rms - self.hf_bg_rms);

        let jump_ratio = max_sub_rms / (self.hf_bg_rms + 1e-4);
        let crest = hf_abs_peak / (hf_rms + 1e-5);
        // Require audible HF level (> -65 dBFS) so digital silence never triggers
        let hf_gate = ((hf_rms - 5e-4) / 2.5e-3).clamp(0.0, 1.0);
        let jump_score = ((jump_ratio - 1.7) / 3.5).clamp(0.0, 1.0);
        let crest_score = ((crest - 2.6) / 3.2).clamp(0.0, 1.0);
        out.impulse_score = hf_gate * (0.65 * jump_score + 0.35 * crest_score).clamp(0.0, 1.0);

        // F4: Envelope roughness (15 - 120 Hz modulation on HF envelope)
        self.hf_env_fast += alpha_fast * (hf_rms - self.hf_env_fast);
        self.hf_env_med += alpha_med * (hf_rms - self.hf_env_med);
        let mod_depth = (self.hf_env_fast - self.hf_env_med).abs() / (self.hf_env_med + 1e-4);
        out.roughness_score = hf_gate * ((mod_depth - 0.16) / 0.55).clamp(0.0, 1.0);

        // 5. F2: Positive spectral flux in 1.5 - 12 kHz ERB bands
        let mut flux_pos = 0.0f32;
        let mut mag_sum = 0.0f32;
        for b in self.band_hf_start..=self.band_hf_end {
            let m = out.band_energy[b].sqrt();
            let diff = (m - self.prev_band_mag[b]).max(0.0);
            flux_pos += diff;
            mag_sum += m;
        }
        for (b, prev) in self.prev_band_mag.iter_mut().enumerate() {
            *prev = out.band_energy[b].sqrt();
        }
        out.hf_flux = hf_gate * ((flux_pos / (mag_sum + 1e-4) - 0.12) / 0.45).clamp(0.0, 1.0);

        // 6. Pitch / Voicing detection across 75 - 500 Hz (male + female + laughter)
        out.voicing = self.compute_voicing(out.frame_rms, &out.band_energy);

        // Update syllabic speech context
        let mut low_mid_e = 0.0f32;
        for b in 0..=self.band_low_end {
            low_mid_e += out.band_energy[b];
        }
        let voice_present = if out.voicing > 0.52 && low_mid_e > 1e-7 {
            out.voicing
        } else {
            0.0
        };
        let sc_alpha = if voice_present > self.speech_context {
            1.0 - (-hop_dt / 0.012).exp()
        } else {
            1.0 - (-hop_dt / 0.085).exp()
        };
        self.speech_context += sc_alpha * (voice_present - self.speech_context);
        out.speech_context = self.speech_context.clamp(0.0, 1.0);

        // 7. F3: Wet broadband flatness (1.2 - 9 kHz), penalized if energy is purely >4.2 kHz /s/
        let mut log_sum = 0.0f32;
        let mut arith_sum = 0.0f32;
        let mut count = 0usize;
        let mut e_1200_4200 = 0.0f32;
        let mut e_4200_9000 = 0.0f32;
        for k in self.bin_1200..=self.bin_9000 {
            let p = mag_sq[k].max(1e-12);
            log_sum += p.ln();
            arith_sum += p;
            count += 1;
            if k < self.bin_4200 {
                e_1200_4200 += mag_sq[k];
            } else {
                e_4200_9000 += mag_sq[k];
            }
        }
        let flatness = if count > 0 && arith_sum > 1e-9 {
            ((log_sum / count as f32).exp() / (arith_sum / count as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Pure /s/ has very dominant >4.2 kHz energy during speech context; wet crunch spans both
        let low_hf_ratio = e_1200_4200 / (e_1200_4200 + e_4200_9000 + 1e-9);
        let sibilant_guard = if out.speech_context > 0.35 && low_hf_ratio < 0.28 {
            0.35
        } else {
            1.0
        };
        out.wet_flatness = hf_gate * sibilant_guard * ((flatness - 0.14) / 0.45).clamp(0.0, 1.0);

        // 8. F5: Temporal burst density of unvoiced impulsive frames
        let burst_hit = if out.impulse_score > 0.32 && out.voicing < 0.50 {
            1.0
        } else {
            0.0
        };
        let burst_alpha = if burst_hit > self.burst_integrator {
            1.0 - (-hop_dt / 0.08).exp()
        } else {
            1.0 - (-hop_dt / 0.85).exp()
        };
        self.burst_integrator += burst_alpha * (burst_hit - self.burst_integrator);
        out.burst_density = self.burst_integrator.clamp(0.0, 1.0);

        // 9. F6: Sustained unvoiced turbulent airflow (600 Hz - 6 kHz)
        let mut turb_e = 0.0f32;
        for &p in &mag_sq[self.bin_600..=self.bin_6000] {
            turb_e += p;
        }
        let turb_rms = (turb_e / ((self.bin_6000 - self.bin_600 + 1) as f32)).sqrt();
        // Slowly track stationary room noise floor
        let floor_alpha = if turb_rms < self.room_turbulence_floor {
            1.0 - (-hop_dt / 0.15).exp()
        } else {
            1.0 - (-hop_dt / 2.5).exp()
        };
        self.room_turbulence_floor += floor_alpha * (turb_rms - self.room_turbulence_floor);

        let turb_excess = ((turb_rms / (self.room_turbulence_floor * 1.8 + 2e-4)) - 1.0).clamp(0.0, 1.0);
        let unvoiced_gate = (1.0 - out.voicing * 1.25).clamp(0.0, 1.0);
        let airflow_flat = ((flatness - 0.12) / 0.40).clamp(0.0, 1.0);
        out.airflow_score = (turb_excess * unvoiced_gate * (0.4 + 0.6 * airflow_flat)).clamp(0.0, 1.0);
    }

    fn compute_voicing(&mut self, frame_rms: f32, band_energy: &[f32; NUM_ERB_BANDS]) -> f32 {
        if frame_rms < 1.5e-3 {
            return 0.0;
        }

        // Check that there is meaningful energy below ~1.8 kHz (fundamental + F1/F2)
        let mut low_e = 0.0f32;
        let mut high_e = 0.0f32;
        for (b, &e) in band_energy.iter().enumerate() {
            if b <= self.band_low_end {
                low_e += e;
            } else {
                high_e += e;
            }
        }
        let low_ratio = low_e / (low_e + high_e + 1e-10);
        if low_ratio < 0.12 {
            return 0.0;
        }

        // Decimate causal mono history by 2 with 2-tap averaging
        for (i, dst) in self.decim_buf.iter_mut().enumerate() {
            let idx = i * 2;
            *dst = 0.5 * (self.mono_hist[idx] + self.mono_hist[idx + 1]);
        }

        const WIN: usize = 128;
        let ref_start = DECIM_LEN - WIN;
        let mut e_ref = 0.0f32;
        for &s in &self.decim_buf[ref_start..DECIM_LEN] {
            e_ref += s * s;
        }
        if e_ref < 1e-6 {
            return 0.0;
        }

        let norm_corr_at = |lag: usize| -> f32 {
            let cand_start = ref_start - lag;
            let mut dot = 0.0f32;
            let mut e_cand = 0.0f32;
            for i in 0..WIN {
                let a = self.decim_buf[ref_start + i];
                let b = self.decim_buf[cand_start + i];
                dot += a * b;
                e_cand += b * b;
            }
            let denom = (e_ref * e_cand).sqrt();
            if denom > 1e-8 {
                dot / denom
            } else {
                0.0
            }
        };

        // Coarse search (step 2) over 75 - 500 Hz, then refine ±1 around best lag
        let mut best_lag = self.lag_min;
        let mut best_corr = -1.0f32;
        let mut lag = self.lag_min;
        while lag <= self.lag_max {
            let c = norm_corr_at(lag);
            if c > best_corr {
                best_corr = c;
                best_lag = lag;
            }
            lag += 2;
        }
        if best_lag > self.lag_min {
            let c_prev = norm_corr_at(best_lag - 1);
            if c_prev > best_corr {
                best_corr = c_prev;
            }
        }
        if best_lag < self.lag_max {
            let c_next = norm_corr_at(best_lag + 1);
            if c_next > best_corr {
                best_corr = c_next;
            }
        }

        // Map correlation [0.42 .. 0.88] -> [0.0 .. 1.0] weighted by low-band presence
        let raw_v = ((best_corr - 0.42) / 0.46).clamp(0.0, 1.0);
        let low_boost = ((low_ratio - 0.10) / 0.25).clamp(0.0, 1.0);
        (raw_v * (0.45 + 0.55 * low_boost)).clamp(0.0, 1.0)
    }
}
