use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};

const MONO_HIST_LEN: usize = 1024;
const DECIM_LEN: usize = MONO_HIST_LEN / 2; // 512 samples at fs/2 (~24 kHz)
const SUBBLOCK_LEN: usize = 32; // 0.67 ms at 48 kHz

/// Causal psychoacoustic features extracted per 128-sample hop with zero allocations.
#[derive(Debug, Clone)]
pub struct FrameFeatures {
    pub band_energy: [f32; NUM_ERB_BANDS],
    /// Causal temporal-smoothed log ERB energy derivative grouped into 6 macro regions.
    pub macro_band_delta: [f32; 6],
    /// Causal harmonic/tonal mask per FFT bin (protects vocal/musical harmonics).
    pub bin_tonality: [f32; NUM_BINS],
    /// Causal transient/impulsive excess per FFT bin (targets wet clicks & crunches).
    pub bin_transient_ratio: [f32; NUM_BINS],
    /// Normalized pitch autocorrelation + harmonic comb peak in [0.0, 1.0] across 70 - 800 Hz.
    pub voicing: f32,
    /// Normalized estimated pitch frequency in [0.0, 1.0] (0 = 70 Hz, 1 = 800 Hz).
    pub pitch_norm: f32,
    /// Harmonic comb coherence across vocal bands [0.0, 1.0].
    pub harmonic_comb_ratio: f32,
    /// Syllabic speech protection context in [0.0, 1.0] (protects consonants adjacent to vowels).
    pub speech_context: f32,
    /// F1: High-frequency (>1.5 kHz) sub-millisecond impulse & crest jump score in [0.0, 1.0].
    pub impulse_score: f32,
    /// Pre-detection impulse score computed on the incoming hop (2.67 ms ahead of WOLA output).
    pub pre_impulse_score: f32,
    /// F2: Positive spectral flux in 1.5 - 12 kHz ERB bands in [0.0, 1.0].
    pub hf_flux: f32,
    /// F3: Wet broadband flatness in 1.2 - 10 kHz (discriminates chewing/crunch vs /s/) in [0.0, 1.0].
    pub wet_flatness: f32,
    /// F4: 15 - 120 Hz envelope modulation roughness in 1.5 - 10 kHz in [0.0, 1.0].
    pub roughness_score: f32,
    /// F5: Leaky temporal density of unvoiced micro-impulses in [0.0, 1.0].
    pub burst_density: f32,
    /// F6: Sustained unvoiced turbulent airflow (450 Hz - 6 kHz) in [0.0, 1.0].
    pub airflow_score: f32,
    /// F7: Structural low-frequency impact score (25 - 150 Hz non-harmonic thumps) in [0.0, 1.0].
    pub sub_bass_impact_score: f32,
    /// Total frame RMS energy in linear units.
    pub frame_rms: f32,
}

impl Default for FrameFeatures {
    fn default() -> Self {
        Self {
            band_energy: [0.0; NUM_ERB_BANDS],
            macro_band_delta: [0.0; 6],
            bin_tonality: [0.0; NUM_BINS],
            bin_transient_ratio: [0.0; NUM_BINS],
            voicing: 0.0,
            pitch_norm: 0.0,
            harmonic_comb_ratio: 0.0,
            speech_context: 0.0,
            impulse_score: 0.0,
            pre_impulse_score: 0.0,
            hf_flux: 0.0,
            wet_flatness: 0.0,
            roughness_score: 0.0,
            burst_density: 0.0,
            airflow_score: 0.0,
            sub_bass_impact_score: 0.0,
            frame_rms: 0.0,
        }
    }
}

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
    hpf_2200_pre: Biquad,
    prev_band_mag: [f32; NUM_ERB_BANDS],
    prev_macro_log: [f32; 6],
    /// Temporal smoothed bin power (8 ms) for harmonic/tonal stability.
    bin_power_short: [f32; NUM_BINS],
    /// Slow bin magnitude floor (25 ms) for causal transient/impulsive separation.
    bin_mag_slow: [f32; NUM_BINS],
    hf_bg_rms: f32,
    pre_hf_bg_rms: f32,
    hf_env_fast: f32,
    hf_env_med: f32,
    burst_integrator: f32,
    speech_context: f32,
    room_turbulence_floor: f32,
    sub_bass_bg: f32,
    // Precomputed bin and band indices
    bin_150: usize,
    bin_450: usize,
    bin_1200: usize,
    bin_4200: usize,
    bin_6000: usize,
    bin_9500: usize,
    band_sub_end: usize,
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
            ((hz * FFT_SIZE as f32 / sr).round() as usize).clamp(1, NUM_BINS - 1)
        };

        let mut band_sub_end = 0;
        let mut band_low_end = 0;
        let mut band_hf_start = 0;
        let mut band_hf_end = NUM_ERB_BANDS - 1;
        for (b, &fc) in erb.band_centers_hz.iter().enumerate() {
            if fc <= 155.0 {
                band_sub_end = b;
            }
            if fc <= 2000.0 {
                band_low_end = b;
            }
            if fc < 1500.0 {
                band_hf_start = b + 1;
            }
            if fc <= 12_500.0 {
                band_hf_end = b;
            }
        }
        band_hf_start = band_hf_start.min(NUM_ERB_BANDS - 1);
        band_hf_end = band_hf_end.max(band_hf_start);

        // Decimated sample rate is sr / 2 (~24 kHz). Extended pitch range: 70 Hz - 800 Hz
        // Covers deep male voices, female speech, high-pitched laughter (300-650 Hz), and singing.
        let dec_sr = sr * 0.5;
        let lag_min = ((dec_sr / 800.0).floor() as usize).clamp(12, 80);
        let lag_max = ((dec_sr / 70.0).ceil() as usize).clamp(lag_min + 20, DECIM_LEN - 130);

        Self {
            sample_rate,
            mono_hist: [0.0; MONO_HIST_LEN],
            decim_buf: [0.0; DECIM_LEN],
            hpf_1500: Biquad::highpass(1500.0, sr, 0.707),
            hpf_2200_pre: Biquad::highpass(2200.0, sr, 0.707),
            prev_band_mag: [0.0; NUM_ERB_BANDS],
            prev_macro_log: [0.0; 6],
            bin_power_short: [0.0; NUM_BINS],
            bin_mag_slow: [0.0; NUM_BINS],
            hf_bg_rms: 1e-4,
            pre_hf_bg_rms: 1e-4,
            hf_env_fast: 1e-5,
            hf_env_med: 1e-5,
            burst_integrator: 0.0,
            speech_context: 0.0,
            room_turbulence_floor: 1e-6,
            sub_bass_bg: 1e-4,
            bin_150: hz_to_bin(150.0),
            bin_450: hz_to_bin(450.0),
            bin_1200: hz_to_bin(1200.0),
            bin_4200: hz_to_bin(4200.0),
            bin_6000: hz_to_bin(6000.0),
            bin_9500: hz_to_bin(9500.0),
            band_sub_end,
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
        self.hpf_2200_pre.reset();
        self.prev_band_mag.fill(0.0);
        self.prev_macro_log.fill(0.0);
        self.bin_power_short.fill(0.0);
        self.bin_mag_slow.fill(0.0);
        self.hf_bg_rms = 1e-4;
        self.pre_hf_bg_rms = 1e-4;
        self.hf_env_fast = 1e-5;
        self.hf_env_med = 1e-5;
        self.burst_integrator = 0.0;
        self.speech_context = 0.0;
        self.room_turbulence_floor = 1e-6;
        self.sub_bass_bg = 1e-4;
    }

    /// Extracts all causal features from the latest 128 mono samples (`new_mono_hop`, which
    /// sits 2.67 ms ahead of the WOLA output hop) and the 512-point asymmetric FFT spectrum.
    pub fn extract(
        &mut self,
        new_mono_hop: &[f32; HOP_SIZE],
        mag_sq: &[f32; NUM_BINS],
        erb: &ErbFilterbank,
        out: &mut FrameFeatures,
    ) {
        let sr = self.sample_rate.max(16_000) as f32;
        let hop_dt = HOP_SIZE as f32 / sr;

        // 1. Shift causal mono history and compute frame RMS
        self.mono_hist.copy_within(HOP_SIZE..MONO_HIST_LEN, 0);
        self.mono_hist[MONO_HIST_LEN - HOP_SIZE..].copy_from_slice(new_mono_hop);

        let mut frame_sq_sum = 0.0f32;
        for &s in new_mono_hop {
            frame_sq_sum += s * s;
        }
        out.frame_rms = (frame_sq_sum / HOP_SIZE as f32).sqrt();

        // 2. 32-band ERB energy + 6 macro-band log derivatives
        erb.bins_to_bands(mag_sq, &mut out.band_energy);
        let mut macro_cur = [0.0f32; 6];
        for (b, &e) in out.band_energy.iter().enumerate() {
            let fc = erb.band_centers_hz[b];
            let g = if fc < 160.0 {
                0
            } else if fc < 500.0 {
                1
            } else if fc < 1200.0 {
                2
            } else if fc < 2800.0 {
                3
            } else if fc < 8500.0 {
                4
            } else {
                5
            };
            macro_cur[g] += e;
        }
        for g in 0..6 {
            let log_e = (macro_cur[g] + 1e-9).ln() * 0.1;
            out.macro_band_delta[g] = (log_e - self.prev_macro_log[g]).clamp(-2.0, 2.0);
            self.prev_macro_log[g] = log_e;
        }

        // 3. Causal Tonal vs. Transient spectral separation (512-pt, Δf = 93.75 Hz)
        let alpha_short = 1.0 - (-hop_dt / 0.008).exp();
        let alpha_slow = 1.0 - (-hop_dt / 0.025).exp();
        for k in 0..NUM_BINS {
            let p = mag_sq[k];
            self.bin_power_short[k] += alpha_short * (p - self.bin_power_short[k]);
            let m = p.sqrt();
            self.bin_mag_slow[k] += alpha_slow * (m - self.bin_mag_slow[k]);
        }

        out.bin_tonality.fill(0.0);
        out.bin_transient_ratio.fill(0.0);
        let mut tonal_sum = 0.0f32;
        let mut tonal_bins = 0usize;
        let mut hf_transient_bins = 0usize;
        let mut hf_total_bins = 0usize;

        for k in 2..(NUM_BINS - 2) {
            // Horizontal (temporal-smoothed) crest vs spectral neighbors -> harmonic tone
            let center_s = self.bin_power_short[k];
            let neighbors = 0.5 * (mag_sq[k - 2] + mag_sq[k + 2]);
            let tonal = (((center_s / (neighbors + 1e-9)) - 1.65) / 4.2).clamp(0.0, 1.0);
            out.bin_tonality[k] = tonal;
            if erb.bin_freqs_hz[k] >= 120.0 && erb.bin_freqs_hz[k] <= 4200.0 {
                tonal_sum += tonal;
                tonal_bins += 1;
            }

            // Vertical onset spike above 25 ms slow floor -> impulsive/transient component
            let m = mag_sq[k].sqrt();
            let excess = (m - 1.45 * self.bin_mag_slow[k]).max(0.0) / (m + 1e-5);
            out.bin_transient_ratio[k] = (excess * 1.4).clamp(0.0, 1.0);
            if erb.bin_freqs_hz[k] >= 1800.0 && erb.bin_freqs_hz[k] <= 10_500.0 {
                hf_total_bins += 1;
                if out.bin_transient_ratio[k] > 0.25 {
                    hf_transient_bins += 1;
                }
            }
        }
        // Broadband verticality check: true clicks light up >=35% of HF bins simultaneously
        let vertical_coherence = if hf_total_bins > 0 {
            let frac = hf_transient_bins as f32 / hf_total_bins as f32;
            ((frac - 0.25) / 0.45).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for k in 2..(NUM_BINS - 2) {
            if erb.bin_freqs_hz[k] >= 1800.0 {
                out.bin_transient_ratio[k] *= 0.35 + 0.65 * vertical_coherence;
            }
        }

        // 4. F1: High-frequency (>1.5 kHz) impulse & zero-cost 2.67 ms pre-detection (>2.2 kHz)
        let alpha_fast = 1.0 - (-hop_dt / 0.0028).exp();
        let alpha_med = 1.0 - (-hop_dt / 0.024).exp();
        let alpha_bg_up = 1.0 - (-hop_dt / 0.055).exp();
        let alpha_bg_down = 1.0 - (-hop_dt / 0.140).exp();

        let mut max_sub_rms = 0.0f32;
        let mut hf_sq_total = 0.0f32;
        let mut hf_abs_peak = 0.0f32;

        let mut pre_max_sub_rms = 0.0f32;
        let mut pre_sq_total = 0.0f32;
        let mut pre_abs_peak = 0.0f32;

        for chunk in new_mono_hop.chunks_exact(SUBBLOCK_LEN) {
            let mut sub_sq = 0.0f32;
            let mut pre_sub_sq = 0.0f32;
            for &s in chunk {
                let hp = self.hpf_1500.process(s);
                hf_abs_peak = hf_abs_peak.max(hp.abs());
                sub_sq += hp * hp;

                let pre = self.hpf_2200_pre.process(s);
                pre_abs_peak = pre_abs_peak.max(pre.abs());
                pre_sub_sq += pre * pre;
            }
            hf_sq_total += sub_sq;
            pre_sq_total += pre_sub_sq;
            max_sub_rms = max_sub_rms.max((sub_sq / SUBBLOCK_LEN as f32).sqrt());
            pre_max_sub_rms = pre_max_sub_rms.max((pre_sub_sq / SUBBLOCK_LEN as f32).sqrt());
        }
        let hf_rms = (hf_sq_total / HOP_SIZE as f32).sqrt();
        let pre_rms = (pre_sq_total / HOP_SIZE as f32).sqrt();

        let bg_alpha = if hf_rms > self.hf_bg_rms {
            alpha_bg_up
        } else {
            alpha_bg_down
        };
        self.hf_bg_rms += bg_alpha * (hf_rms - self.hf_bg_rms);

        let pre_bg_alpha = if pre_rms > self.pre_hf_bg_rms {
            alpha_bg_up
        } else {
            alpha_bg_down
        };
        self.pre_hf_bg_rms += pre_bg_alpha * (pre_rms - self.pre_hf_bg_rms);

        let hf_gate = ((hf_rms - 5e-4) / 2.5e-3).clamp(0.0, 1.0);
        let jump_score = ((max_sub_rms / (self.hf_bg_rms + 1e-4) - 1.65) / 3.4).clamp(0.0, 1.0);
        let crest_score = ((hf_abs_peak / (hf_rms + 1e-5) - 2.5) / 3.1).clamp(0.0, 1.0);
        out.impulse_score = hf_gate
            * (0.55 * jump_score + 0.30 * crest_score + 0.15 * vertical_coherence).clamp(0.0, 1.0);

        let pre_gate = ((pre_rms - 4e-4) / 2.2e-3).clamp(0.0, 1.0);
        let pre_jump =
            ((pre_max_sub_rms / (self.pre_hf_bg_rms + 1e-4) - 1.55) / 3.0).clamp(0.0, 1.0);
        let pre_crest = ((pre_abs_peak / (pre_rms + 1e-5) - 2.4) / 3.0).clamp(0.0, 1.0);
        out.pre_impulse_score = pre_gate * (0.60 * pre_jump + 0.40 * pre_crest).clamp(0.0, 1.0);

        // F4: Envelope roughness (15 - 120 Hz modulation on HF envelope)
        self.hf_env_fast += alpha_fast * (hf_rms - self.hf_env_fast);
        self.hf_env_med += alpha_med * (hf_rms - self.hf_env_med);
        let mod_depth = (self.hf_env_fast - self.hf_env_med).abs() / (self.hf_env_med + 1e-4);
        out.roughness_score = hf_gate * ((mod_depth - 0.15) / 0.52).clamp(0.0, 1.0);

        // 5. F2: Positive spectral flux in 1.5 - 12.5 kHz ERB bands
        let mut flux_pos = 0.0f32;
        let mut mag_sum = 0.0f32;
        for b in self.band_hf_start..=self.band_hf_end {
            let m = out.band_energy[b].sqrt();
            flux_pos += (m - self.prev_band_mag[b]).max(0.0);
            mag_sum += m;
        }
        for (b, prev) in self.prev_band_mag.iter_mut().enumerate() {
            *prev = out.band_energy[b].sqrt();
        }
        out.hf_flux = hf_gate * ((flux_pos / (mag_sum + 1e-4) - 0.12) / 0.44).clamp(0.0, 1.0);

        // 6. Extended Pitch / Voicing (70 - 800 Hz) + Harmonic Comb Score
        let (ac_voicing, est_pitch_hz) =
            self.compute_voicing_70_800(out.frame_rms, &out.band_energy);
        let harmonic_comb = self.compute_harmonic_comb(est_pitch_hz, mag_sq, sr);
        let mean_tonal = if tonal_bins > 0 {
            (tonal_sum / tonal_bins as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.harmonic_comb_ratio = (0.65 * harmonic_comb + 0.35 * mean_tonal).clamp(0.0, 1.0);
        out.voicing = (0.78 * ac_voicing + 0.22 * out.harmonic_comb_ratio).clamp(0.0, 1.0);
        out.pitch_norm = ((est_pitch_hz - 70.0) / 730.0).clamp(0.0, 1.0);

        // Update syllabic speech context
        let mut low_mid_e = 0.0f32;
        for b in 0..=self.band_low_end {
            low_mid_e += out.band_energy[b];
        }
        let voice_present = if out.voicing > 0.48 && low_mid_e > 1e-7 {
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

        // 7. F3: Wet broadband flatness (1.2 - 9.5 kHz) with Korean/English /s/ guard
        let mut log_sum = 0.0f32;
        let mut arith_sum = 0.0f32;
        let mut count = 0usize;
        let mut e_1200_4200 = 0.0f32;
        let mut e_4200_9500 = 0.0f32;
        for k in self.bin_1200..=self.bin_9500 {
            let p = mag_sq[k].max(1e-12);
            log_sum += p.ln();
            arith_sum += p;
            count += 1;
            if k < self.bin_4200 {
                e_1200_4200 += mag_sq[k];
            } else {
                e_4200_9500 += mag_sq[k];
            }
        }
        let flatness = if count > 0 && arith_sum > 1e-9 {
            ((log_sum / count as f32).exp() / (arith_sum / count as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let low_hf_ratio = e_1200_4200 / (e_1200_4200 + e_4200_9500 + 1e-9);
        // Protect pure speech /s/ (concentrated >4.2 kHz with low crest during speech context)
        let sibilant_guard =
            if out.speech_context > 0.35 && low_hf_ratio < 0.28 && out.impulse_score < 0.35 {
                0.30
            } else {
                1.0
            };
        out.wet_flatness = hf_gate * sibilant_guard * ((flatness - 0.14) / 0.44).clamp(0.0, 1.0);

        // 8. F5: Temporal burst density of unvoiced impulsive frames
        let burst_hit = if out.impulse_score > 0.30 && out.voicing < 0.52 {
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

        // 9. F6: Sustained unvoiced turbulent airflow (450 Hz - 6 kHz)
        let mut turb_e = 0.0f32;
        for &p in &mag_sq[self.bin_450..=self.bin_6000] {
            turb_e += p;
        }
        let turb_rms = (turb_e / ((self.bin_6000 - self.bin_450 + 1) as f32)).sqrt();
        let floor_alpha = if turb_rms < self.room_turbulence_floor {
            1.0 - (-hop_dt / 0.15).exp()
        } else {
            1.0 - (-hop_dt / 2.5).exp()
        };
        self.room_turbulence_floor += floor_alpha * (turb_rms - self.room_turbulence_floor);

        let turb_excess =
            ((turb_rms / (self.room_turbulence_floor * 1.8 + 2e-4)) - 1.0).clamp(0.0, 1.0);
        let unvoiced_gate = (1.0 - out.voicing * 1.25).clamp(0.0, 1.0);
        let airflow_flat = ((flatness - 0.12) / 0.40).clamp(0.0, 1.0);
        out.airflow_score =
            (turb_excess * unvoiced_gate * (0.4 + 0.6 * airflow_flat)).clamp(0.0, 1.0);

        // 10. F7: Structural sub-bass impacts (25 - 150 Hz non-harmonic thumps)
        let mut sub_e = 0.0f32;
        for b in 0..=self.band_sub_end {
            sub_e += out.band_energy[b];
        }
        let mut mid_e = 0.0f32;
        for &p in &mag_sq[self.bin_150..=self.bin_1200] {
            mid_e += p;
        }
        let sub_rms = sub_e.sqrt();
        let sub_alpha = if sub_rms < self.sub_bass_bg {
            1.0 - (-hop_dt / 0.10).exp()
        } else {
            1.0 - (-hop_dt / 0.40).exp()
        };
        self.sub_bass_bg += sub_alpha * (sub_rms - self.sub_bass_bg);
        let sub_jump = ((sub_rms / (self.sub_bass_bg + 1e-4)) - 1.35).clamp(0.0, 2.5) / 2.5;
        let sub_dominance = (sub_e / (sub_e + mid_e * 0.15 + 1e-9)).clamp(0.0, 1.0);
        let sub_gate = ((sub_rms - 0.01) / 0.04).clamp(0.0, 1.0);
        out.sub_bass_impact_score =
            (sub_gate * sub_dominance * (0.45 + 0.55 * sub_jump) * (1.0 - 0.6 * out.voicing))
                .clamp(0.0, 1.0);
    }

    fn compute_voicing_70_800(
        &mut self,
        frame_rms: f32,
        band_energy: &[f32; NUM_ERB_BANDS],
    ) -> (f32, f32) {
        if frame_rms < 1.5e-3 {
            return (0.0, 0.0);
        }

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
            return (0.0, 0.0);
        }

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
            return (0.0, 0.0);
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
                best_lag -= 1;
            }
        }
        if best_lag < self.lag_max {
            let c_next = norm_corr_at(best_lag + 1);
            if c_next > best_corr {
                best_corr = c_next;
                best_lag += 1;
            }
        }

        let dec_sr = self.sample_rate.max(16_000) as f32 * 0.5;
        let est_pitch_hz = dec_sr / best_lag.max(1) as f32;
        let raw_v = ((best_corr - 0.40) / 0.46).clamp(0.0, 1.0);
        let low_boost = ((low_ratio - 0.10) / 0.24).clamp(0.0, 1.0);
        (
            (raw_v * (0.45 + 0.55 * low_boost)).clamp(0.0, 1.0),
            est_pitch_hz,
        )
    }

    /// Evaluates harmonic comb energy at integer multiples `n * f0` (`n = 1..6`) vs inter-harmonic valleys
    /// on the 512-point (`93.75 Hz`/bin) spectrum to strongly protect high-pitched laughter and singing.
    fn compute_harmonic_comb(&self, f0_hz: f32, mag_sq: &[f32; NUM_BINS], sr: f32) -> f32 {
        if !(70.0..=820.0).contains(&f0_hz) {
            return 0.0;
        }
        let bin_hz = sr / FFT_SIZE as f32;
        let mut harm_e = 0.0f32;
        let mut valley_e = 0.0f32;
        for n in 1..=6 {
            let fh = f0_hz * n as f32;
            let k = (fh / bin_hz).round() as usize;
            if k >= NUM_BINS - 1 {
                break;
            }
            harm_e += mag_sq[k]
                .max(mag_sq[k.saturating_sub(1)])
                .max(mag_sq[(k + 1).min(NUM_BINS - 1)]);

            let fv = f0_hz * (n as f32 + 0.5);
            let kv = (fv / bin_hz).round() as usize;
            if kv > 0 && kv < NUM_BINS {
                valley_e += mag_sq[kv];
            }
        }
        let ratio = harm_e / (valley_e + 1e-8);
        ((ratio - 1.8) / 5.5).clamp(0.0, 1.0)
    }
}
