use std::f32::consts::PI;

/// Asymmetric WOLA geometry (Mauler & Martin, 2007):
/// - Analysis window length = 512 samples (Δf = 93.75 Hz @ 48 kHz, 2x spectral resolution)
/// - Active synthesis overlap length = 256 samples
/// - Hop size = 128 samples (2.67 ms @ 48 kHz)
/// - Total streaming algorithmic latency = 256 samples (5.33 ms @ 48 kHz, unchanged!)
pub const FFT_SIZE: usize = 512;
pub const SYNTH_LEN: usize = 256;
pub const HOP_SIZE: usize = 128;
pub const NUM_BINS: usize = FFT_SIZE / 2 + 1; // 257
pub const NUM_ERB_BANDS: usize = 32;

/// Glasberg-Moore ERB-rate scale conversion: Hz -> ERB number.
#[inline]
pub fn hz_to_erb_rate(hz: f32) -> f32 {
    21.4 * (4.37e-3 * hz.max(0.0) + 1.0).log10()
}

/// Inverse Glasberg-Moore ERB-rate conversion: ERB number -> Hz.
#[inline]
pub fn erb_rate_to_hz(erb: f32) -> f32 {
    (10.0f32.powf(erb / 21.4) - 1.0) / 4.37e-3
}

/// IEC 61672-1 A-weighting linear power gain at frequency `f` Hz.
pub fn a_weighting_power(f: f32) -> f32 {
    let f2 = (f.max(10.0) as f64).powi(2);
    let c1 = 12194.0_f64.powi(2);
    let c2 = 20.6_f64.powi(2);
    let c3 = 107.7_f64.powi(2);
    let c4 = 737.9_f64.powi(2);
    let num = c1 * f2 * f2;
    let den = (f2 + c2) * ((f2 + c3) * (f2 + c4)).sqrt() * (f2 + c1);
    // Normalize so 1000 Hz has gain 1.0 (0 dB)
    let ra = num / den;
    let f1k = 1000.0_f64.powi(2);
    let ra_1k = (c1 * f1k * f1k) / ((f1k + c2) * ((f1k + c3) * (f1k + c4)).sqrt() * (f1k + c1));
    let gain = ra / ra_1k;
    (gain * gain) as f32
}

/// Precomputed 32-band ERB filterbank (`30 Hz - 20 kHz`) and exact-reconstruction
/// asymmetric WOLA analysis/synthesis windows (`N = 512`, `Hop = 128`, latency = `256`).
#[derive(Debug, Clone)]
pub struct ErbFilterbank {
    pub sample_rate: u32,
    pub band_centers_hz: [f32; NUM_ERB_BANDS],
    pub band_a_weight_power: [f32; NUM_ERB_BANDS],
    pub bin_freqs_hz: [f32; NUM_BINS],
    /// Weight of band `b` at bin `k` (`sum_b weights[b][k] == 1.0`).
    weights: [[f32; NUM_BINS]; NUM_ERB_BANDS],
    /// Normalization factor per band for average bin power.
    band_norm: [f32; NUM_ERB_BANDS],
    /// Asymmetric causal analysis window (length 512).
    pub analysis_window: [f32; FFT_SIZE],
    /// Asymmetric synthesis window for the recent 256 samples (`[256..512]` of IFFT).
    /// Satisfies `w_a[256+m]*w_s[m] + w_a[384+m]*w_s[128+m] == 1.0` identically.
    pub synthesis_window: [f32; SYNTH_LEN],
}

impl ErbFilterbank {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let nyquist = sr * 0.5;

        // Build exact-reconstruction asymmetric WOLA window pair:
        // Long causal rise (0..384) + short 128-sample cosine fall (384..512).
        let mut analysis_window = [0.0f32; FFT_SIZE];
        for n in 0..384 {
            analysis_window[n] = (PI * (n as f32 + 0.5) / (2.0 * 384.0)).sin();
        }
        for m in 0..HOP_SIZE {
            analysis_window[384 + m] = (PI * (m as f32 + 0.5) / SYNTH_LEN as f32).cos();
        }

        let mut synthesis_window = [0.0f32; SYNTH_LEN];
        for m in 0..HOP_SIZE {
            let s = (PI * (m as f32 + 0.5) / SYNTH_LEN as f32).sin();
            synthesis_window[m] = (s * s) / analysis_window[256 + m];
            synthesis_window[HOP_SIZE + m] = (PI * (m as f32 + 0.5) / SYNTH_LEN as f32).cos();
        }

        let mut bin_freqs_hz = [0.0f32; NUM_BINS];
        for (k, f) in bin_freqs_hz.iter_mut().enumerate() {
            *f = (k as f32) * sr / (FFT_SIZE as f32);
        }

        let erb_min = hz_to_erb_rate(30.0);
        let erb_max = hz_to_erb_rate((nyquist * 0.96).min(20_500.0));

        let mut band_centers_hz = [0.0f32; NUM_ERB_BANDS];
        let mut band_centers_erb = [0.0f32; NUM_ERB_BANDS];
        let mut band_a_weight_power = [1.0f32; NUM_ERB_BANDS];
        for b in 0..NUM_ERB_BANDS {
            let frac = b as f32 / (NUM_ERB_BANDS - 1) as f32;
            let erb = erb_min + frac * (erb_max - erb_min);
            let fc = erb_rate_to_hz(erb);
            band_centers_erb[b] = erb;
            band_centers_hz[b] = fc;
            band_a_weight_power[b] = a_weighting_power(fc);
        }

        let erb_step = (erb_max - erb_min) / (NUM_ERB_BANDS - 1) as f32;
        let half_width = erb_step * 1.18;

        let mut weights = [[0.0f32; NUM_BINS]; NUM_ERB_BANDS];
        for (k, &f_hz) in bin_freqs_hz.iter().enumerate() {
            let f_erb = hz_to_erb_rate(f_hz.max(25.0));
            let mut sum_w = 0.0f32;
            for b in 0..NUM_ERB_BANDS {
                let dist = (f_erb - band_centers_erb[b]).abs();
                let w = if dist < half_width {
                    let t = dist / half_width;
                    0.5 * (1.0 + (PI * t).cos())
                } else {
                    0.0
                };
                weights[b][k] = w;
                sum_w += w;
            }
            if sum_w > 1e-8 {
                let inv = 1.0 / sum_w;
                for row in &mut weights {
                    row[k] *= inv;
                }
            } else {
                let mut best_b = 0;
                let mut best_d = f32::MAX;
                for (b, &c_erb) in band_centers_erb.iter().enumerate() {
                    let d = (f_erb - c_erb).abs();
                    if d < best_d {
                        best_d = d;
                        best_b = b;
                    }
                }
                weights[best_b][k] = 1.0;
            }
        }

        let mut band_norm = [1.0f32; NUM_ERB_BANDS];
        for (b, row) in weights.iter().enumerate() {
            let sum: f32 = row.iter().sum();
            band_norm[b] = if sum > 1e-6 { 1.0 / sum } else { 1.0 };
        }

        Self {
            sample_rate,
            band_centers_hz,
            band_a_weight_power,
            bin_freqs_hz,
            weights,
            band_norm,
            analysis_window,
            synthesis_window,
        }
    }

    /// Computes normalized average bin power per ERB band from FFT bin magnitude-squared values.
    #[inline]
    pub fn bins_to_bands(&self, mag_sq: &[f32; NUM_BINS], out_energy: &mut [f32; NUM_ERB_BANDS]) {
        for b in 0..NUM_ERB_BANDS {
            let w_row = &self.weights[b];
            let mut acc = 0.0f32;
            for k in 1..NUM_BINS {
                acc += w_row[k] * mag_sq[k];
            }
            out_energy[b] = acc * self.band_norm[b];
        }
    }

    /// Maps per-band linear gains smoothly back onto the 257 complex FFT bins.
    #[inline]
    pub fn bands_to_bins(
        &self,
        band_gains: &[f32; NUM_ERB_BANDS],
        out_bin_gains: &mut [f32; NUM_BINS],
    ) {
        out_bin_gains.fill(0.0);
        for b in 0..NUM_ERB_BANDS {
            let g = band_gains[b];
            let w_row = &self.weights[b];
            for k in 0..NUM_BINS {
                out_bin_gains[k] += w_row[k] * g;
            }
        }
        // Keep DC untouched by spectral gain (safety chain handles DC blocking cleanly)
        out_bin_gains[0] = 1.0;
    }
}
