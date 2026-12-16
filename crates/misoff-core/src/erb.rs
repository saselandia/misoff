use std::f32::consts::PI;

pub const FFT_SIZE: usize = 256;
pub const HOP_SIZE: usize = 128;
pub const NUM_BINS: usize = FFT_SIZE / 2 + 1; // 129
pub const NUM_ERB_BANDS: usize = 24;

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

/// Precomputed 24-band ERB filterbank and exact-reconstruction sqrt(Hann) window.
#[derive(Debug, Clone)]
pub struct ErbFilterbank {
    pub sample_rate: u32,
    pub band_centers_hz: [f32; NUM_ERB_BANDS],
    pub bin_freqs_hz: [f32; NUM_BINS],
    /// Weight of band `b` at bin `k` for `bins_to_bands` and `bands_to_bins`.
    /// Normalized per bin so `sum_b weights[b][k] == 1.0`.
    weights: [[f32; NUM_BINS]; NUM_ERB_BANDS],
    /// Normalized per band so `sum_k band_energy_weights[b][k] == 1.0` (or mean energy).
    band_norm: [f32; NUM_ERB_BANDS],
    /// Exact sqrt(Hann) window of length 256 (`w[n]^2 + w[n+128]^2 == 1.0`).
    pub window: [f32; FFT_SIZE],
}

impl ErbFilterbank {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let nyquist = sr * 0.5;

        let mut window = [0.0f32; FFT_SIZE];
        for (n, w) in window.iter_mut().enumerate() {
            *w = (PI * (n as f32 + 0.5) / FFT_SIZE as f32).sin();
        }

        let mut bin_freqs_hz = [0.0f32; NUM_BINS];
        for (k, f) in bin_freqs_hz.iter_mut().enumerate() {
            *f = (k as f32) * sr / (FFT_SIZE as f32);
        }

        let erb_min = hz_to_erb_rate(80.0);
        let erb_max = hz_to_erb_rate(nyquist * 0.96);

        let mut band_centers_hz = [0.0f32; NUM_ERB_BANDS];
        let mut band_centers_erb = [0.0f32; NUM_ERB_BANDS];
        for b in 0..NUM_ERB_BANDS {
            let frac = b as f32 / (NUM_ERB_BANDS - 1) as f32;
            let erb = erb_min + frac * (erb_max - erb_min);
            band_centers_erb[b] = erb;
            band_centers_hz[b] = erb_rate_to_hz(erb);
        }

        let erb_step = (erb_max - erb_min) / (NUM_ERB_BANDS - 1) as f32;
        let half_width = erb_step * 1.15;

        let mut weights = [[0.0f32; NUM_BINS]; NUM_ERB_BANDS];
        for (k, &f_hz) in bin_freqs_hz.iter().enumerate() {
            let f_erb = hz_to_erb_rate(f_hz.max(40.0));
            let mut sum_w = 0.0f32;
            for b in 0..NUM_ERB_BANDS {
                let dist = (f_erb - band_centers_erb[b]).abs();
                let w = if dist < half_width {
                    // Raised cosine / triangular smooth blend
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
                // Fallback to nearest ERB band (e.g. DC bin 0 or extreme Nyquist bin)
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
            bin_freqs_hz,
            weights,
            band_norm,
            window,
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

    /// Maps per-band linear gains smoothly back onto the 129 complex FFT bins.
    #[inline]
    pub fn bands_to_bins(&self, band_gains: &[f32; NUM_ERB_BANDS], out_bin_gains: &mut [f32; NUM_BINS]) {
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
