use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

use crate::erb::{ErbFilterbank, FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};
use crate::estimator::{NEURAL_INPUT_DIM, NEURAL_OUTPUT_DIM, SILENCE_RMS};
use crate::features::{FeatureExtractor, FrameFeatures};

/// Causal running log-ERB normalizer shared identically between training extraction
/// and real-time `HybridNeuralEstimator` inference (guarantees zero train/inference skew).
#[derive(Debug, Clone)]
pub struct NeuralFeatureNormalizer {
    erb_mean: [f32; NUM_ERB_BANDS],
    erb_var: [f32; NUM_ERB_BANDS],
    /// Non-silent frames since the last reset (drives the cold-start running mean).
    frames: u32,
}

impl Default for NeuralFeatureNormalizer {
    fn default() -> Self {
        Self {
            erb_mean: [-10.0; NUM_ERB_BANDS],
            erb_var: [4.0; NUM_ERB_BANDS],
            frames: 0,
        }
    }
}

impl NeuralFeatureNormalizer {
    /// Non-silent frames heard since the last reset.
    pub fn frames(&self) -> u32 {
        self.frames
    }

    pub fn reset(&mut self) {
        self.erb_mean.fill(-10.0);
        self.erb_var.fill(4.0);
        self.frames = 0;
    }

    #[inline]
    pub fn build_input_vec(&mut self, features: &FrameFeatures, out: &mut [f32; NEURAL_INPUT_DIM]) {
        const NORM_ALPHA: f32 = 0.0018;
        // Cold start: a plain running mean over the frames heard so far, which hands over to
        // the slow EMA after ~1.5 s. With the slow EMA alone, the first second of audio was
        // judged against the -10 prior and the network attenuated it like a broadband onset
        // (11-19 dB of highs on speech over music). Silent frames keep the slow rate, so a
        // stream that opens on silence does not lock the statistics onto it.
        let alpha = if features.frame_rms >= SILENCE_RMS {
            self.frames = self.frames.saturating_add(1);
            NORM_ALPHA.max(1.0 / (self.frames as f32 + 1.0))
        } else {
            NORM_ALPHA
        };
        for b in 0..NUM_ERB_BANDS {
            let log_e = (features.band_energy[b] + 1e-9).ln();
            let diff = log_e - self.erb_mean[b];
            self.erb_mean[b] += alpha * diff;
            self.erb_var[b] += alpha * (diff * diff - self.erb_var[b]);
            let std = self.erb_var[b].max(0.25).sqrt();
            out[b] = ((log_e - self.erb_mean[b]) / std).clamp(-4.0, 4.0);
        }
        // The first frame of a context has no previous frame to differ from: right after a
        // pause its macro deltas measure the jump out of silence (clamped at +2), which the
        // network takes for a violent onset.
        let first = self.frames <= 1 && features.frame_rms >= SILENCE_RMS;
        for g in 0..6 {
            out[32 + g] = if first {
                0.0
            } else {
                features.macro_band_delta[g]
            };
        }
        out[38] = features.voicing;
        out[39] = features.pitch_norm;
        out[40] = features.impulse_score;
        out[41] = features.roughness_score;
        out[42] = features.wet_flatness;
        out[43] = features.harmonic_comb_ratio;
    }
}

/// Extracts bit-exact `(inputs[T * 44], targets[T * 34])` training tensors from synchronized
/// 48 kHz mono `clean` (speech/music/ambient to preserve) and `trigger` (misophonia sound) stems.
pub fn extract_supervised_sequence(
    sample_rate: u32,
    clean_mono: &[f32],
    trigger_mono: &[f32],
    mix_mono: &[f32],
) -> (Vec<f32>, Vec<f32>, usize) {
    let n = clean_mono.len().min(trigger_mono.len()).min(mix_mono.len());
    let num_hops = n / HOP_SIZE;
    if num_hops == 0 {
        return (Vec::new(), Vec::new(), 0);
    }

    let erb = ErbFilterbank::new(sample_rate);
    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(FFT_SIZE);
    let mut scratch = vec![Complex::new(0.0, 0.0); fft_fwd.get_inplace_scratch_len()];

    let mut mix_fe = FeatureExtractor::new(sample_rate, &erb);
    let mut clean_fe = FeatureExtractor::new(sample_rate, &erb);
    let mut trig_fe = FeatureExtractor::new(sample_rate, &erb);
    let mut normalizer = NeuralFeatureNormalizer::default();

    let mut mix_hist = [0.0f32; FFT_SIZE];
    let mut clean_hist = [0.0f32; FFT_SIZE];
    let mut trig_hist = [0.0f32; FFT_SIZE];

    let mut spec = [Complex::new(0.0, 0.0); FFT_SIZE];
    let mut mix_mag_sq = [0.0f32; NUM_BINS];
    let mut clean_mag_sq = [0.0f32; NUM_BINS];
    let mut trig_mag_sq = [0.0f32; NUM_BINS];

    let mut mix_feat = FrameFeatures::default();
    let mut clean_feat = FrameFeatures::default();
    let mut trig_feat = FrameFeatures::default();

    let mut inputs = Vec::with_capacity(num_hops * NEURAL_INPUT_DIM);
    let mut targets = Vec::with_capacity(num_hops * NEURAL_OUTPUT_DIM);
    let mut in_vec = [0.0f32; NEURAL_INPUT_DIM];
    let mut tgt_vec = [0.0f32; NEURAL_OUTPUT_DIM];

    let mut hop_mix = [0.0f32; HOP_SIZE];
    let mut hop_clean = [0.0f32; HOP_SIZE];
    let mut hop_trig = [0.0f32; HOP_SIZE];

    for h in 0..num_hops {
        let base = h * HOP_SIZE;
        hop_mix.copy_from_slice(&mix_mono[base..base + HOP_SIZE]);
        hop_clean.copy_from_slice(&clean_mono[base..base + HOP_SIZE]);
        hop_trig.copy_from_slice(&trigger_mono[base..base + HOP_SIZE]);

        let mut run_fft = |hist: &mut [f32; FFT_SIZE],
                           hop: &[f32; HOP_SIZE],
                           out_mag_sq: &mut [f32; NUM_BINS]| {
            hist.copy_within(HOP_SIZE..FFT_SIZE, 0);
            hist[FFT_SIZE - HOP_SIZE..FFT_SIZE].copy_from_slice(hop);
            for i in 0..FFT_SIZE {
                spec[i] = Complex::new(hist[i] * erb.analysis_window[i], 0.0);
            }
            fft_fwd.process_with_scratch(&mut spec, &mut scratch);
            for k in 0..NUM_BINS {
                out_mag_sq[k] = spec[k].norm_sqr();
            }
        };

        run_fft(&mut mix_hist, &hop_mix, &mut mix_mag_sq);
        run_fft(&mut clean_hist, &hop_clean, &mut clean_mag_sq);
        run_fft(&mut trig_hist, &hop_trig, &mut trig_mag_sq);

        mix_fe.extract(&hop_mix, &mix_mag_sq, &erb, &mut mix_feat);
        clean_fe.extract(&hop_clean, &clean_mag_sq, &erb, &mut clean_feat);
        trig_fe.extract(&hop_trig, &trig_mag_sq, &erb, &mut trig_feat);

        normalizer.build_input_vec(&mix_feat, &mut in_vec);
        inputs.extend_from_slice(&in_vec);

        // Ground-truth per-band trigger dominance gated by actual trigger audibility
        let trig_rms_gate = ((trig_feat.frame_rms - 0.0012) / 0.008).clamp(0.0, 1.0);
        for b in 0..NUM_ERB_BANDS {
            let ec = clean_feat.band_energy[b];
            let et = trig_feat.band_energy[b];
            let ratio = et / (et + ec + 1e-7);
            let band_aud = ((et.sqrt() - 0.015) / 0.12).clamp(0.0, 1.0);
            tgt_vec[b] = (ratio * band_aud * (0.35 + 0.65 * trig_rms_gate)).clamp(0.0, 1.0);
        }

        // Ground-truth speech/harmonic preservation shield from isolated clean stem
        let clean_aud = ((clean_feat.frame_rms - 0.003) / 0.018).clamp(0.0, 1.0);
        let speech_sig = (0.60 * clean_feat.voicing
            + 0.45 * clean_feat.speech_context
            + 0.25 * clean_feat.harmonic_comb_ratio)
            .clamp(0.0, 1.0);
        tgt_vec[NUM_ERB_BANDS] = (clean_aud * speech_sig).clamp(0.0, 1.0);

        // Ground-truth transient sting ONLY from isolated trigger stem (0 on speech plosives!)
        tgt_vec[NUM_ERB_BANDS + 1] = (trig_rms_gate
            * trig_feat.impulse_score.max(trig_feat.pre_impulse_score))
        .clamp(0.0, 1.0);

        targets.extend_from_slice(&tgt_vec);
    }

    (inputs, targets, num_hops)
}
