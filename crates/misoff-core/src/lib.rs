#![forbid(unsafe_code)]

pub mod erb;
pub mod estimator;
pub mod features;
pub mod profile;
pub mod safety;
pub mod suppressor;
pub mod synth_bench;

use std::sync::Arc;
use std::time::Instant;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::Serialize;

use erb::{ErbFilterbank, FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};
use estimator::{PsychoacousticEstimator, TriggerEstimator};
use features::{FeatureExtractor, FrameFeatures};
use profile::{MisoffConfig, TriggerProfile};
use safety::HearingSafetyChain;
use suppressor::SelectiveSuppressor;

pub use estimator::{HybridNeuralEstimator, MisoffNetV1};
pub use profile::TriggerProfileId;
pub use synth_bench::{run_benchmark_suite, BenchmarkReport, ScenarioResult};

/// Real-time telemetry snapshot produced by `MisoffEngine`.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TelemetrySnapshot {
    /// Current trigger activity in [0.0, 1.0].
    pub trigger_activity: f32,
    /// Current average attenuation in critical high-frequency bands (dB >= 0).
    pub attenuation_db: f32,
    /// Speech & harmonic protection level in [0.0, 1.0].
    pub speech_protection: f32,
    /// True when the hearing-safety ceiling limiter engaged in the latest hop.
    pub safety_limiting: bool,
    /// True when the narrowband anti-feedback guard detected and notched howling.
    pub feedback_guard_active: bool,
    /// Algorithmic delay of the STFT WOLA engine in milliseconds.
    pub algorithmic_latency_ms: f32,
    /// Processing time of the latest 128-sample hop in microseconds.
    pub last_hop_us: f32,
    /// Peak output level of the latest hop in dBFS.
    pub peak_out_dbfs: f32,
}

/// Core causal real-time DSP engine. Zero heap allocations inside `process_interleaved`.
pub struct MisoffEngine {
    config: MisoffConfig,
    profile: TriggerProfile,
    erb: ErbFilterbank,
    features_extractor: FeatureExtractor,
    features: FrameFeatures,
    estimator: Box<dyn TriggerEstimator>,
    suppressor: SelectiveSuppressor,
    safety: HearingSafetyChain,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    // Pre-allocated hop & WOLA buffers
    in_ring_l: [f32; HOP_SIZE],
    in_ring_r: [f32; HOP_SIZE],
    out_ring_l: [f32; HOP_SIZE],
    out_ring_r: [f32; HOP_SIZE],
    ring_pos: usize,
    hist_l: [f32; FFT_SIZE],
    hist_r: [f32; FFT_SIZE],
    ola_l: [f32; FFT_SIZE],
    ola_r: [f32; FFT_SIZE],
    spec_l: [Complex<f32>; FFT_SIZE],
    spec_r: [Complex<f32>; FFT_SIZE],
    mag_sq: [f32; NUM_BINS],
    band_triggers: [f32; NUM_ERB_BANDS],
    bin_gains_work: [f32; NUM_BINS],
    mono_hop: [f32; HOP_SIZE],
    out_hop_l: [f32; HOP_SIZE],
    out_hop_r: [f32; HOP_SIZE],
    telemetry: TelemetrySnapshot,
}

impl MisoffEngine {
    pub fn new(config: MisoffConfig) -> Self {
        Self::with_estimator(config, Box::new(PsychoacousticEstimator::new()))
    }

    pub fn with_estimator(config: MisoffConfig, estimator: Box<dyn TriggerEstimator>) -> Self {
        let cfg = config.sanitized();
        let erb = ErbFilterbank::new(cfg.sample_rate);
        let profile = TriggerProfile::for_id(cfg.profile, &erb.band_centers_hz);
        let features_extractor = FeatureExtractor::new(cfg.sample_rate, &erb);
        let suppressor = SelectiveSuppressor::new(cfg.sample_rate);
        let safety = HearingSafetyChain::new(cfg.sample_rate, cfg.safety_ceiling_db);

        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(FFT_SIZE);
        let fft_inv = planner.plan_fft_inverse(FFT_SIZE);
        let scratch_len = fft_fwd
            .get_inplace_scratch_len()
            .max(fft_inv.get_inplace_scratch_len());

        let algorithmic_latency_ms = FFT_SIZE as f32 * 1000.0 / cfg.sample_rate as f32;

        Self {
            config: cfg,
            profile,
            erb,
            features_extractor,
            features: FrameFeatures::default(),
            estimator,
            suppressor,
            safety,
            fft_fwd,
            fft_inv,
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            in_ring_l: [0.0; HOP_SIZE],
            in_ring_r: [0.0; HOP_SIZE],
            out_ring_l: [0.0; HOP_SIZE],
            out_ring_r: [0.0; HOP_SIZE],
            ring_pos: 0,
            hist_l: [0.0; FFT_SIZE],
            hist_r: [0.0; FFT_SIZE],
            ola_l: [0.0; FFT_SIZE],
            ola_r: [0.0; FFT_SIZE],
            spec_l: [Complex::new(0.0, 0.0); FFT_SIZE],
            spec_r: [Complex::new(0.0, 0.0); FFT_SIZE],
            mag_sq: [0.0; NUM_BINS],
            band_triggers: [0.0; NUM_ERB_BANDS],
            bin_gains_work: [1.0; NUM_BINS],
            mono_hop: [0.0; HOP_SIZE],
            out_hop_l: [0.0; HOP_SIZE],
            out_hop_r: [0.0; HOP_SIZE],
            telemetry: TelemetrySnapshot {
                algorithmic_latency_ms,
                peak_out_dbfs: -100.0,
                ..TelemetrySnapshot::default()
            },
        }
    }

    pub fn config(&self) -> MisoffConfig {
        self.config
    }

    /// Updates runtime parameters without allocating memory or resetting audio state.
    pub fn update_config(&mut self, next: MisoffConfig) {
        let mut cfg = next.sanitized();
        // Keep structural sample_rate/channels fixed for active instance
        cfg.sample_rate = self.config.sample_rate;
        cfg.channels = self.config.channels;
        if cfg.profile != self.config.profile {
            self.profile = TriggerProfile::for_id(cfg.profile, &self.erb.band_centers_hz);
        }
        self.safety.set_ceiling_db(cfg.safety_ceiling_db);
        self.config = cfg;
    }

    pub fn algorithmic_latency_samples(&self) -> usize {
        FFT_SIZE
    }

    pub fn algorithmic_latency_ms(&self) -> f32 {
        FFT_SIZE as f32 * 1000.0 / self.config.sample_rate as f32
    }

    pub fn telemetry(&self) -> TelemetrySnapshot {
        self.telemetry
    }

    pub fn estimator_name(&self) -> &'static str {
        self.estimator.name()
    }

    pub fn reset(&mut self) {
        self.features_extractor.reset();
        self.estimator.reset();
        self.suppressor.reset();
        self.safety.reset();
        self.in_ring_l.fill(0.0);
        self.in_ring_r.fill(0.0);
        self.out_ring_l.fill(0.0);
        self.out_ring_r.fill(0.0);
        self.ring_pos = 0;
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.ola_l.fill(0.0);
        self.ola_r.fill(0.0);
    }

    /// Processes interleaved mono or stereo audio in-place with zero heap allocations.
    /// Supports arbitrary buffer sizes; internally operates on 128-sample hops.
    pub fn process_interleaved(&mut self, samples: &mut [f32]) {
        let ch = self.config.channels;
        let frame_count = samples.len() / ch;
        for f in 0..frame_count {
            let base = f * ch;
            let in_l = samples[base];
            let in_r = if ch == 2 { samples[base + 1] } else { in_l };

            self.in_ring_l[self.ring_pos] = if in_l.is_finite() { in_l } else { 0.0 };
            self.in_ring_r[self.ring_pos] = if in_r.is_finite() { in_r } else { 0.0 };

            samples[base] = self.out_ring_l[self.ring_pos];
            if ch == 2 {
                samples[base + 1] = self.out_ring_r[self.ring_pos];
            }

            self.ring_pos += 1;
            if self.ring_pos == HOP_SIZE {
                self.process_hop();
                self.ring_pos = 0;
            }
        }
    }

    fn process_hop(&mut self) {
        let t0 = Instant::now();
        let ch = self.config.channels;

        // 1. Shift 256-sample sliding frame and build coherent mono hop
        self.hist_l.copy_within(HOP_SIZE..FFT_SIZE, 0);
        self.hist_l[HOP_SIZE..FFT_SIZE].copy_from_slice(&self.in_ring_l);

        if ch == 2 {
            self.hist_r.copy_within(HOP_SIZE..FFT_SIZE, 0);
            self.hist_r[HOP_SIZE..FFT_SIZE].copy_from_slice(&self.in_ring_r);
            for i in 0..HOP_SIZE {
                self.mono_hop[i] = 0.5 * (self.in_ring_l[i] + self.in_ring_r[i]);
            }
        } else {
            self.mono_hop.copy_from_slice(&self.in_ring_l);
        }

        // 2. Windowed forward FFT (L and optionally R)
        for n in 0..FFT_SIZE {
            let w = self.erb.window[n];
            self.spec_l[n] = Complex::new(self.hist_l[n] * w, 0.0);
        }
        self.fft_fwd
            .process_with_scratch(&mut self.spec_l, &mut self.fft_scratch);

        if ch == 2 {
            for n in 0..FFT_SIZE {
                let w = self.erb.window[n];
                self.spec_r[n] = Complex::new(self.hist_r[n] * w, 0.0);
            }
            self.fft_fwd
                .process_with_scratch(&mut self.spec_r, &mut self.fft_scratch);

            // Stereo-linked power spectrum: average L and R power + coherent mid power
            for k in 0..NUM_BINS {
                let pl = self.spec_l[k].norm_sqr();
                let pr = self.spec_r[k].norm_sqr();
                let pm = ((self.spec_l[k] + self.spec_r[k]) * 0.5).norm_sqr();
                self.mag_sq[k] = 0.5 * (0.5 * (pl + pr) + pm);
            }
        } else {
            for k in 0..NUM_BINS {
                self.mag_sq[k] = self.spec_l[k].norm_sqr();
            }
        }

        // 3. Causal feature extraction + trigger estimation
        self.features_extractor.extract(
            &self.mono_hop,
            &self.mag_sq,
            &self.erb,
            &mut self.features,
        );

        let mut speech_protect = 0.0f32;
        self.estimator.estimate(
            &self.features,
            &self.profile,
            &self.erb,
            &mut self.band_triggers,
            &mut speech_protect,
        );

        // 4. Selective stereo-linked ERB gain computation + howling safety guard
        let gains_ref = self.suppressor.compute_bin_gains(
            &self.band_triggers,
            &self.features.bin_tonality,
            speech_protect,
            &self.config,
            &self.profile,
            &self.erb,
        );
        self.bin_gains_work.copy_from_slice(gains_ref);

        self.safety.apply_howling_guard(
            self.config.anti_feedback,
            &self.mag_sq,
            &self.erb,
            &mut self.bin_gains_work,
        );

        // 5. Apply gain with strict conjugate symmetry to preserve real time-domain signal
        self.spec_l[0] *= self.bin_gains_work[0];
        self.spec_l[FFT_SIZE / 2] *= self.bin_gains_work[FFT_SIZE / 2];
        for k in 1..(FFT_SIZE / 2) {
            let g = self.bin_gains_work[k];
            self.spec_l[k] *= g;
            self.spec_l[FFT_SIZE - k] *= g;
        }

        self.fft_inv
            .process_with_scratch(&mut self.spec_l, &mut self.fft_scratch);

        let inv_n = 1.0 / FFT_SIZE as f32;
        for n in 0..FFT_SIZE {
            self.ola_l[n] += self.spec_l[n].re * inv_n * self.erb.window[n];
        }
        self.out_hop_l.copy_from_slice(&self.ola_l[0..HOP_SIZE]);
        self.ola_l.copy_within(HOP_SIZE..FFT_SIZE, 0);
        self.ola_l[HOP_SIZE..FFT_SIZE].fill(0.0);

        if ch == 2 {
            self.spec_r[0] *= self.bin_gains_work[0];
            self.spec_r[FFT_SIZE / 2] *= self.bin_gains_work[FFT_SIZE / 2];
            for k in 1..(FFT_SIZE / 2) {
                let g = self.bin_gains_work[k];
                self.spec_r[k] *= g;
                self.spec_r[FFT_SIZE - k] *= g;
            }
            self.fft_inv
                .process_with_scratch(&mut self.spec_r, &mut self.fft_scratch);
            for n in 0..FFT_SIZE {
                self.ola_r[n] += self.spec_r[n].re * inv_n * self.erb.window[n];
            }
            self.out_hop_r.copy_from_slice(&self.ola_r[0..HOP_SIZE]);
            self.ola_r.copy_within(HOP_SIZE..FFT_SIZE, 0);
            self.ola_r[HOP_SIZE..FFT_SIZE].fill(0.0);
        }

        // 6. Zero-latency HF micro-transient softening + Hearing Safety Chain
        self.suppressor.soften_hf_transients_hop(
            ch,
            &mut self.out_hop_l,
            &mut self.out_hop_r,
            self.features.impulse_score,
            speech_protect,
            &self.config,
        );
        self.safety
            .process_hop(ch, &mut self.out_hop_l, &mut self.out_hop_r);

        self.out_ring_l.copy_from_slice(&self.out_hop_l);
        if ch == 2 {
            self.out_ring_r.copy_from_slice(&self.out_hop_r);
        }

        let mut max_trig = 0.0f32;
        for &t in &self.band_triggers {
            if t > max_trig {
                max_trig = t;
            }
        }

        self.telemetry = TelemetrySnapshot {
            trigger_activity: max_trig,
            attenuation_db: self.suppressor.last_avg_attenuation_db,
            speech_protection: speech_protect,
            safety_limiting: self.safety.safety_limiting_active,
            feedback_guard_active: self.safety.feedback_guard_active,
            algorithmic_latency_ms: self.algorithmic_latency_ms(),
            last_hop_us: t0.elapsed().as_secs_f32() * 1_000_000.0,
            peak_out_dbfs: self.safety.last_peak_out_dbfs,
        };
    }
}
