#![forbid(unsafe_code)]

pub mod dataset;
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

use erb::{ErbFilterbank, FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS, SYNTH_LEN};
use estimator::{PsychoacousticEstimator, TriggerEstimator};
use features::{FeatureExtractor, FrameFeatures};
use profile::{MisoffConfig, TriggerProfile};
use safety::{HearingSafetyChain, TP_PREVIEW};
use suppressor::{MusicContext, SelectiveSuppressor};

pub use estimator::{HybridNeuralEstimator, MisoffNetV2};
pub use profile::TriggerProfileId;
pub use synth_bench::{
    run_benchmark_suite, run_benchmark_suite_with_mode, run_benchmark_suite_with_model,
    BenchmarkReport, ScenarioResult,
};

/// Embedded GPU-trained causal `MisoffNetV2` weights (~168 KB, zero VRAM at runtime),
/// trained on FOAMS, ESC-50, Zeroth-Korean, and LibriSpeech mixtures.
pub const EMBEDDED_MODEL_V2: &[u8] = include_bytes!("../models/misoff_default_v2.misoffnet");
/// Distilled V3 weights for the same causal MISOFFN2 architecture.
pub const EMBEDDED_MODEL_V3: &[u8] = include_bytes!("../models/misoff_default_v3.misoffnet");
pub const DEFAULT_NEURAL_BLEND: f32 = 0.50;
/// Resume guard: silence threshold (about -80 dBFS RMS, a paused player rather than a quiet room), pause length that arms it,
/// decay time once audio resumes, and the share of relief held back right after a pause.
const RESUME_SILENCE_RMS: f32 = 1e-4;
const RESUME_AFTER_SILENCE_S: f32 = 0.5;
const RESUME_GUARD_TAU_S: f32 = 0.3;
const RESUME_HOLD_S: f32 = 1.2;
const RESUME_GUARD_DEPTH: f32 = 0.9;

/// High-over-low band tilt (dB) above which an impulse is treated as a voiceless mouth click.
const DRY_CLICK_TILT_DB: f32 = 12.0;

/// Which trigger estimator backs a `MisoffEngine`.
///
/// Lets front-ends (GUI, CLI, FFI) switch between the default hybrid engine, a hybrid engine
/// with alternative `.misoffnet` weights, and the pure psychoacoustic DSP path.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineMode {
    /// DSP + neural estimator. `model_bytes = None` uses the embedded MisoffNetV3 weights.
    Hybrid {
        model_bytes: Option<Arc<[u8]>>,
        blend_alpha: f32,
    },
    /// Pure psychoacoustic DSP estimator, no neural blending.
    DspOnly,
}

impl Default for EngineMode {
    fn default() -> Self {
        Self::Hybrid {
            model_bytes: None,
            blend_alpha: DEFAULT_NEURAL_BLEND,
        }
    }
}

impl EngineMode {
    /// Returns `true` when the mode's weights (if any) are a valid `MisoffNetV2` file.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Hybrid {
                model_bytes: Some(bytes),
                ..
            } => MisoffNetV2::from_bytes(bytes).is_some(),
            _ => true,
        }
    }
}

/// Real-time telemetry snapshot produced by `MisoffEngine`.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TelemetrySnapshot {
    /// Current trigger activity in [0.0, 1.0].
    pub trigger_activity: f32,
    /// Current average attenuation in active critical bands (dB >= 0).
    pub attenuation_db: f32,
    /// Speech & harmonic protection level in [0.0, 1.0].
    pub speech_protection: f32,
    /// True when the hearing-safety True-Peak ceiling limiter engaged in the latest hop.
    pub safety_limiting: bool,
    /// True when the Acoustic Shock / TTTS slew-rate guard damped a violent onset.
    pub shock_guard_active: bool,
    /// True when the narrowband anti-feedback guard detected and notched howling.
    pub feedback_guard_active: bool,
    /// Algorithmic delay of the asymmetric WOLA engine in milliseconds (5.33 ms @ 48 kHz).
    pub algorithmic_latency_ms: f32,
    /// Processing time of the latest 128-sample hop in microseconds.
    pub last_hop_us: f32,
    /// Sample peak output level of the latest hop in dBFS.
    pub peak_out_dbfs: f32,
    /// 8x oversampled True-Peak level of the actual output (ITU-R BS.1770-4 style) in dBFS.
    pub true_peak_out_dbfs: f32,
    /// Estimated A-weighted output level (nominal 94 dBA = 0 dBFS consumer headset reference).
    pub est_output_dba: f32,
    /// Cumulative WHO-ITU-T H.870 sensitive weekly sound dose percentage (0.4 Pa^2*h = 100%).
    pub dose_pct_weekly_sensitive: f32,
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
    music: MusicContext,
    silence_s: f32,
    resume_guard: f32,
    resume_age_s: f32,
    safety: HearingSafetyChain,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    // Pre-allocated hop & asymmetric 512/128 WOLA buffers
    in_ring_l: [f32; HOP_SIZE],
    in_ring_r: [f32; HOP_SIZE],
    out_ring_l: [f32; HOP_SIZE],
    out_ring_r: [f32; HOP_SIZE],
    ring_pos: usize,
    hist_l: [f32; FFT_SIZE],
    hist_r: [f32; FFT_SIZE],
    ola_l: [f32; SYNTH_LEN],
    ola_r: [f32; SYNTH_LEN],
    spec_l: [Complex<f32>; FFT_SIZE],
    spec_r: [Complex<f32>; FFT_SIZE],
    mag_sq: [f32; NUM_BINS],
    band_triggers: [f32; NUM_ERB_BANDS],
    band_gains_est: [f32; NUM_ERB_BANDS],
    bin_gains_work: [f32; NUM_BINS],
    mono_hop: [f32; HOP_SIZE],
    out_hop_l: [f32; HOP_SIZE],
    out_hop_r: [f32; HOP_SIZE],
    telemetry: TelemetrySnapshot,
}

impl MisoffEngine {
    /// Creates the default hybrid engine combining causal psychoacoustic DSP with the
    /// embedded MisoffNetV3 weights (168 KiB, CPU inference).
    pub fn new(config: MisoffConfig) -> Self {
        Self::with_neural_bytes(config, EMBEDDED_MODEL_V3, DEFAULT_NEURAL_BLEND)
            .unwrap_or_else(|| Self::new_dsp_only(config))
    }

    /// Creates a pure psychoacoustic DSP engine without neural blending (`~0.6%` of 1 CPU core).
    pub fn new_dsp_only(config: MisoffConfig) -> Self {
        Self::with_estimator(config, Box::new(PsychoacousticEstimator::new()))
    }

    /// Builds an engine for the requested `EngineMode`.
    ///
    /// Returns `None` only when `Hybrid` carries custom weights that are not a valid
    /// `MisoffNetV2` file; callers decide whether to report it or fall back.
    pub fn with_mode(config: MisoffConfig, mode: &EngineMode) -> Option<Self> {
        match mode {
            EngineMode::DspOnly => Some(Self::new_dsp_only(config)),
            EngineMode::Hybrid {
                model_bytes: Some(bytes),
                blend_alpha,
            } => Self::with_neural_bytes(config, bytes, *blend_alpha),
            EngineMode::Hybrid {
                model_bytes: None,
                blend_alpha,
            } => Some(
                Self::with_neural_bytes(config, EMBEDDED_MODEL_V3, *blend_alpha)
                    .unwrap_or_else(|| Self::new_dsp_only(config)),
            ),
        }
    }

    pub fn with_neural_bytes(
        config: MisoffConfig,
        model_bytes: &[u8],
        blend_alpha: f32,
    ) -> Option<Self> {
        let net = MisoffNetV2::from_bytes(model_bytes)?;
        Some(Self::with_estimator(
            config,
            Box::new(HybridNeuralEstimator::new(Some(net), blend_alpha)),
        ))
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

        let algorithmic_latency_ms = SYNTH_LEN as f32 * 1000.0 / cfg.sample_rate as f32;

        Self {
            config: cfg,
            profile,
            erb,
            features_extractor,
            features: FrameFeatures::default(),
            estimator,
            suppressor,
            music: MusicContext::default(),
            // Start armed: the very first audio after creation is a resume too.
            silence_s: 1.0,
            resume_guard: 0.0,
            resume_age_s: 0.0,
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
            ola_l: [0.0; SYNTH_LEN],
            ola_r: [0.0; SYNTH_LEN],
            spec_l: [Complex::new(0.0, 0.0); FFT_SIZE],
            spec_r: [Complex::new(0.0, 0.0); FFT_SIZE],
            mag_sq: [0.0; NUM_BINS],
            band_triggers: [0.0; NUM_ERB_BANDS],
            band_gains_est: [1.0; NUM_ERB_BANDS],
            bin_gains_work: [1.0; NUM_BINS],
            mono_hop: [0.0; HOP_SIZE],
            out_hop_l: [0.0; HOP_SIZE],
            out_hop_r: [0.0; HOP_SIZE],
            telemetry: TelemetrySnapshot {
                algorithmic_latency_ms,
                peak_out_dbfs: -100.0,
                true_peak_out_dbfs: -100.0,
                est_output_dba: 30.0,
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
        cfg.sample_rate = self.config.sample_rate;
        cfg.channels = self.config.channels;
        if cfg.profile != self.config.profile {
            self.music = MusicContext::default();
            self.profile = TriggerProfile::for_id(cfg.profile, &self.erb.band_centers_hz);
        }
        self.safety.set_ceiling_db(cfg.safety_ceiling_db);
        self.config = cfg;
    }

    /// Exact streaming algorithmic latency in samples (256 samples = 5.33 ms @ 48 kHz)
    /// despite using a 512-sample asymmetric analysis window for 2x spectral resolution.
    pub fn algorithmic_latency_samples(&self) -> usize {
        SYNTH_LEN
    }

    pub fn algorithmic_latency_ms(&self) -> f32 {
        SYNTH_LEN as f32 * 1000.0 / self.config.sample_rate as f32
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
        self.music = MusicContext::default();
        self.silence_s = 1.0;
        self.resume_guard = 0.0;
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

        // 1. Shift 512-sample asymmetric analysis frame and build coherent mono hop
        self.hist_l.copy_within(HOP_SIZE..FFT_SIZE, 0);
        self.hist_l[FFT_SIZE - HOP_SIZE..FFT_SIZE].copy_from_slice(&self.in_ring_l);

        if ch == 2 {
            self.hist_r.copy_within(HOP_SIZE..FFT_SIZE, 0);
            self.hist_r[FFT_SIZE - HOP_SIZE..FFT_SIZE].copy_from_slice(&self.in_ring_r);
            for i in 0..HOP_SIZE {
                self.mono_hop[i] = 0.5 * (self.in_ring_l[i] + self.in_ring_r[i]);
            }
        } else {
            self.mono_hop.copy_from_slice(&self.in_ring_l);
        }

        // 2. Asymmetric-windowed 512-point forward FFT (Δf = 93.75 Hz @ 48 kHz)
        for n in 0..FFT_SIZE {
            let w = self.erb.analysis_window[n];
            self.spec_l[n] = Complex::new(self.hist_l[n] * w, 0.0);
        }
        self.fft_fwd
            .process_with_scratch(&mut self.spec_l, &mut self.fft_scratch);

        if ch == 2 {
            for n in 0..FFT_SIZE {
                let w = self.erb.analysis_window[n];
                self.spec_r[n] = Complex::new(self.hist_r[n] * w, 0.0);
            }
            self.fft_fwd
                .process_with_scratch(&mut self.spec_r, &mut self.fft_scratch);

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

        // 3. Causal feature extraction (32 ERB, 70-800 Hz voicing, tonal/transient, pre-detection)
        self.features_extractor.extract(
            &self.mono_hop,
            &self.mag_sq,
            &self.erb,
            &mut self.features,
        );

        let mut speech_protect = 0.0f32;
        let mut transient_sting = 0.0f32;
        self.estimator.estimate(
            &self.features,
            &self.profile,
            &self.erb,
            &mut self.band_triggers,
            &mut speech_protect,
            &mut transient_sting,
        );

        // Apply the same music protection to the spectral and transient paths.
        let mut relief = self.config;
        let mut music_protection = 0.0;
        if relief.profile == TriggerProfileId::EatingAsmr {
            let protection = self.music.update(
                &self.mag_sq,
                self.features.airflow_score,
                self.estimator.neural_voice(),
                &self.erb,
            );
            music_protection = protection;
            relief.intensity *= 1.0 - 0.99 * protection;
            relief.comfort_velvet_level *= 1.0 - protection;

            // Resume guard: after a pause the detectors, the music context and the neural
            // state need about a second of audio to settle, and in the meantime they mistook
            // a resuming song or voice for chewing (up to 12 - 18 dB of muffling). Hold most of
            // the relief back while they settle. The click limiter keeps working meanwhile.
            let hop_s = HOP_SIZE as f32 / self.config.sample_rate as f32;
            if self.features.frame_rms < RESUME_SILENCE_RMS {
                self.silence_s += hop_s;
            } else {
                if self.silence_s > RESUME_AFTER_SILENCE_S {
                    self.resume_guard = 1.0;
                    self.resume_age_s = 0.0;
                }
                self.silence_s = 0.0;
                self.resume_age_s += hop_s;
                // Release early once music or talk has been recognised (they are protected
                // from then on); otherwise hold until the detectors have settled.
                let settled = protection > 0.5 || self.suppressor.speech_presence() > 0.45;
                if settled || self.resume_age_s > RESUME_HOLD_S {
                    let tau = if settled { 0.15 } else { RESUME_GUARD_TAU_S };
                    self.resume_guard *= (-hop_s / tau).exp();
                }
            }
            relief.intensity *= 1.0 - RESUME_GUARD_DEPTH * self.resume_guard;
        }

        // 4. Selective stereo-linked ERB + tonal/transient bin gains + howling safety guard
        // Mouth clicks in a pause: impulsive energy above 1.5 kHz with almost nothing below
        // 900 Hz. Speech keeps its voiced band; sustained /s/ is not impulsive.
        let (mut low, mut high) = (0.0f32, 0.0f32);
        for (&e, &hz) in self
            .features
            .band_energy
            .iter()
            .zip(&self.erb.band_centers_hz)
        {
            if hz < 900.0 {
                low += e;
            } else if (1500.0..12_000.0).contains(&hz) {
                high += e;
            }
        }
        let tilt_db = 10.0 * ((high + 1e-12) / (low + 1e-12)).log10();
        let voiceless = ((tilt_db - DRY_CLICK_TILT_DB) / 10.0).clamp(0.0, 1.0);
        let impulsive = (self
            .features
            .impulse_score
            .max(self.features.pre_impulse_score)
            / 0.4)
            .clamp(0.0, 1.0);
        self.suppressor.update_speech_presence(
            self.features.voicing,
            self.features.speech_context,
            self.features.pitch_norm,
            self.estimator.neural_voice(),
            music_protection,
            voiceless * impulsive,
        );
        let gains_ref = self.suppressor.compute_bin_gains(
            &self.band_triggers,
            &self.features.bin_tonality,
            &self.features.bin_transient_ratio,
            speech_protect,
            &relief,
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

        // Estimate band gains for H.870 A-weighted dose tracking
        for b in 0..NUM_ERB_BANDS {
            self.band_gains_est[b] = (1.0 - self.band_triggers[b] * relief.intensity * 0.85)
                .clamp(self.config.naturalness_floor, 1.0);
        }
        self.safety
            .update_sound_dose(&self.features.band_energy, &self.band_gains_est, &self.erb);

        // 5. Apply gain with strict conjugate symmetry to preserve real time-domain output
        self.spec_l[0] *= self.bin_gains_work[0];
        self.spec_l[FFT_SIZE / 2] *= self.bin_gains_work[FFT_SIZE / 2];
        for k in 1..(FFT_SIZE / 2) {
            let g = self.bin_gains_work[k];
            self.spec_l[k] *= g;
            self.spec_l[FFT_SIZE - k] *= g;
        }

        self.fft_inv
            .process_with_scratch(&mut self.spec_l, &mut self.fft_scratch);

        // Asymmetric synthesis uses ONLY the recent 256 samples [256..512] -> 5.33 ms latency!
        let inv_n = 1.0 / FFT_SIZE as f32;
        let synth_offset = FFT_SIZE - SYNTH_LEN; // 256
        for m in 0..SYNTH_LEN {
            self.ola_l[m] +=
                self.spec_l[synth_offset + m].re * inv_n * self.erb.synthesis_window[m];
        }
        self.out_hop_l.copy_from_slice(&self.ola_l[0..HOP_SIZE]);
        self.ola_l.copy_within(HOP_SIZE..SYNTH_LEN, 0);
        self.ola_l[HOP_SIZE..SYNTH_LEN].fill(0.0);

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
            for m in 0..SYNTH_LEN {
                self.ola_r[m] +=
                    self.spec_r[synth_offset + m].re * inv_n * self.erb.synthesis_window[m];
            }
            self.out_hop_r.copy_from_slice(&self.ola_r[0..HOP_SIZE]);
            self.ola_r.copy_within(HOP_SIZE..SYNTH_LEN, 0);
            self.ola_r[HOP_SIZE..SYNTH_LEN].fill(0.0);
        }

        // 6. Free 2.67 ms pre-detected HF transient softening + optional Adaptive Velvet Comfort
        self.suppressor.click_intensity = self.config.intensity;
        self.suppressor.soften_hf_transients_hop(
            ch,
            &mut self.out_hop_l,
            &mut self.out_hop_r,
            self.features.impulse_score,
            self.features.pre_impulse_score,
            transient_sting,
            speech_protect,
            &relief,
        );

        // 7. Medical-grade Hearing Safety Chain (DC, Anti-Shock TTTS, 8x True-Peak ceiling).
        //    The shifted OLA tail already holds ~98% of the next hop's first samples: it is
        //    passed as a look-only preview so the limiter sees peaks across the hop boundary.
        self.safety.process_hop_with_preview(
            ch,
            &mut self.out_hop_l,
            &mut self.out_hop_r,
            &self.ola_l[..TP_PREVIEW],
            &self.ola_r[..TP_PREVIEW],
        );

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
            shock_guard_active: self.safety.shock_guard_active,
            feedback_guard_active: self.safety.feedback_guard_active,
            algorithmic_latency_ms: self.algorithmic_latency_ms(),
            last_hop_us: t0.elapsed().as_secs_f32() * 1_000_000.0,
            peak_out_dbfs: self.safety.last_peak_out_dbfs,
            true_peak_out_dbfs: self.safety.last_true_peak_dbfs,
            est_output_dba: self.safety.est_output_dba,
            dose_pct_weekly_sensitive: self.safety.dose_pct_weekly_sensitive,
        };
    }
}
