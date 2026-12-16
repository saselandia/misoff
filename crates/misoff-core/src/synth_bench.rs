use std::f32::consts::PI;
use std::time::Instant;

use serde::Serialize;

use crate::profile::{MisoffConfig, TriggerProfileId};
use crate::MisoffEngine;

/// Deterministic PRNG (xorshift64) so synthetic benchmarks require no external crates
/// and remain 100% reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }

    /// Uniform in [-1.0, 1.0]
    #[inline]
    fn next_bipolar(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ScenarioResult {
    pub name: String,
    pub duration_sec: f32,
    pub rms_delta_db: f32,
    pub hf_attenuation_db: f32,
    pub residual_rms_dbfs: f32,
    pub peak_out_dbfs: f32,
    pub avg_speech_protection: f32,
    pub feedback_guard_triggered: bool,
    pub passed: bool,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub sample_rate: u32,
    pub algorithmic_latency_ms: f32,
    pub total_audio_sec: f32,
    pub total_process_ms: f32,
    pub real_time_factor: f32,
    pub estimated_single_core_pct: f32,
    pub scenarios: Vec<ScenarioResult>,
    pub all_passed: bool,
}

/// Generates synthetic clean female voice (F0 220-330 Hz + vocal formants + brief /s/ tails).
pub fn gen_clean_female_voice(sr: u32, duration_sec: f32) -> Vec<f32> {
    let n = (sr as f32 * duration_sec) as usize;
    let mut out = vec![0.0f32; n];
    let mut rng = Rng::new(42);
    let mut phase = 0.0f32;
    let mut s_lp = 0.0f32;
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let syll = (t * 3.4).sin().max(0.0).powf(0.6);
        let f0 = 260.0 + 55.0 * (2.0 * PI * 1.8 * t).sin();
        phase += 2.0 * PI * f0 / sr as f32;
        let harmonics = 0.55 * phase.sin()
            + 0.30 * (2.0 * phase).sin()
            + 0.22 * (3.0 * phase).sin()
            + 0.14 * (4.0 * phase).sin()
            + 0.08 * (6.0 * phase).sin();
        // Gentle /s/ consonant bursts at syllable ends
        let s_env = ((t * 3.4 - 0.85).sin() - 0.82).max(0.0) * 5.0;
        let w = rng.next_bipolar();
        let hp_noise = w - s_lp;
        s_lp += 0.35 * (w - s_lp);
        *s = (0.20 * syll * harmonics + 0.03 * s_env.min(1.0) * hp_noise).clamp(-0.9, 0.9);
    }
    out
}

/// Generates synthetic clean male voice (F0 110-155 Hz + formants).
pub fn gen_clean_male_voice(sr: u32, duration_sec: f32) -> Vec<f32> {
    let n = (sr as f32 * duration_sec) as usize;
    let mut out = vec![0.0f32; n];
    let mut phase = 0.0f32;
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let syll = (t * 2.9 + 0.5).sin().max(0.0).powf(0.5);
        let f0 = 128.0 + 22.0 * (2.0 * PI * 1.3 * t).sin();
        phase += 2.0 * PI * f0 / sr as f32;
        let harmonics = 0.60 * phase.sin()
            + 0.34 * (2.0 * phase).sin()
            + 0.25 * (3.0 * phase).sin()
            + 0.16 * (5.0 * phase).sin()
            + 0.10 * (7.0 * phase).sin();
        *s = (0.22 * syll * harmonics).clamp(-0.9, 0.9);
    }
    out
}

/// Generates realistic eating/chewing & wet-click bursts (broadband HF impulses + crunch trains).
pub fn gen_chewing_crunch_triggers(sr: u32, duration_sec: f32) -> Vec<f32> {
    let n = (sr as f32 * duration_sec) as usize;
    let mut out = vec![0.0f32; n];
    let mut rng = Rng::new(1337);
    let mut lp_state = 0.0f32;
    let mut prev_w = 0.0f32;
    let mut burst_env = 0.0f32;

    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        // Rhythmic chewing cycle (~2.6 Hz) with crisp micro-impulses inside each bite
        let cycle = (t * 2.6 * 2.0 * PI).sin();
        let active_bite = cycle > 0.15;
        if active_bite && (rng.next_u32() % 110) == 0 {
            burst_env = 0.55;
        }
        burst_env *= 0.985;

        let w = rng.next_bipolar();
        // Band-shaped HF crisp/wet energy (1.5 - 12 kHz) + low mouth thump
        let hp = w - prev_w;
        prev_w = w;
        lp_state += 0.05 * (w - lp_state);
        let crunch = burst_env * (0.75 * hp + 0.20 * lp_state);
        *s = crunch.clamp(-0.85, 0.85);
    }
    out
}

/// Generates soft harmonic music chords.
pub fn gen_music_harmonics(sr: u32, duration_sec: f32) -> Vec<f32> {
    let n = (sr as f32 * duration_sec) as usize;
    let mut out = vec![0.0f32; n];
    let freqs = [261.63f32, 329.63, 392.00, 523.25];
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let mut acc = 0.0f32;
        for &f in &freqs {
            acc += (2.0 * PI * f * t).sin();
        }
        *s = 0.08 * acc;
    }
    out
}

/// Measures high-frequency (>1.8 kHz) RMS via simple 1st-order difference high-pass.
fn hf_rms(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut sq = 0.0f64;
    for i in 1..samples.len() {
        let d = (samples[i] - samples[i - 1]) as f64;
        sq += d * d;
    }
    (sq / (samples.len() - 1) as f64).sqrt() as f32
}

fn rms_and_peak(samples: &[f32]) -> (f32, f32) {
    let mut sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sq += (s as f64) * (s as f64);
    }
    let rms = (sq / samples.len().max(1) as f64).sqrt() as f32;
    (rms, peak)
}

fn to_dbfs(v: f32) -> f32 {
    if v > 1e-6 {
        20.0 * v.log10()
    } else {
        -120.0
    }
}

/// Runs the full zero-human-exposure synthetic validation suite.
pub fn run_benchmark_suite() -> BenchmarkReport {
    let sr = 48_000u32;
    let mut total_audio_sec = 0.0f32;
    let mut total_process_sec = 0.0f64;
    let mut scenarios = Vec::new();

    let run_mono_scenario = |_name: &str,
                             input_mono: Vec<f32>,
                             cfg: MisoffConfig,
                             total_audio_sec: &mut f32,
                             total_process_sec: &mut f64|
     -> (Vec<f32>, f32, bool) {
        let mut engine = MisoffEngine::new(cfg);
        let lat = engine.algorithmic_latency_samples();
        let mut work = input_mono;
        let dur = work.len() as f32 / sr as f32;
        *total_audio_sec += dur;

        let mut speech_sum = 0.0f64;
        let mut hops = 0usize;
        let mut fb_triggered = false;

        let t0 = Instant::now();
        for chunk in work.chunks_mut(128) {
            engine.process_interleaved(chunk);
            let tel = engine.telemetry();
            speech_sum += tel.speech_protection as f64;
            fb_triggered |= tel.feedback_guard_active;
            hops += 1;
        }
        *total_process_sec += t0.elapsed().as_secs_f64();

        // Trim initial WOLA latency alignment (128 samples)
        let aligned = if work.len() > lat + 256 {
            work[lat..].to_vec()
        } else {
            work
        };
        let avg_sp = if hops > 0 {
            (speech_sum / hops as f64) as f32
        } else {
            0.0
        };
        (aligned, avg_sp, fb_triggered)
    };

    // 1. Clean female voice (TWICE-range pitch 220-330 Hz)
    {
        let raw = gen_clean_female_voice(sr, 2.5);
        let (in_rms, _) = rms_and_peak(&raw[128..]);
        let in_hf = hf_rms(&raw[128..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.80,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, _) = run_mono_scenario(
            "clean_female_voice",
            raw.clone(),
            cfg,
            &mut total_audio_sec,
            &mut total_process_sec,
        );
        let (out_rms, out_peak) = rms_and_peak(&out);
        let out_hf = hf_rms(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let hf_atten_db = (to_dbfs(in_hf) - to_dbfs(out_hf)).max(0.0);
        let passed = delta_db.abs() < 1.5 && to_dbfs(out_peak) <= -0.95;
        scenarios.push(ScenarioResult {
            name: "clean_female_voice".into(),
            duration_sec: 2.5,
            rms_delta_db: delta_db,
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            passed,
            notes: "Voz femenina aguda (220-330 Hz) preservada con claridad".into(),
        });
    }

    // 2. Clean male voice (110-155 Hz)
    {
        let raw = gen_clean_male_voice(sr, 2.0);
        let (in_rms, _) = rms_and_peak(&raw[128..]);
        let in_hf = hf_rms(&raw[128..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.80,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, _) = run_mono_scenario(
            "clean_male_voice",
            raw.clone(),
            cfg,
            &mut total_audio_sec,
            &mut total_process_sec,
        );
        let (out_rms, out_peak) = rms_and_peak(&out);
        let out_hf = hf_rms(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let hf_atten_db = (to_dbfs(in_hf) - to_dbfs(out_hf)).max(0.0);
        let passed = delta_db.abs() < 1.5 && to_dbfs(out_peak) <= -0.95;
        scenarios.push(ScenarioResult {
            name: "clean_male_voice".into(),
            duration_sec: 2.0,
            rms_delta_db: delta_db,
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            passed,
            notes: "Voz masculina grave (110-155 Hz) preservada".into(),
        });
    }

    // 3. Pure chewing/crunch triggers -> strong HF relief WITHOUT muting
    {
        let raw = gen_chewing_crunch_triggers(sr, 2.5);
        let (in_rms, _) = rms_and_peak(&raw[128..]);
        let in_hf = hf_rms(&raw[128..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.85,
            naturalness_floor: 0.14,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, _) = run_mono_scenario(
            "pure_trigger_chewing_crunch",
            raw.clone(),
            cfg,
            &mut total_audio_sec,
            &mut total_process_sec,
        );
        let (out_rms, out_peak) = rms_and_peak(&out);
        let out_hf = hf_rms(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let hf_atten_db = to_dbfs(in_hf) - to_dbfs(out_hf);
        let res_db = to_dbfs(out_rms);
        let passed = hf_atten_db >= 7.0 && res_db > -55.0 && to_dbfs(out_peak) <= -0.95;
        scenarios.push(ScenarioResult {
            name: "pure_trigger_chewing_crunch".into(),
            duration_sec: 2.5,
            rms_delta_db: delta_db,
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: res_db,
            peak_out_dbfs: to_dbfs(out_peak),
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            passed,
            notes: "Alivio >=7 dB en banda crítica sin mutear (audio orgánico presente)".into(),
        });
    }

    // 4. Eating & female voice simultaneous mix
    {
        let v = gen_clean_female_voice(sr, 2.5);
        let c = gen_chewing_crunch_triggers(sr, 2.5);
        let mix: Vec<f32> = v.iter().zip(c.iter()).map(|(a, b)| (a + b).clamp(-0.95, 0.95)).collect();
        let (in_rms, _) = rms_and_peak(&mix[128..]);
        let in_hf = hf_rms(&mix[128..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.82,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, _) = run_mono_scenario(
            "eating_mouth_mix",
            mix,
            cfg,
            &mut total_audio_sec,
            &mut total_process_sec,
        );
        let (out_rms, out_peak) = rms_and_peak(&out);
        let out_hf = hf_rms(&out);
        let hf_atten_db = to_dbfs(in_hf) - to_dbfs(out_hf);
        let passed = hf_atten_db >= 3.5 && avg_sp > 0.20 && to_dbfs(out_peak) <= -0.95;
        scenarios.push(ScenarioResult {
            name: "eating_mouth_mix".into(),
            duration_sec: 2.5,
            rms_delta_db: to_dbfs(out_rms) - to_dbfs(in_rms),
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            passed,
            notes: "Alivio de crujidos mientras protege voz femenina simultánea".into(),
        });
    }

    // 5. Harmonic music preservation
    {
        let raw = gen_music_harmonics(sr, 1.5);
        let (in_rms, _) = rms_and_peak(&raw[128..]);
        let in_hf = hf_rms(&raw[128..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::Balanced,
            intensity: 0.80,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, _) = run_mono_scenario(
            "music_harmonics",
            raw,
            cfg,
            &mut total_audio_sec,
            &mut total_process_sec,
        );
        let (out_rms, out_peak) = rms_and_peak(&out);
        let out_hf = hf_rms(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let passed = delta_db.abs() < 1.0 && to_dbfs(out_peak) <= -0.95;
        scenarios.push(ScenarioResult {
            name: "music_harmonics".into(),
            duration_sec: 1.5,
            rms_delta_db: delta_db,
            hf_attenuation_db: (to_dbfs(in_hf) - to_dbfs(out_hf)).max(0.0),
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            passed,
            notes: "Acordes armónicos intactos".into(),
        });
    }

    // 6. Safety overload (+9 dB spike) + narrowband howling tone (3.2 kHz)
    {
        let n = (sr as f32 * 1.0) as usize;
        let mut raw = vec![0.0f32; n];
        for (i, s) in raw.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let howl = 0.65 * (2.0 * PI * 3200.0 * t).sin();
            let spike = if i == 4000 { 3.0 } else { 0.0 };
            *s = howl + spike;
        }
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::Balanced,
            safety_ceiling_db: -1.0,
            anti_feedback: true,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, fb) = run_mono_scenario(
            "safety_overload_and_howling",
            raw,
            cfg,
            &mut total_audio_sec,
            &mut total_process_sec,
        );
        let (out_rms, out_peak) = rms_and_peak(&out);
        let peak_db = to_dbfs(out_peak);
        let finite_ok = out.iter().all(|x| x.is_finite());
        let passed = finite_ok && peak_db <= -0.95 && fb;
        scenarios.push(ScenarioResult {
            name: "safety_overload_and_howling".into(),
            duration_sec: 1.0,
            rms_delta_db: 0.0,
            hf_attenuation_db: 0.0,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: peak_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: fb,
            passed,
            notes: "Techo <= -1 dBFS y guardia anti-acople activa".into(),
        });
    }

    let total_process_ms = (total_process_sec * 1000.0) as f32;
    let rtf = total_process_sec as f32 / total_audio_sec.max(1e-6);
    let all_passed = scenarios.iter().all(|s| s.passed);

    BenchmarkReport {
        sample_rate: sr,
        algorithmic_latency_ms: 256.0 * 1000.0 / sr as f32,
        total_audio_sec,
        total_process_ms,
        real_time_factor: rtf,
        estimated_single_core_pct: rtf * 100.0,
        scenarios,
        all_passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimator::{HybridNeuralEstimator, MisoffNetV1};
    use crate::safety::db_to_linear;

    #[test]
    fn test_stft_perfect_reconstruction() {
        let sr = 48_000u32;
        let cfg = MisoffConfig {
            sample_rate: sr,
            channels: 2,
            intensity: 0.0,
            bypass: true,
            safety_ceiling_db: -0.3,
            ..MisoffConfig::default()
        };
        let mut engine = MisoffEngine::new(cfg);
        // Generate steady zero-mean stereo sine well above 20 Hz DC blocker corner
        let frames = 4096usize;
        let mut orig = vec![0.0f32; frames * 2];
        for f in 0..frames {
            let t = f as f32 / sr as f32;
            orig[f * 2] = 0.25 * (2.0 * PI * 4000.0 * t).sin();
            orig[f * 2 + 1] = 0.20 * (2.0 * PI * 6000.0 * t).sin();
        }
        let mut proc = orig.clone();
        engine.process_interleaved(&mut proc);

        let lat = engine.algorithmic_latency_samples();
        // Compare after DC blocker settles (~1024 frames)
        let mut err_sq = 0.0f64;
        let mut sig_sq = 0.0f64;
        for f in 1024..(frames - lat) {
            let dl = (proc[(f + lat) * 2] - orig[f * 2]) as f64;
            let dr = (proc[(f + lat) * 2 + 1] - orig[f * 2 + 1]) as f64;
            err_sq += dl * dl + dr * dr;
            sig_sq += (orig[f * 2] as f64).powi(2) + (orig[f * 2 + 1] as f64).powi(2);
        }
        let rel_rms = (err_sq / sig_sq).sqrt();
        assert!(rel_rms < 1e-2, "Expected near-exact reconstruction, got rel_rms={rel_rms}");
    }

    #[test]
    fn test_clean_voice_preservation() {
        let report = run_benchmark_suite();
        let f_res = report.scenarios.iter().find(|s| s.name == "clean_female_voice").unwrap();
        let m_res = report.scenarios.iter().find(|s| s.name == "clean_male_voice").unwrap();
        assert!(f_res.passed, "Female voice failed: {f_res:?}");
        assert!(m_res.passed, "Male voice failed: {m_res:?}");
    }

    #[test]
    fn test_trigger_attenuation_without_muting() {
        let report = run_benchmark_suite();
        let trig = report
            .scenarios
            .iter()
            .find(|s| s.name == "pure_trigger_chewing_crunch")
            .unwrap();
        assert!(trig.passed, "Trigger scenario failed: {trig:?}");
    }

    #[test]
    fn test_mixed_voice_and_eating() {
        let report = run_benchmark_suite();
        let mix = report
            .scenarios
            .iter()
            .find(|s| s.name == "eating_mouth_mix")
            .unwrap();
        assert!(mix.passed, "Mixed voice+eating failed: {mix:?}");
    }

    #[test]
    fn test_hearing_safety_ceiling_and_nan() {
        let cfg = MisoffConfig {
            channels: 2,
            safety_ceiling_db: -1.0,
            ..MisoffConfig::default()
        };
        let mut engine = MisoffEngine::new(cfg);
        let ceil = db_to_linear(-1.0);
        let mut buf = vec![0.0f32; 2048 * 2];
        buf[200] = 3.5;
        buf[201] = -4.2;
        buf[400] = f32::NAN;
        buf[401] = f32::INFINITY;
        buf[402] = f32::NEG_INFINITY;
        engine.process_interleaved(&mut buf);
        for &s in &buf {
            assert!(s.is_finite(), "Non-finite output sample");
            assert!(s.abs() <= ceil + 1e-3, "Exceeded safety ceiling: {s} > {ceil}");
        }
    }

    #[test]
    fn test_anti_feedback_guard() {
        let report = run_benchmark_suite();
        let fb = report
            .scenarios
            .iter()
            .find(|s| s.name == "safety_overload_and_howling")
            .unwrap();
        assert!(fb.passed, "Safety & howling scenario failed: {fb:?}");
    }

    #[test]
    fn test_hybrid_neural_estimator_path() {
        let mut net = MisoffNetV1::default();
        net.b_o[10] = 1.5;
        let bytes = net.to_bytes();
        let loaded = MisoffNetV1::from_bytes(&bytes).expect("valid MisoffNetV1 bytes");
        let mut engine = MisoffEngine::with_estimator(
            MisoffConfig::default(),
            Box::new(HybridNeuralEstimator::new(Some(loaded), 0.35)),
        );
        let mut buf = vec![0.05f32; 512 * 2];
        engine.process_interleaved(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));
        assert_eq!(engine.estimator_name(), "HybridNeuralEstimator");
    }
}
