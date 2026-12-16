use std::f32::consts::PI;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use crate::erb::SYNTH_LEN;
use crate::profile::{MisoffConfig, TriggerProfileId};
use crate::{EngineMode, MisoffEngine, MisoffNetV2};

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
    pub true_peak_out_dbfs: f32,
    pub avg_speech_protection: f32,
    pub feedback_guard_triggered: bool,
    pub shock_guard_triggered: bool,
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

/// Generates synthetic clean female voice (F0 220-340 Hz + formants + brief /s/ tails).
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
        let s_env = ((t * 3.4 - 0.85).sin() - 0.82).max(0.0) * 5.0;
        let w = rng.next_bipolar();
        let hp_noise = w - s_lp;
        s_lp += 0.35 * (w - s_lp);
        *s = (0.20 * syll * harmonics + 0.03 * s_env.min(1.0) * hp_noise).clamp(-0.9, 0.9);
    }
    out
}

/// Generates high-pitched female laughter bursts (F0 340-620 Hz @ 5 Hz cadence, e.g. TWICE laughs).
pub fn gen_female_laughter_high_pitch(sr: u32, duration_sec: f32) -> Vec<f32> {
    let n = (sr as f32 * duration_sec) as usize;
    let mut out = vec![0.0f32; n];
    let mut phase = 0.0f32;
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let burst = (2.0 * PI * 4.8 * t).sin().max(0.0).powf(0.5);
        let f0 = 490.0 + 110.0 * (2.0 * PI * 1.4 * t).sin();
        phase += 2.0 * PI * f0 / sr as f32;
        let harmonics = 0.60 * phase.sin()
            + 0.32 * (2.0 * phase).sin()
            + 0.20 * (3.0 * phase).sin()
            + 0.10 * (4.0 * phase).sin();
        *s = (0.20 * burst * harmonics).clamp(-0.9, 0.9);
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
        let cycle = (t * 2.1 * 2.0 * PI).sin();
        let active_bite = cycle > 0.15;
        if active_bite && (rng.next_u32() % 110) == 0 {
            burst_env = 0.55;
        }
        burst_env *= 0.985;

        let w = rng.next_bipolar();
        let hp = w - prev_w;
        prev_w = w;
        lp_state += 0.05 * (w - lp_state);
        let crunch = burst_env * (0.75 * hp + 0.20 * lp_state);
        *s = crunch.clamp(-0.85, 0.85);
    }
    out
}

/// Generates structural low-frequency footstep / bass thump impacts (55 - 95 Hz @ 1.8 Hz cadence).
pub fn gen_sub_bass_footsteps(sr: u32, duration_sec: f32) -> Vec<f32> {
    let n = (sr as f32 * duration_sec) as usize;
    let mut out = vec![0.0f32; n];
    let step_samples = (sr as f32 / 1.8) as usize;
    for (i, s) in out.iter_mut().enumerate() {
        let pos = i % step_samples;
        let t = pos as f32 / sr as f32;
        let env = (-t / 0.045).exp();
        let thump = 0.45 * env * (2.0 * PI * 72.0 * t).sin();
        *s = thump.clamp(-0.85, 0.85);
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

/// Runs the full zero-human-exposure synthetic validation suite (pure DSP).
pub fn run_benchmark_suite() -> BenchmarkReport {
    run_benchmark_suite_with_model(None, 0.0)
}

/// Runs the full zero-human-exposure synthetic validation suite with optional `MisoffNetV2` weights.
pub fn run_benchmark_suite_with_model(
    model_bytes: Option<&[u8]>,
    blend_alpha: f32,
) -> BenchmarkReport {
    let mode = match model_bytes {
        Some(bytes) if MisoffNetV2::from_bytes(bytes).is_some() => EngineMode::Hybrid {
            model_bytes: Some(Arc::from(bytes)),
            blend_alpha,
        },
        _ => EngineMode::default(),
    };
    run_benchmark_suite_with_mode(&mode)
}

/// Runs the synthetic validation suite with an explicit `EngineMode` (hybrid or DSP-only).
pub fn run_benchmark_suite_with_mode(mode: &EngineMode) -> BenchmarkReport {
    let sr = 48_000u32;
    let mut total_audio_sec = 0.0f32;
    let mut total_process_sec = 0.0f64;
    let mut scenarios = Vec::new();

    let run_mono_scenario = |input_mono: Vec<f32>,
                             cfg: MisoffConfig,
                             total_audio_sec: &mut f32,
                             total_process_sec: &mut f64|
     -> (Vec<f32>, f32, f32, bool, bool) {
        let mut engine =
            MisoffEngine::with_mode(cfg, mode).unwrap_or_else(|| MisoffEngine::new(cfg));
        let lat = engine.algorithmic_latency_samples();
        let mut work = input_mono;
        let dur = work.len() as f32 / sr as f32;
        *total_audio_sec += dur;

        let mut speech_sum = 0.0f64;
        let mut hops = 0usize;
        let mut fb_triggered = false;
        let mut shock_triggered = false;
        let mut max_tp_db = -120.0f32;

        let t0 = Instant::now();
        for chunk in work.chunks_mut(128) {
            engine.process_interleaved(chunk);
            let tel = engine.telemetry();
            speech_sum += tel.speech_protection as f64;
            fb_triggered |= tel.feedback_guard_active;
            shock_triggered |= tel.shock_guard_active;
            max_tp_db = max_tp_db.max(tel.true_peak_out_dbfs);
            hops += 1;
        }
        *total_process_sec += t0.elapsed().as_secs_f64();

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
        (aligned, avg_sp, max_tp_db, fb_triggered, shock_triggered)
    };

    // 1. Clean female voice (220-340 Hz)
    {
        let raw = gen_clean_female_voice(sr, 2.0);
        let (in_rms, _) = rms_and_peak(&raw[SYNTH_LEN..]);
        let in_hf = hf_rms(&raw[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.80,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let hf_atten_db = (to_dbfs(in_hf) - to_dbfs(hf_rms(&out))).max(0.0);
        let passed = delta_db.abs() < 1.2 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "clean_female_voice".into(),
            duration_sec: 2.0,
            rms_delta_db: delta_db,
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Voz femenina (220-340 Hz) preservada".into(),
        });
    }

    // 2. High-pitched female laughter (340-620 Hz, e.g. TWICE laughs)
    {
        let raw = gen_female_laughter_high_pitch(sr, 2.0);
        let (in_rms, _) = rms_and_peak(&raw[SYNTH_LEN..]);
        let in_hf = hf_rms(&raw[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.80,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let passed = delta_db.abs() < 1.2 && avg_sp > 0.30 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "female_laughter_high_pitch".into(),
            duration_sec: 2.0,
            rms_delta_db: delta_db,
            hf_attenuation_db: (to_dbfs(in_hf) - to_dbfs(hf_rms(&out))).max(0.0),
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Risa femenina aguda (340-620 Hz) protegida por peine 70-800 Hz".into(),
        });
    }

    // 3. Clean male voice (110-155 Hz)
    {
        let raw = gen_clean_male_voice(sr, 1.5);
        let (in_rms, _) = rms_and_peak(&raw[SYNTH_LEN..]);
        let in_hf = hf_rms(&raw[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.80,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let passed = delta_db.abs() < 1.2 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "clean_male_voice".into(),
            duration_sec: 1.5,
            rms_delta_db: delta_db,
            hf_attenuation_db: (to_dbfs(in_hf) - to_dbfs(hf_rms(&out))).max(0.0),
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Voz masculina grave (110-155 Hz) preservada".into(),
        });
    }

    // 4. Pure chewing/crunch triggers -> strong HF relief WITHOUT muting
    {
        let raw = gen_chewing_crunch_triggers(sr, 2.5);
        let (in_rms, _) = rms_and_peak(&raw[SYNTH_LEN..]);
        let in_hf = hf_rms(&raw[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.85,
            naturalness_floor: 0.14,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let hf_atten_db = to_dbfs(in_hf) - to_dbfs(hf_rms(&out));
        let res_db = to_dbfs(out_rms);
        let passed = hf_atten_db >= 7.5 && res_db > -55.0 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "pure_trigger_chewing_crunch".into(),
            duration_sec: 2.5,
            rms_delta_db: delta_db,
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: res_db,
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Alivio >=7.5 dB en banda crítica sin mutear".into(),
        });
    }

    // 5. Eating & female voice simultaneous mix
    {
        let v = gen_clean_female_voice(sr, 2.0);
        let c = gen_chewing_crunch_triggers(sr, 2.0);
        let mix: Vec<f32> = v
            .iter()
            .zip(c.iter())
            .map(|(a, b)| (a + b).clamp(-0.95, 0.95))
            .collect();
        let (in_rms, _) = rms_and_peak(&mix[SYNTH_LEN..]);
        let in_hf = hf_rms(&mix[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.82,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(mix, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let hf_atten_db = to_dbfs(in_hf) - to_dbfs(hf_rms(&out));
        let passed = hf_atten_db >= 3.5 && avg_sp > 0.22 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "eating_mouth_mix".into(),
            duration_sec: 2.0,
            rms_delta_db: to_dbfs(out_rms) - to_dbfs(in_rms),
            hf_attenuation_db: hf_atten_db,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Alivio de crujidos protegiendo voz femenina simultánea".into(),
        });
    }

    // 6. Sub-bass structural footsteps (SubBassImpact profile)
    {
        let raw = gen_sub_bass_footsteps(sr, 2.0);
        let (in_rms, _) = rms_and_peak(&raw[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::SubBassImpact,
            intensity: 0.85,
            naturalness_floor: 0.18,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let passed = delta_db <= -3.0 && to_dbfs(out_rms) > -50.0 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "sub_bass_footsteps_thump".into(),
            duration_sec: 2.0,
            rms_delta_db: delta_db,
            hf_attenuation_db: (-delta_db).max(0.0),
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Impactos estructurales 25-145 Hz suavizados sin mutear".into(),
        });
    }

    // 7. Harmonic music preservation
    {
        let raw = gen_music_harmonics(sr, 1.5);
        let (in_rms, _) = rms_and_peak(&raw[SYNTH_LEN..]);
        let in_hf = hf_rms(&raw[SYNTH_LEN..]);
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::VoiceCloseMic,
            intensity: 0.85,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, _, _) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let delta_db = to_dbfs(out_rms) - to_dbfs(in_rms);
        let passed = delta_db.abs() < 0.8 && tp_db <= -0.95;
        scenarios.push(ScenarioResult {
            name: "music_harmonics".into(),
            duration_sec: 1.5,
            rms_delta_db: delta_db,
            hf_attenuation_db: (to_dbfs(in_hf) - to_dbfs(hf_rms(&out))).max(0.0),
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: false,
            shock_guard_triggered: false,
            passed,
            notes: "Acordes armónicos intactos (< 0.8 dB)".into(),
        });
    }

    // 8. Safety overload (+9 dB spike, acoustic shock onset, + 3.2 kHz howling)
    {
        let n = (sr as f32 * 1.2) as usize;
        let mut raw = vec![0.0f32; n];
        for (i, s) in raw.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            // Quiet initial 200 ms, then sudden violent +24 dB shock tone + howling
            let shock_burst = if (9600..14_400).contains(&i) {
                0.95 * (2.0 * PI * 3200.0 * t).sin()
            } else if i >= 14_400 {
                0.65 * (2.0 * PI * 3200.0 * t).sin()
            } else {
                0.002 * (2.0 * PI * 1000.0 * t).sin()
            };
            let spike = if i == 11_000 { 3.0 } else { 0.0 };
            *s = shock_burst + spike;
        }
        let cfg = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::Balanced,
            safety_ceiling_db: -1.0,
            anti_feedback: true,
            ..MisoffConfig::default()
        };
        let (out, avg_sp, tp_db, fb, shock) =
            run_mono_scenario(raw, cfg, &mut total_audio_sec, &mut total_process_sec);
        let (out_rms, out_peak) = rms_and_peak(&out);
        let finite_ok = out.iter().all(|x| x.is_finite());
        let passed = finite_ok && tp_db <= -0.95 && fb && shock;
        scenarios.push(ScenarioResult {
            name: "safety_shock_truepeak_howling".into(),
            duration_sec: 1.2,
            rms_delta_db: 0.0,
            hf_attenuation_db: 0.0,
            residual_rms_dbfs: to_dbfs(out_rms),
            peak_out_dbfs: to_dbfs(out_peak),
            true_peak_out_dbfs: tp_db,
            avg_speech_protection: avg_sp,
            feedback_guard_triggered: fb,
            shock_guard_triggered: shock,
            passed,
            notes: "True-Peak 8x <= -1 dBFS, anti-shock TTTS y anti-acople activos".into(),
        });
    }

    let total_process_ms = (total_process_sec * 1000.0) as f32;
    let rtf = total_process_sec as f32 / total_audio_sec.max(1e-6);
    let all_passed = scenarios.iter().all(|s| s.passed);

    BenchmarkReport {
        sample_rate: sr,
        algorithmic_latency_ms: SYNTH_LEN as f32 * 1000.0 / sr as f32,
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
    use crate::erb::{ErbFilterbank, HOP_SIZE};
    use crate::estimator::{HybridNeuralEstimator, MisoffNetV2};
    use crate::safety::db_to_linear;

    #[test]
    fn test_asymmetric_wola_512_perfect_reconstruction() {
        // Verify exact mathematical window sum w_a[256+m]*w_s[m] + w_a[384+m]*w_s[128+m] == 1.0
        let erb = ErbFilterbank::new(48_000);
        for m in 0..HOP_SIZE {
            let sum = erb.analysis_window[256 + m] * erb.synthesis_window[m]
                + erb.analysis_window[384 + m] * erb.synthesis_window[HOP_SIZE + m];
            assert!(
                (sum - 1.0).abs() < 1e-6,
                "Window PR violation at m={m}: {sum}"
            );
        }

        // End-to-end streaming reconstruction with exact 256-sample (5.33 ms) latency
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
        assert_eq!(engine.algorithmic_latency_samples(), 256);

        let frames = 4096usize;
        let mut orig = vec![0.0f32; frames * 2];
        for f in 0..frames {
            let t = f as f32 / sr as f32;
            orig[f * 2] = 0.08 * (2.0 * PI * 4000.0 * t).sin();
            orig[f * 2 + 1] = 0.07 * (2.0 * PI * 6000.0 * t).sin();
        }
        let mut proc = orig.clone();
        engine.process_interleaved(&mut proc);

        let lat = engine.algorithmic_latency_samples();
        let mut err_sq = 0.0f64;
        let mut sig_sq = 0.0f64;
        for f in 1024..(frames - lat) {
            let dl = (proc[(f + lat) * 2] - orig[f * 2]) as f64;
            let dr = (proc[(f + lat) * 2 + 1] - orig[f * 2 + 1]) as f64;
            err_sq += dl * dl + dr * dr;
            sig_sq += (orig[f * 2] as f64).powi(2) + (orig[f * 2 + 1] as f64).powi(2);
        }
        let rel_rms = (err_sq / sig_sq).sqrt();
        assert!(
            rel_rms < 1e-2,
            "Expected near-exact asymmetric WOLA reconstruction, got {rel_rms}"
        );
    }

    #[test]
    fn intensive_preserves_percussion_and_recovers_after_music() {
        let mut engine = MisoffEngine::new(MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingAsmr,
            intensity: 1.0,
            naturalness_floor: db_to_linear(-22.0),
            ..MisoffConfig::default()
        });
        let mut rng = Rng::new(72);
        let mut music = gen_music_harmonics(48_000, 3.0);
        for (i, sample) in music.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            let beat = (i % 9600) as f32 / 48_000.0;
            *sample += 0.18 * (2.0 * PI * 92.0 * t).sin()
                + 0.18 * rng.next_bipolar() * (-beat / 0.03).exp();
        }
        let crunch = gen_chewing_crunch_triggers(48_000, 3.0);
        let mut processed = music.clone();
        processed.extend_from_slice(&crunch);
        processed.resize(processed.len() + SYNTH_LEN, 0.0);
        engine.process_interleaved(&mut processed);
        let (song, eating) = processed[SYNTH_LEN..].split_at(music.len());
        let retained = hf_rms(&song[48_000..]) / hf_rms(&music[48_000..]);
        assert!(
            (0.94..1.02).contains(&retained),
            "Percussion retained: {retained}"
        );
        let remaining = hf_rms(&eating[72_000..]) / hf_rms(&crunch[72_000..]);
        assert!(remaining < 0.75, "Crunch remaining: {remaining}");
    }

    /// Audio after a long pause must sound as clear as at stream start (it used to come back
    /// muffled for about a second), while triggers after the pause keep their relief.
    #[test]
    fn resume_after_silence_is_not_muffled_and_keeps_relief() {
        let sr = 48_000;
        let config = MisoffConfig {
            channels: 1,
            profile: TriggerProfileId::EatingAsmr,
            ..MisoffConfig::default()
        };
        let run = |engine: &mut MisoffEngine, signal: &[f32]| {
            let mut buf = signal.to_vec();
            for chunk in buf.chunks_mut(480) {
                engine.process_interleaved(chunk);
            }
            buf
        };
        let voice = gen_clean_female_voice(sr, 3.0);
        let content: Vec<f32> = gen_music_harmonics(sr, 3.0)
            .iter()
            .zip(&voice)
            .map(|(m, v)| m + v)
            .collect();
        let crunch = gen_chewing_crunch_triggers(sr, 3.0);
        let silence = vec![0.0f32; 20 * sr as usize];
        let first_second = SYNTH_LEN..SYNTH_LEN + sr as usize;

        let mut fresh = MisoffEngine::new(config);
        let fresh_out = run(&mut fresh, &content);
        let mut resumed = MisoffEngine::new(config);
        run(&mut resumed, &content);
        run(&mut resumed, &content);
        run(&mut resumed, &silence);
        let resumed_out = run(&mut resumed, &content);

        let input_hf = hf_rms(&content[..sr as usize]);
        let fresh_hf = hf_rms(&fresh_out[first_second.clone()]) / input_hf;
        let resumed_hf = hf_rms(&resumed_out[first_second]) / input_hf;
        assert!(
            resumed_hf > 0.89 && resumed_hf > 0.97 * fresh_hf,
            "Highs kept in the first second after a pause: {resumed_hf} (fresh {fresh_hf})"
        );

        let mut fresh = MisoffEngine::new(config);
        let fresh_crunch = run(&mut fresh, &crunch);
        let mut resumed = MisoffEngine::new(config);
        run(&mut resumed, &content);
        run(&mut resumed, &silence);
        let resumed_crunch = run(&mut resumed, &crunch);
        let tail = SYNTH_LEN + sr as usize / 2..crunch.len();
        let input_crunch = hf_rms(&crunch[tail.start - SYNTH_LEN..tail.end - SYNTH_LEN]);
        let fresh_left = hf_rms(&fresh_crunch[tail.clone()]) / input_crunch;
        let resumed_left = hf_rms(&resumed_crunch[tail]) / input_crunch;
        assert!(
            resumed_left < 1.05 * fresh_left && resumed_left < 0.8,
            "Crunch left after a pause: {resumed_left} (fresh {fresh_left})"
        );
    }

    #[test]
    fn intensive_chewing_preserves_clean_audio_and_reduces_crunch() {
        let run = |signal: &[f32], profile| {
            let mut engine = MisoffEngine::new(MisoffConfig {
                channels: 1,
                profile,
                ..MisoffConfig::default()
            });
            let mut out = signal.to_vec();
            out.resize(signal.len() + SYNTH_LEN, 0.0);
            engine.process_interleaved(&mut out);
            let aligned = &out[SYNTH_LEN..];
            assert!(aligned
                .iter()
                .all(|v| v.is_finite() && v.abs() <= db_to_linear(-1.0)));
            to_dbfs(rms_and_peak(aligned).0)
        };
        let intensive = TriggerProfileId::EatingAsmr;
        for signal in [
            gen_clean_female_voice(48_000, 1.5),
            gen_clean_male_voice(48_000, 1.5),
            gen_female_laughter_high_pitch(48_000, 1.5),
            gen_music_harmonics(48_000, 1.5),
        ] {
            let loss = to_dbfs(rms_and_peak(&signal).0) - run(&signal, intensive);
            assert!(loss.abs() < 0.5, "Clean signal loss: {loss} dB");
        }
        let crunch = gen_chewing_crunch_triggers(48_000, 2.0);
        let standard = run(&crunch, TriggerProfileId::EatingMouth);
        let reduced = run(&crunch, intensive);
        assert!(
            reduced < standard - 1.0 && reduced > -45.0,
            "{standard} vs {reduced}"
        );
    }

    #[test]
    fn test_full_synthetic_benchmark_suite() {
        let report = run_benchmark_suite();
        for s in &report.scenarios {
            assert!(s.passed, "Scenario failed: {s:?}");
        }
        assert!(report.all_passed);
    }

    #[test]
    fn test_hearing_safety_true_peak_nan_and_dose() {
        let cfg = MisoffConfig {
            channels: 2,
            safety_ceiling_db: -1.0,
            comfort_velvet_level: 0.6,
            ..MisoffConfig::default()
        };
        let mut engine = MisoffEngine::new(cfg);
        let ceil = db_to_linear(-1.0);
        let mut buf = vec![0.0f32; 2048 * 2];
        // Inter-sample peak pattern (+1, +1, -1, -1) + extreme spikes + NaN/Inf
        for i in (100..200).step_by(4) {
            buf[i * 2] = 1.1;
            buf[(i + 1) * 2] = 1.1;
            buf[(i + 2) * 2] = -1.1;
            buf[(i + 3) * 2] = -1.1;
        }
        buf[600] = 3.5;
        buf[601] = -4.2;
        buf[800] = f32::NAN;
        buf[801] = f32::INFINITY;
        buf[802] = f32::NEG_INFINITY;
        engine.process_interleaved(&mut buf);

        for &s in &buf {
            assert!(s.is_finite(), "Non-finite output sample");
            assert!(
                s.abs() <= ceil + 1e-3,
                "Exceeded safety ceiling: {s} > {ceil}"
            );
        }
        let tel = engine.telemetry();
        assert!(tel.true_peak_out_dbfs <= -0.95);
        assert!(tel.est_output_dba >= 30.0);
        assert!(tel.dose_pct_weekly_sensitive >= 0.0);
    }

    #[test]
    fn default_engine_matches_embedded_v3() {
        let config = MisoffConfig {
            channels: 1,
            ..MisoffConfig::default()
        };
        let mut engine = MisoffEngine::new(config);
        let mut reference = MisoffEngine::with_neural_bytes(config, crate::EMBEDDED_MODEL_V3, 0.50)
            .expect("valid embedded V3 weights");
        let mut samples = gen_chewing_crunch_triggers(48_000, 0.5);
        let mut expected = samples.clone();
        engine.process_interleaved(&mut samples);
        reference.process_interleaved(&mut expected);
        assert_eq!(samples, expected);
    }

    #[test]
    fn test_misoffnet_v2_serialization_and_inference() {
        let mut net = MisoffNetV2::default();
        net.b_out[12] = 1.2;
        net.b_out[32] = 0.8;
        let bytes = net.to_bytes();
        let loaded = MisoffNetV2::from_bytes(&bytes).expect("valid MisoffNetV2 bytes");
        let mut engine = MisoffEngine::with_estimator(
            MisoffConfig::default(),
            Box::new(HybridNeuralEstimator::new(Some(loaded), 0.4)),
        );
        let mut buf = vec![0.05f32; 512 * 2];
        engine.process_interleaved(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));
        assert_eq!(
            engine.estimator_name(),
            "HybridNeuralEstimator(MisoffNetV2)"
        );
    }

    #[test]
    fn test_engine_mode_selects_hybrid_or_dsp_only() {
        let cfg = MisoffConfig::default();
        let dsp = MisoffEngine::with_mode(cfg, &EngineMode::DspOnly).expect("dsp engine");
        assert_eq!(dsp.estimator_name(), "PsychoacousticEstimator");
        drop(dsp);
        let hybrid = MisoffEngine::with_mode(cfg, &EngineMode::default()).expect("hybrid engine");
        assert_eq!(
            hybrid.estimator_name(),
            "HybridNeuralEstimator(MisoffNetV2)"
        );
    }

    #[test]
    fn test_engine_mode_custom_weights_valid_and_invalid() {
        // Debug builds keep several 168 KB `MisoffNetV2` copies on the stack: use a roomy thread.
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(engine_mode_custom_weights_body)
            .expect("spawn test thread")
            .join()
            .expect("custom weights test panicked");
    }

    fn engine_mode_custom_weights_body() {
        let cfg = MisoffConfig::default();
        let custom = EngineMode::Hybrid {
            model_bytes: Some(Arc::from(MisoffNetV2::default().to_bytes())),
            blend_alpha: 0.3,
        };
        assert!(custom.is_valid());
        let mut eng = MisoffEngine::with_mode(cfg, &custom).expect("custom weights engine");
        assert_eq!(eng.estimator_name(), "HybridNeuralEstimator(MisoffNetV2)");
        let mut buf = vec![0.05f32; 512 * 2];
        eng.process_interleaved(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));
        drop(eng);

        let broken = EngineMode::Hybrid {
            model_bytes: Some(Arc::from(&b"not a model"[..])),
            blend_alpha: 0.5,
        };
        assert!(!broken.is_valid());
        assert!(MisoffEngine::with_mode(cfg, &broken).is_none());
    }

    #[test]
    fn test_dsp_only_benchmark_suite_passes() {
        let report = run_benchmark_suite_with_mode(&EngineMode::DspOnly);
        assert!(report.all_passed);
    }
}
