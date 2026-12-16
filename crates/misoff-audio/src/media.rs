use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use misoff_core::erb::HOP_SIZE;
use misoff_core::profile::MisoffConfig;
use misoff_core::MisoffEngine;
use serde::{Deserialize, Serialize};

use crate::AudioError;

#[derive(Debug, Clone)]
pub struct ProcessOptions {
    pub config: MisoffConfig,
    pub start_sec: Option<f64>,
    pub duration_sec: Option<f64>,
    pub model_path: Option<std::path::PathBuf>,
    pub model_blend: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessReport {
    pub input_path: String,
    pub output_path: String,
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub channels: usize,
    pub profile: String,
    pub intensity: f32,
    pub trigger_frames_pct: f32,
    pub avg_trigger_attenuation_db: f32,
    pub max_trigger_attenuation_db: f32,
    pub speech_frames_pct: f32,
    pub peak_output_dbfs: f32,
    pub true_peak_output_dbfs: f32,
    pub safety_limiter_activations: u64,
    pub shock_guard_activations: u64,
    pub processing_time_ms: f64,
    pub real_time_factor: f64,
}

fn is_wav(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
}

fn is_audio_only_output(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "wav" | "flac" | "mp3" | "ogg" | "opus" | "m4a" | "aac"
    )
}

/// Processes a WAV or multimedia (MP4/MKV/WEBM/MP3/...) file through `MisoffEngine`
/// and produces an objective verification report before any human listening.
pub fn process_media_file(
    input: &Path,
    output: &Path,
    opts: &ProcessOptions,
) -> Result<ProcessReport, AudioError> {
    if !input.exists() {
        return Err(AudioError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Input file not found: {}", input.display()),
        )));
    }

    if is_wav(input) && is_wav(output) {
        process_wav_native(input, output, opts)
    } else {
        process_via_ffmpeg(input, output, opts)
    }
}

struct StatsAccumulator {
    total_hops: u64,
    trigger_hops: u64,
    speech_hops: u64,
    atten_sum_db: f64,
    max_atten_db: f32,
    peak_linear: f32,
    max_true_peak_db: f32,
    limiter_hits: u64,
    shock_hits: u64,
}

impl StatsAccumulator {
    fn new() -> Self {
        Self {
            total_hops: 0,
            trigger_hops: 0,
            speech_hops: 0,
            atten_sum_db: 0.0,
            max_atten_db: 0.0,
            peak_linear: 0.0,
            max_true_peak_db: -120.0,
            limiter_hits: 0,
            shock_hits: 0,
        }
    }

    fn record_hop(&mut self, engine: &MisoffEngine, chunk: &[f32]) {
        self.total_hops += 1;
        let tel = engine.telemetry();
        if tel.trigger_activity > 0.15 || tel.attenuation_db > 0.8 {
            self.trigger_hops += 1;
            self.atten_sum_db += tel.attenuation_db as f64;
        }
        if tel.attenuation_db > self.max_atten_db {
            self.max_atten_db = tel.attenuation_db;
        }
        if tel.speech_protection > 0.25 {
            self.speech_hops += 1;
        }
        if tel.safety_limiting {
            self.limiter_hits += 1;
        }
        if tel.shock_guard_active {
            self.shock_hits += 1;
        }
        if tel.true_peak_out_dbfs > self.max_true_peak_db {
            self.max_true_peak_db = tel.true_peak_out_dbfs;
        }
        for &s in chunk {
            let a = s.abs();
            if a > self.peak_linear {
                self.peak_linear = a;
            }
        }
    }

    fn build_report(
        &self,
        input: &Path,
        output: &Path,
        sample_rate: u32,
        channels: usize,
        total_frames: u64,
        cfg: MisoffConfig,
        elapsed_ms: f64,
    ) -> ProcessReport {
        let dur = total_frames as f64 / sample_rate.max(1) as f64;
        let denom = self.total_hops.max(1) as f32;
        let avg_trig_atten = if self.trigger_hops > 0 {
            (self.atten_sum_db / self.trigger_hops as f64) as f32
        } else {
            0.0
        };
        let peak_db = if self.peak_linear > 1e-6 {
            20.0 * self.peak_linear.log10()
        } else {
            -120.0
        };
        ProcessReport {
            input_path: input.display().to_string(),
            output_path: output.display().to_string(),
            duration_sec: dur,
            sample_rate,
            channels,
            profile: cfg.profile.label_es().to_string(),
            intensity: cfg.intensity,
            trigger_frames_pct: (self.trigger_hops as f32 / denom) * 100.0,
            avg_trigger_attenuation_db: avg_trig_atten,
            max_trigger_attenuation_db: self.max_atten_db,
            speech_frames_pct: (self.speech_hops as f32 / denom) * 100.0,
            peak_output_dbfs: peak_db,
            true_peak_output_dbfs: self.max_true_peak_db.max(peak_db),
            safety_limiter_activations: self.limiter_hits,
            shock_guard_activations: self.shock_hits,
            processing_time_ms: elapsed_ms,
            real_time_factor: (elapsed_ms / 1000.0) / dur.max(1e-6),
        }
    }
}

fn build_engine(cfg: MisoffConfig, opts: &ProcessOptions) -> Result<MisoffEngine, AudioError> {
    if let Some(ref mp) = opts.model_path {
        let bytes = std::fs::read(mp)?;
        MisoffEngine::with_neural_bytes(cfg, &bytes, opts.model_blend).ok_or_else(|| {
            AudioError::Stream(format!(
                "Archivo de modelo MISOFFN2 inválido: {}",
                mp.display()
            ))
        })
    } else {
        Ok(MisoffEngine::new(cfg))
    }
}

fn process_wav_native(
    input: &Path,
    output: &Path,
    opts: &ProcessOptions,
) -> Result<ProcessReport, AudioError> {
    let t0 = Instant::now();
    let mut reader = WavReader::open(input)?;
    let spec = reader.spec();
    let sr = spec.sample_rate;
    let ch = (spec.channels as usize).clamp(1, 2);

    let all_samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample.saturating_sub(1).min(31))) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32) / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    let start_frame = opts
        .start_sec
        .map(|s| ((s.max(0.0) * sr as f64) as usize) * ch)
        .unwrap_or(0)
        .min(all_samples.len());
    let end_frame = opts
        .duration_sec
        .map(|d| start_frame + ((d.max(0.0) * sr as f64) as usize) * ch)
        .unwrap_or(all_samples.len())
        .min(all_samples.len());

    let mut samples = if spec.channels as usize > 2 {
        // Down-select first 2 channels cleanly if multichannel WAV
        let orig_ch = spec.channels as usize;
        let mut s2 = Vec::with_capacity((end_frame - start_frame) / orig_ch * 2);
        for frame in all_samples[start_frame..end_frame].chunks_exact(orig_ch) {
            s2.push(frame[0]);
            s2.push(frame[1]);
        }
        s2
    } else {
        all_samples[start_frame..end_frame].to_vec()
    };

    let mut cfg = opts.config.sanitized();
    cfg.sample_rate = sr;
    cfg.channels = ch;
    let mut engine = build_engine(cfg, opts)?;
    let mut stats = StatsAccumulator::new();

    let hop_samples = HOP_SIZE * ch;
    for chunk in samples.chunks_mut(hop_samples) {
        engine.process_interleaved(chunk);
        stats.record_hop(&engine, chunk);
    }

    let out_spec = WavSpec {
        channels: ch as u16,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(output, out_spec)?;
    for s in &samples {
        writer.write_sample(*s)?;
    }
    writer.finalize()?;

    let total_frames = (samples.len() / ch) as u64;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(stats.build_report(input, output, sr, ch, total_frames, cfg, elapsed_ms))
}

fn process_via_ffmpeg(
    input: &Path,
    output: &Path,
    opts: &ProcessOptions,
) -> Result<ProcessReport, AudioError> {
    let t0 = Instant::now();
    let sr = 48_000u32;
    let ch = 2usize;

    let mut dec_cmd = Command::new("ffmpeg");
    dec_cmd.args(["-v", "error"]);
    if let Some(ss) = opts.start_sec {
        if ss > 0.0 {
            dec_cmd.args(["-ss", &format!("{ss:.3}")]);
        }
    }
    if let Some(dur) = opts.duration_sec {
        if dur > 0.0 {
            dec_cmd.args(["-t", &format!("{dur:.3}")]);
        }
    }
    dec_cmd
        .arg("-i")
        .arg(input)
        .args([
            "-vn", "-sn", "-dn", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut decoder = dec_cmd.spawn().map_err(|e| {
        AudioError::Ffmpeg(format!("No se pudo ejecutar ffmpeg para decodificar: {e}"))
    })?;

    let mut enc_cmd = Command::new("ffmpeg");
    enc_cmd.args(["-y", "-v", "error"]);
    let audio_only = is_audio_only_output(output);
    if !audio_only {
        if let Some(ss) = opts.start_sec {
            if ss > 0.0 {
                enc_cmd.args(["-ss", &format!("{ss:.3}")]);
            }
        }
        if let Some(dur) = opts.duration_sec {
            if dur > 0.0 {
                enc_cmd.args(["-t", &format!("{dur:.3}")]);
            }
        }
        enc_cmd.arg("-i").arg(input);
    }
    enc_cmd.args(["-f", "f32le", "-ar", "48000", "-ac", "2", "-i", "pipe:0"]);
    if !audio_only {
        enc_cmd.args([
            "-map",
            "0:v?",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
        ]);
    }
    enc_cmd
        .arg(output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut encoder = enc_cmd.spawn().map_err(|e| {
        let _ = decoder.kill();
        AudioError::Ffmpeg(format!("No se pudo ejecutar ffmpeg para codificar: {e}"))
    })?;

    let mut dec_stdout = decoder
        .stdout
        .take()
        .ok_or_else(|| AudioError::Ffmpeg("Missing decoder stdout".into()))?;
    let dec_stderr = decoder.stderr.take();
    let mut enc_stdin = encoder
        .stdin
        .take()
        .ok_or_else(|| AudioError::Ffmpeg("Missing encoder stdin".into()))?;
    let enc_stderr = encoder.stderr.take();

    // Drain stderrs asynchronously to prevent pipe buffer stalls
    let dec_err_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut s) = dec_stderr {
            let _ = s.read_to_string(&mut buf);
        }
        buf
    });
    let enc_err_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut s) = enc_stderr {
            let _ = s.read_to_string(&mut buf);
        }
        buf
    });

    let mut cfg = opts.config.sanitized();
    cfg.sample_rate = sr;
    cfg.channels = ch;
    let mut engine = build_engine(cfg, opts)?;
    let mut stats = StatsAccumulator::new();

    const HOP_SAMPLES: usize = HOP_SIZE * 2;
    const HOP_BYTES: usize = HOP_SAMPLES * 4;
    let mut byte_buf = vec![0u8; HOP_BYTES];
    let mut f32_buf = vec![0.0f32; HOP_SAMPLES];
    let mut total_frames = 0u64;

    loop {
        let mut filled = 0usize;
        while filled < HOP_BYTES {
            let n = dec_stdout.read(&mut byte_buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        let valid_samples = filled / 4;
        if valid_samples == 0 {
            break;
        }
        for i in 0..valid_samples {
            let off = i * 4;
            f32_buf[i] = f32::from_le_bytes([
                byte_buf[off],
                byte_buf[off + 1],
                byte_buf[off + 2],
                byte_buf[off + 3],
            ]);
        }

        engine.process_interleaved(&mut f32_buf[..valid_samples]);
        stats.record_hop(&engine, &f32_buf[..valid_samples]);
        total_frames += (valid_samples / ch) as u64;

        for i in 0..valid_samples {
            let off = i * 4;
            byte_buf[off..off + 4].copy_from_slice(&f32_buf[i].to_le_bytes());
        }
        enc_stdin.write_all(&byte_buf[..valid_samples * 4])?;
    }

    drop(enc_stdin);
    let dec_status = decoder.wait()?;
    let enc_status = encoder.wait()?;
    let dec_err_msg = dec_err_handle.join().unwrap_or_default();
    let enc_err_msg = enc_err_handle.join().unwrap_or_default();

    if !dec_status.success() {
        return Err(AudioError::Ffmpeg(format!(
            "ffmpeg decoder error: {}",
            dec_err_msg.trim()
        )));
    }
    if !enc_status.success() {
        return Err(AudioError::Ffmpeg(format!(
            "ffmpeg encoder error: {}",
            enc_err_msg.trim()
        )));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(stats.build_report(input, output, sr, ch, total_frames, cfg, elapsed_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use misoff_core::synth_bench::{gen_chewing_crunch_triggers, gen_clean_female_voice};
    use misoff_core::TriggerProfileId;

    #[test]
    fn test_native_wav_processing_roundtrip() {
        let dir = std::env::temp_dir();
        let in_path = dir.join("misoff_test_in.wav");
        let out_path = dir.join("misoff_test_out.wav");

        let sr = 48_000u32;
        let voice = gen_clean_female_voice(sr, 1.0);
        let crunch = gen_chewing_crunch_triggers(sr, 1.0);

        let spec = WavSpec {
            channels: 2,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        {
            let mut w = WavWriter::create(&in_path, spec).unwrap();
            for (v, c) in voice.iter().zip(crunch.iter()) {
                let s = ((v + c) * 0.6).clamp(-0.95, 0.95);
                let i16_s = (s * 32767.0) as i16;
                w.write_sample(i16_s).unwrap();
                w.write_sample(i16_s).unwrap();
            }
            w.finalize().unwrap();
        }

        let opts = ProcessOptions {
            config: MisoffConfig {
                profile: TriggerProfileId::EatingMouth,
                intensity: 0.85,
                safety_ceiling_db: -1.0,
                ..MisoffConfig::default()
            },
            start_sec: None,
            duration_sec: None,
            model_path: None,
            model_blend: 0.5,
        };

        let rep = process_media_file(&in_path, &out_path, &opts).unwrap();
        assert!(rep.peak_output_dbfs <= -0.95);
        assert!(rep.true_peak_output_dbfs <= -0.95);
        assert!(rep.avg_trigger_attenuation_db > 0.5);
        assert!(rep.speech_frames_pct > 10.0);

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }
}
