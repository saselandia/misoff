use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use misoff_audio::{list_audio_devices, process_media_file, LiveMode, LiveSession, ProcessOptions};
use misoff_core::dataset::extract_supervised_sequence;
use misoff_core::profile::MisoffConfig;
use misoff_core::{run_benchmark_suite_with_model, EngineMode, TriggerProfileId};

#[derive(Parser)]
#[command(
    name = "misoff",
    version,
    about = "Misoff — Alivio selectivo de misofonía con latencia mínima y seguridad auditiva"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    System,
    Mic,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum ProfileArg {
    Eating,
    Asmr,
    VoiceCloseMic,
    Breathing,
    Clicks,
    SubBass,
    Balanced,
}

impl From<ProfileArg> for TriggerProfileId {
    fn from(value: ProfileArg) -> Self {
        match value {
            ProfileArg::Asmr => TriggerProfileId::EatingAsmr,
            ProfileArg::Eating => TriggerProfileId::EatingMouth,
            ProfileArg::VoiceCloseMic => TriggerProfileId::VoiceCloseMic,
            ProfileArg::Breathing => TriggerProfileId::BreathingSniff,
            ProfileArg::Clicks => TriggerProfileId::ClicksTapping,
            ProfileArg::SubBass => TriggerProfileId::SubBassImpact,
            ProfileArg::Balanced => TriggerProfileId::Balanced,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Ejecuta la batería sintética automática (0 exposición humana)
    Bench {
        /// Muestra la salida completa en JSON
        #[arg(long)]
        json: bool,
        /// Archivo opcional de pesos neuronales MISOFFN2 (.misoffnet)
        #[arg(long)]
        model: Option<PathBuf>,
        /// Factor de mezcla neuronal [0.0..1.0]
        #[arg(long, default_value_t = 0.55)]
        model_blend: f32,
    },
    /// Extrae tensores binarios [N, T, 44] y [N, T, 34] bit-exactos para entrenamiento offline
    #[command(hide = true)]
    ExtractFeatures {
        /// Archivo binario f32le con tuplas consecutivas (clean[L], trigger[L], mix[L]) a 48 kHz mono
        stems_bin: PathBuf,
        /// Carpeta de salida donde escribir inputs.f32 y targets.f32
        out_dir: PathBuf,
        /// Número de muestras mono por secuencia (múltiplo de 128)
        #[arg(long)]
        samples_per_seq: usize,
    },
    /// Lista entradas y salidas de audio disponibles
    Devices,
    /// Inicia el filtrado en tiempo real (Ctrl+C restaura todo limpiamente)
    Live {
        #[arg(long, value_enum, default_value_t = ModeArg::System)]
        mode: ModeArg,
        #[arg(long, value_enum, default_value_t = ProfileArg::Eating)]
        profile: ProfileArg,
        #[arg(long, default_value_t = 0.78)]
        intensity: f32,
        #[arg(long, default_value_t = 0.14)]
        floor: f32,
        #[arg(long, default_value_t = -1.0)]
        ceiling: f32,
        /// Micro-velo cálido adaptativo en pausas silenciosas (0.0 = apagado, 1.0 = -42 dBFS máx.)
        #[arg(long, default_value_t = 0.0)]
        velvet: f32,
        #[arg(long)]
        input: Option<String>,
        #[arg(long)]
        output: Option<String>,
    },
    /// Procesa un vídeo o audio offline y genera un informe objetivo de seguridad
    Process {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = ProfileArg::Eating)]
        profile: ProfileArg,
        #[arg(long, default_value_t = 0.78)]
        intensity: f32,
        #[arg(long, default_value_t = 0.14)]
        floor: f32,
        #[arg(long, default_value_t = -1.0)]
        ceiling: f32,
        #[arg(long, default_value_t = 0.0)]
        velvet: f32,
        #[arg(long)]
        start: Option<f64>,
        #[arg(long)]
        duration: Option<f64>,
        /// Archivo opcional de pesos neuronales MISOFFN2 (.misoffnet)
        #[arg(long)]
        model: Option<PathBuf>,
        /// Factor de mezcla neuronal [0.0..1.0]
        #[arg(long, default_value_t = 0.5)]
        model_blend: f32,
        #[arg(long)]
        report: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Bench {
            json,
            model,
            model_blend,
        } => cmd_bench(json, model, model_blend),
        Commands::ExtractFeatures {
            stems_bin,
            out_dir,
            samples_per_seq,
        } => cmd_extract_features(stems_bin, out_dir, samples_per_seq),
        Commands::Devices => cmd_devices(),
        Commands::Live {
            mode,
            profile,
            intensity,
            floor,
            ceiling,
            velvet,
            input,
            output,
        } => cmd_live(
            mode, profile, intensity, floor, ceiling, velvet, input, output,
        ),
        Commands::Process {
            input,
            output,
            profile,
            intensity,
            floor,
            ceiling,
            velvet,
            start,
            duration,
            model,
            model_blend,
            report,
        } => cmd_process(
            input,
            output,
            profile,
            intensity,
            floor,
            ceiling,
            velvet,
            start,
            duration,
            model,
            model_blend,
            report,
        ),
    }
}

fn cmd_bench(json: bool, model_path: Option<PathBuf>, model_blend: f32) -> ExitCode {
    let model_bytes = match model_path {
        Some(ref p) => match std::fs::read(p) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Error leyendo modelo {}: {e}", p.display());
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let report = run_benchmark_suite_with_model(model_bytes.as_deref(), model_blend);
    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("Error serializando JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "=== Misoff Benchmark Sintético ({} Hz, WOLA asimétrica 512/128, 32 ERB, latencia: {:.2} ms) ===",
            report.sample_rate, report.algorithmic_latency_ms
        );
        println!(
            "Audio procesado: {:.1} s en {:.2} ms | RTF: {:.5} ({:.2}% de 1 núcleo)\n",
            report.total_audio_sec,
            report.total_process_ms,
            report.real_time_factor,
            report.estimated_single_core_pct
        );
        println!(
            "{:<31} {:>8} {:>10} {:>10} {:>9} {:>6}",
            "Escenario", "RMS ΔdB", "Alivio", "TruePeak", "Prot.Voz", "Estado"
        );
        println!("{}", "-".repeat(82));
        for s in &report.scenarios {
            println!(
                "{:<31} {:>+7.2} {:>8.2} dB {:>9.2} {:>8.0}% {:>6}",
                s.name,
                s.rms_delta_db,
                s.hf_attenuation_db,
                s.true_peak_out_dbfs,
                s.avg_speech_protection * 100.0,
                if s.passed { "OK" } else { "FALLO" }
            );
        }
        println!(
            "\nResultado global: {}",
            if report.all_passed {
                "APROBADO (voz, risas agudas 70-800 Hz, alivio sin muteo, True-Peak 4x y anti-shock cumplidos)"
            } else {
                "FALLO"
            }
        );
    }

    if report.all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_extract_features(stems_bin: PathBuf, out_dir: PathBuf, samples_per_seq: usize) -> ExitCode {
    use std::io::{BufReader, BufWriter, Read, Write};

    if samples_per_seq == 0 || samples_per_seq % 128 != 0 {
        eprintln!("samples_per_seq debe ser múltiplo de 128");
        return ExitCode::FAILURE;
    }
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!("Error creando {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }
    let file = match std::fs::File::open(&stems_bin) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Error abriendo {}: {e}", stems_bin.display());
            return ExitCode::FAILURE;
        }
    };
    let mut reader = BufReader::new(file);
    let mut in_writer = match std::fs::File::create(out_dir.join("inputs.f32")) {
        Ok(f) => BufWriter::new(f),
        Err(e) => {
            eprintln!("Error creando inputs.f32: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut tgt_writer = match std::fs::File::create(out_dir.join("targets.f32")) {
        Ok(f) => BufWriter::new(f),
        Err(e) => {
            eprintln!("Error creando targets.f32: {e}");
            return ExitCode::FAILURE;
        }
    };

    let bytes_per_seq = samples_per_seq * 3 * 4;
    let mut raw = vec![0u8; bytes_per_seq];
    let mut clean = vec![0.0f32; samples_per_seq];
    let mut trig = vec![0.0f32; samples_per_seq];
    let mut mix = vec![0.0f32; samples_per_seq];
    let mut seq_count = 0usize;
    let mut hops_per_seq = 0usize;

    loop {
        match reader.read_exact(&mut raw) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => {
                eprintln!("Error leyendo stems: {e}");
                return ExitCode::FAILURE;
            }
        }
        for i in 0..samples_per_seq {
            let o1 = i * 4;
            let o2 = (samples_per_seq + i) * 4;
            let o3 = (2 * samples_per_seq + i) * 4;
            clean[i] = f32::from_le_bytes([raw[o1], raw[o1 + 1], raw[o1 + 2], raw[o1 + 3]]);
            trig[i] = f32::from_le_bytes([raw[o2], raw[o2 + 1], raw[o2 + 2], raw[o2 + 3]]);
            mix[i] = f32::from_le_bytes([raw[o3], raw[o3 + 1], raw[o3 + 2], raw[o3 + 3]]);
        }
        let (inputs, targets, hops) = extract_supervised_sequence(48_000, &clean, &trig, &mix);
        hops_per_seq = hops;
        for &v in &inputs {
            if let Err(e) = in_writer.write_all(&v.to_le_bytes()) {
                eprintln!("Error escribiendo inputs.f32: {e}");
                return ExitCode::FAILURE;
            }
        }
        for &v in &targets {
            if let Err(e) = tgt_writer.write_all(&v.to_le_bytes()) {
                eprintln!("Error escribiendo targets.f32: {e}");
                return ExitCode::FAILURE;
            }
        }
        seq_count += 1;
    }

    let _ = in_writer.flush();
    let _ = tgt_writer.flush();
    println!(
        "Extracted {seq_count} sequences x {hops_per_seq} hops -> {}",
        out_dir.display()
    );
    ExitCode::SUCCESS
}

fn cmd_devices() -> ExitCode {
    let devs = list_audio_devices();
    println!("=== Entradas disponibles ===");
    if devs.inputs.is_empty() {
        println!("  (ninguna encontrada)");
    } else {
        for d in &devs.inputs {
            println!(
                "  {} {}{}",
                if d.is_default { "*" } else { " " },
                d.name,
                if d.is_default { " (por defecto)" } else { "" }
            );
        }
    }
    println!("\n=== Salidas disponibles ===");
    if devs.outputs.is_empty() {
        println!("  (ninguna encontrada)");
    } else {
        for d in &devs.outputs {
            println!(
                "  {} {}{}",
                if d.is_default { "*" } else { " " },
                d.name,
                if d.is_default { " (por defecto)" } else { "" }
            );
        }
    }
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn cmd_live(
    mode: ModeArg,
    profile: ProfileArg,
    intensity: f32,
    floor: f32,
    ceiling: f32,
    velvet: f32,
    input: Option<String>,
    output: Option<String>,
) -> ExitCode {
    let live_mode = match mode {
        ModeArg::System => LiveMode::SystemAudio,
        ModeArg::Mic => LiveMode::MicTransparency,
    };
    let profile_id: TriggerProfileId = profile.into();
    let cfg = MisoffConfig {
        profile: profile_id,
        intensity,
        naturalness_floor: floor,
        safety_ceiling_db: ceiling,
        comfort_velvet_level: velvet,
        anti_feedback: live_mode == LiveMode::MicTransparency,
        ..MisoffConfig::default()
    };

    let mut session = match LiveSession::start(live_mode, input, output, cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error iniciando sesión en vivo: {e}");
            return ExitCode::FAILURE;
        }
    };

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    if let Err(e) = ctrlc::set_handler(move || {
        stop_clone.store(true, Ordering::SeqCst);
    }) {
        eprintln!("Aviso: no se pudo registrar Ctrl+C ({e})");
    }

    println!(
        "Misoff en vivo activo | Modo: {} | Perfil: {} | Intensidad: {:.0}% | Techo True-Peak: {:.1} dBFS",
        if live_mode == LiveMode::SystemAudio {
            "Audio del Sistema"
        } else {
            "Micrófono -> Auriculares (Anti-acople ON)"
        },
        profile_id.label_es(),
        cfg.sanitized().intensity * 100.0,
        cfg.sanitized().safety_ceiling_db
    );
    println!("Pulsa Ctrl+C para detener y restaurar el audio del sistema de forma segura.");

    while !stop_flag.load(Ordering::SeqCst) && session.is_running() {
        std::thread::sleep(Duration::from_millis(500));
        let (tel, sys_lat) = session.telemetry();
        println!(
            "  Alivio: {:>4.1} dB | Prot. Voz: {:>3.0}% | Lat. DSP/Sist: {:.2}/{:.1} ms | Hop: {:>4.0} µs | TP: {:>5.1} dBFS | Est: {:>4.1} dBA{}{}",
            tel.attenuation_db,
            tel.speech_protection * 100.0,
            tel.algorithmic_latency_ms,
            sys_lat,
            tel.last_hop_us,
            tel.true_peak_out_dbfs,
            tel.est_output_dba,
            if tel.shock_guard_active { " [ANTI-SHOCK]" } else { "" },
            if tel.feedback_guard_active {
                " [ANTI-ACOPLE]"
            } else {
                ""
            }
        );
    }

    if let Some(err) = session.last_error() {
        eprintln!("Sesión finalizada con error: {err}");
        session.stop();
        return ExitCode::FAILURE;
    }

    println!("\nDeteniendo Misoff y restaurando salida original...");
    session.stop();
    println!("Listo.");
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn cmd_process(
    input: PathBuf,
    output: PathBuf,
    profile: ProfileArg,
    intensity: f32,
    floor: f32,
    ceiling: f32,
    velvet: f32,
    start: Option<f64>,
    duration: Option<f64>,
    model: Option<PathBuf>,
    model_blend: f32,
    report_path: Option<PathBuf>,
) -> ExitCode {
    let cfg = MisoffConfig {
        profile: profile.into(),
        intensity,
        naturalness_floor: floor,
        safety_ceiling_db: ceiling,
        comfort_velvet_level: velvet,
        ..MisoffConfig::default()
    };

    let engine = match model {
        Some(ref p) => match std::fs::read(p) {
            Ok(bytes) => EngineMode::Hybrid {
                model_bytes: Some(Arc::from(bytes)),
                blend_alpha: model_blend,
            },
            Err(e) => {
                eprintln!("Error leyendo modelo {}: {e}", p.display());
                return ExitCode::FAILURE;
            }
        },
        None => EngineMode::default(),
    };

    let opts = ProcessOptions {
        config: cfg,
        start_sec: start,
        duration_sec: duration,
        engine,
    };

    match process_media_file(&input, &output, &opts) {
        Ok(rep) => {
            println!("=== Informe de Procesamiento Seguro Misoff ===");
            println!("Entrada:                 {}", rep.input_path);
            println!("Salida aliviada:         {}", rep.output_path);
            println!(
                "Duración:                {:.2} s ({} Hz, {} ch)",
                rep.duration_sec, rep.sample_rate, rep.channels
            );
            println!(
                "Perfil / Intensidad:     {} / {:.0}%",
                rep.profile,
                rep.intensity * 100.0
            );
            println!("Frames con detonantes:   {:.1}%", rep.trigger_frames_pct);
            println!(
                "Alivio medio / máximo:   {:.2} dB / {:.2} dB",
                rep.avg_trigger_attenuation_db, rep.max_trigger_attenuation_db
            );
            println!(
                "Voz/armonía protegida:   {:.1}% de frames",
                rep.speech_frames_pct
            );
            println!(
                "Pico / True-Peak 4x:     {:.2} / {:.2} dBFS (limitador {}, anti-shock {})",
                rep.peak_output_dbfs,
                rep.true_peak_output_dbfs,
                rep.safety_limiter_activations,
                rep.shock_guard_activations
            );
            println!(
                "Velocidad:               {:.1} ms (RTF {:.4})",
                rep.processing_time_ms, rep.real_time_factor
            );
            println!("\nRecordatorio ético: verifica primero estas métricas y empieza cualquier prueba humana por el archivo ya procesado.");

            if let Some(rp) = report_path {
                match serde_json::to_string_pretty(&rep) {
                    Ok(json) => {
                        if let Err(e) = std::fs::write(&rp, json) {
                            eprintln!(
                                "No se pudo guardar el informe JSON en {}: {e}",
                                rp.display()
                            );
                            return ExitCode::FAILURE;
                        }
                        println!("Informe JSON guardado en {}", rp.display());
                    }
                    Err(e) => {
                        eprintln!("Error serializando informe: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Error procesando archivo: {e}");
            ExitCode::FAILURE
        }
    }
}
