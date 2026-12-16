use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use eframe::egui;
use misoff_audio::{
    list_audio_devices, load_presets, process_media_file, save_preset, AudioDevicesList, LiveMode,
    LiveSession, PresetStore, ProcessOptions, ProcessReport, UserPreset,
};
use misoff_core::profile::MisoffConfig;
use misoff_core::{
    run_benchmark_suite_with_mode, BenchmarkReport, EngineMode, MisoffNetV2, TriggerProfileId,
};

/// Which trigger estimator the user picked for live, offline and benchmark processing.
#[derive(PartialEq, Eq, Clone, Copy)]
enum EngineChoice {
    /// DSP + embedded `MisoffNetV3` weights (default).
    HybridEmbedded,
    /// DSP + alternative `.misoffnet` weights loaded from disk.
    HybridCustom,
    /// Pure psychoacoustic DSP, no neural blending.
    DspOnly,
}

/// Alternative `.misoffnet` weights already validated against the `MISOFFN2` format.
struct CustomModel {
    path: PathBuf,
    bytes: Arc<[u8]>,
}

impl CustomModel {
    fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.display().to_string())
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Tab {
    Live,
    SafeTester,
    Diagnostics,
}

struct MisoffGuiApp {
    tab: Tab,
    // Live audio controls
    mode: LiveMode,
    profile: TriggerProfileId,
    intensity: f32,
    floor_db: f32,
    ceiling_db: f32,
    comfort_velvet: f32,
    anti_feedback: bool,
    bypass: bool,
    devices: AudioDevicesList,
    selected_input_idx: Option<usize>,
    selected_output_idx: Option<usize>,
    session: Option<LiveSession>,
    live_status_err: Option<String>,
    // Detection engine (hybrid / custom weights / DSP-only)
    engine_choice: EngineChoice,
    neural_blend: f32,
    custom_model: Option<CustomModel>,
    engine_msg: Option<(bool, String)>,
    // User presets
    preset_store: PresetStore,
    preset_name_input: String,
    preset_msg: Option<String>,
    // Safe tester state
    media_input: String,
    media_output: String,
    clip_start_str: String,
    clip_dur_str: String,
    media_busy: bool,
    media_rx: Option<Receiver<Result<ProcessReport, String>>>,
    media_report: Option<(ProcessReport, String)>,
    media_error: Option<String>,
    // Diagnostics / benchmark state
    bench_busy: bool,
    bench_rx: Option<Receiver<BenchmarkReport>>,
    bench_report: Option<(BenchmarkReport, String)>,
    // Engine label captured when a background job was launched
    media_engine_label: String,
    bench_engine_label: String,
}

impl MisoffGuiApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_calm_theme(&cc.egui_ctx);
        let devices = list_audio_devices();
        let selected_input_idx = devices.inputs.iter().position(|d| d.is_default);
        let selected_output_idx = devices.outputs.iter().position(|d| d.is_default);
        let preset_store = load_presets();
        Self {
            tab: Tab::Live,
            mode: LiveMode::SystemAudio,
            profile: TriggerProfileId::EatingAsmr,
            intensity: 1.0,
            floor_db: -22.0,
            ceiling_db: -1.0,
            comfort_velvet: 0.0,
            anti_feedback: false,
            bypass: false,
            devices,
            selected_input_idx,
            selected_output_idx,
            session: None,
            live_status_err: None,
            engine_choice: EngineChoice::HybridEmbedded,
            neural_blend: TriggerProfileId::EatingAsmr.recommended_blend(),
            custom_model: None,
            engine_msg: None,
            preset_store,
            preset_name_input: "Mi calibración".to_string(),
            preset_msg: None,
            media_input: String::new(),
            media_output: String::new(),
            clip_start_str: String::new(),
            clip_dur_str: "20".to_string(),
            media_busy: false,
            media_rx: None,
            media_report: None,
            media_error: None,
            bench_busy: false,
            bench_rx: None,
            bench_report: None,
            media_engine_label: String::new(),
            bench_engine_label: String::new(),
        }
    }

    fn engine_mode(&self) -> EngineMode {
        match (self.engine_choice, &self.custom_model) {
            (EngineChoice::DspOnly, _) => EngineMode::DspOnly,
            (EngineChoice::HybridCustom, Some(m)) => EngineMode::Hybrid {
                model_bytes: Some(Arc::clone(&m.bytes)),
                blend_alpha: self.neural_blend,
            },
            _ => EngineMode::Hybrid {
                model_bytes: None,
                blend_alpha: self.neural_blend,
            },
        }
    }

    fn engine_label(&self) -> String {
        match (self.engine_choice, &self.custom_model) {
            (EngineChoice::DspOnly, _) => "Solo DSP".to_string(),
            (EngineChoice::HybridCustom, Some(m)) => format!(
                "Híbrido • {} ({:.0}% neuronal)",
                m.file_name(),
                self.neural_blend * 100.0
            ),
            _ => format!(
                "Híbrido • MisoffNetV3 embebido ({:.0}% neuronal)",
                self.neural_blend * 100.0
            ),
        }
    }

    fn pick_custom_model(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Pesos MISOFFN2 (.misoffnet)", &["misoffnet"])
            .pick_file()
        else {
            return;
        };
        match std::fs::read(&path) {
            Ok(bytes) if MisoffNetV2::from_bytes(&bytes).is_some() => {
                let model = CustomModel {
                    path,
                    bytes: Arc::from(bytes),
                };
                self.engine_msg = Some((false, format!("Modelo «{}» cargado.", model.file_name())));
                self.custom_model = Some(model);
                self.set_engine_choice(EngineChoice::HybridCustom);
            }
            Ok(_) => {
                self.engine_msg = Some((
                    true,
                    format!(
                        "«{}» no es un modelo MISOFFN2 válido (cabecera MISOFFN2 o tamaño incorrecto). Se mantiene el motor actual.",
                        path.display()
                    ),
                ));
            }
            Err(e) => {
                self.engine_msg =
                    Some((true, format!("No se pudo leer «{}»: {e}", path.display())));
            }
        }
    }

    fn set_engine_choice(&mut self, choice: EngineChoice) {
        if choice == EngineChoice::HybridCustom && self.custom_model.is_none() {
            return;
        }
        if self.engine_choice != choice {
            self.engine_choice = choice;
            self.restart_live_if_running();
        }
    }

    /// The estimator is fixed when an engine is built, so a running session is restarted
    /// (same mode, devices and calibration) to apply a new engine choice.
    fn restart_live_if_running(&mut self) {
        if self.session.is_some() {
            self.toggle_live();
            self.toggle_live();
        }
    }

    fn current_config(&self) -> MisoffConfig {
        let floor_linear = 10.0f32.powf(self.floor_db / 20.0).clamp(0.05, 0.50);
        MisoffConfig {
            sample_rate: 48_000,
            channels: 2,
            profile: self.profile,
            intensity: self.intensity,
            naturalness_floor: floor_linear,
            safety_ceiling_db: self.ceiling_db,
            comfort_velvet_level: self.comfort_velvet,
            anti_feedback: self.anti_feedback || self.mode == LiveMode::MicTransparency,
            bypass: self.bypass,
        }
    }

    fn apply_config(&mut self, cfg: MisoffConfig) {
        let c = cfg.sanitized();
        self.profile = c.profile.current();
        self.intensity = c.intensity;
        self.floor_db = (20.0 * c.naturalness_floor.log10()).clamp(-24.0, -8.0);
        self.ceiling_db = c.safety_ceiling_db;
        self.comfort_velvet = c.comfort_velvet_level;
        self.anti_feedback = c.anti_feedback;
        self.push_live_controls();
    }

    fn push_live_controls(&self) {
        if let Some(sess) = &self.session {
            let ctrl = sess.control();
            ctrl.set_profile(self.profile);
            ctrl.set_intensity(self.intensity);
            let floor_linear = 10.0f32.powf(self.floor_db / 20.0).clamp(0.05, 0.50);
            ctrl.set_naturalness_floor(floor_linear);
            ctrl.set_safety_ceiling_db(self.ceiling_db);
            ctrl.set_comfort_velvet_level(self.comfort_velvet);
            ctrl.set_anti_feedback(self.anti_feedback || self.mode == LiveMode::MicTransparency);
            ctrl.set_bypass(self.bypass);
        }
    }

    fn refresh_devices(&mut self) {
        self.devices = list_audio_devices();
        self.selected_input_idx = self.devices.inputs.iter().position(|d| d.is_default);
        self.selected_output_idx = self.devices.outputs.iter().position(|d| d.is_default);
    }

    fn toggle_live(&mut self) {
        if let Some(mut sess) = self.session.take() {
            sess.stop();
            self.live_status_err = None;
            return;
        }
        let in_dev = self
            .selected_input_idx
            .and_then(|i| self.devices.inputs.get(i))
            .map(|d| d.id.clone());
        let out_dev = self
            .selected_output_idx
            .and_then(|i| self.devices.outputs.get(i))
            .map(|d| d.id.clone());
        let cfg = self.current_config();
        match LiveSession::start_with_engine(self.mode, in_dev, out_dev, cfg, self.engine_mode()) {
            Ok(sess) => {
                self.session = Some(sess);
                self.live_status_err = None;
            }
            Err(e) => {
                self.live_status_err = Some(e.to_string());
            }
        }
    }

    fn poll_background_jobs(&mut self) {
        if let Some(rx) = &self.media_rx {
            if let Ok(res) = rx.try_recv() {
                self.media_busy = false;
                self.media_rx = None;
                match res {
                    Ok(rep) => {
                        self.media_report = Some((rep, self.media_engine_label.clone()));
                        self.media_error = None;
                    }
                    Err(e) => {
                        self.media_error = Some(e);
                    }
                }
            }
        }
        if let Some(rx) = &self.bench_rx {
            if let Ok(rep) = rx.try_recv() {
                self.bench_busy = false;
                self.bench_rx = None;
                self.bench_report = Some((rep, self.bench_engine_label.clone()));
            }
        }
        if let Some(sess) = &mut self.session {
            if !sess.is_running() {
                if let Some(err) = sess.last_error() {
                    self.live_status_err = Some(err);
                }
                sess.stop();
                self.session = None;
            }
        }
    }
}

impl eframe::App for MisoffGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_jobs();

        if self.session.is_some() || self.media_busy || self.bench_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        }

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading(
                    egui::RichText::new("Misoff")
                        .size(22.0)
                        .color(egui::Color32::from_rgb(225, 240, 236)),
                );
                ui.label(
                    egui::RichText::new("Alivio selectivo • WOLA 512/128 • 32 ERB")
                        .color(egui::Color32::from_rgb(155, 175, 175)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let badge = format!("True-Peak <= {:.1} dBFS", self.ceiling_db);
                    ui.label(
                        egui::RichText::new(badge)
                            .small()
                            .color(egui::Color32::from_rgb(120, 210, 175)),
                    );
                    let (status_txt, status_col) = match &self.session {
                        Some(_) if self.bypass => {
                            ("En pausa (Bypass)", egui::Color32::from_rgb(225, 190, 110))
                        }
                        Some(_) => ("Protección activa", egui::Color32::from_rgb(110, 220, 175)),
                        None => ("Detenido", egui::Color32::from_rgb(150, 160, 165)),
                    };
                    ui.label(egui::RichText::new(format!("● {status_txt}")).color(status_col));
                });
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Live, "En Vivo");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::SafeTester,
                    "Probador Seguro (Vídeos / Audio)",
                );
                ui.selectable_value(&mut self.tab, Tab::Diagnostics, "Diagnóstico y Salud");
            });
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                Tab::Live => self.ui_live_tab(ui),
                Tab::SafeTester => self.ui_safe_tester_tab(ui),
                Tab::Diagnostics => self.ui_diagnostics_tab(ui),
            });
        });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(mut sess) = self.session.take() {
            sess.stop();
        }
    }
}

impl MisoffGuiApp {
    fn ui_live_tab(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.label(egui::RichText::new("Modo de escucha").strong());
            ui.horizontal(|ui| {
                let running = self.session.is_some();
                ui.add_enabled_ui(!running, |ui| {
                    if ui
                        .selectable_label(
                            self.mode == LiveMode::SystemAudio,
                            "Audio del Sistema (Vídeos / YouTube)",
                        )
                        .clicked()
                    {
                        self.mode = LiveMode::SystemAudio;
                    }
                    if ui
                        .selectable_label(
                            self.mode == LiveMode::MicTransparency,
                            "Micrófono -> Auriculares (Transparencia)",
                        )
                        .clicked()
                    {
                        self.mode = LiveMode::MicTransparency;
                        self.anti_feedback = true;
                    }
                });
            });
            if self.mode == LiveMode::SystemAudio {
                ui.label(
                    egui::RichText::new(
                        "En Linux crea el dispositivo virtual Misoff_Audio_Aliviado en PipeWire y restaura tu salida original al detener.",
                    )
                    .small()
                    .weak(),
                );
            } else {
                ui.label(
                    egui::RichText::new(
                        "Capta el entorno por micrófono y lo devuelve al instante por tus auriculares con guardia anti-acople y anti-shock TTTS.",
                    )
                    .small()
                    .weak(),
                );
            }
        });

        ui.add_space(8.0);
        egui::CollapsingHeader::new("Avanzado")
            .id_salt("advanced_engine")
            .default_open(false)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(
                        "Ajustes técnicos para comparar modelos. Los valores recomendados ya vienen aplicados.",
                    )
                    .small()
                    .weak(),
                );
                self.ui_engine_group(ui);
            });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let active = self.session.is_some();
            let btn_label = if active {
                "Detener alivio"
            } else {
                "Activar alivio en vivo"
            };
            let btn =
                egui::Button::new(egui::RichText::new(btn_label).size(15.0)).fill(if active {
                    egui::Color32::from_rgb(145, 70, 70)
                } else {
                    egui::Color32::from_rgb(45, 125, 105)
                });
            if ui.add_sized([200.0, 36.0], btn).clicked() {
                self.toggle_live();
            }

            if ui
                .add_sized(
                    [190.0, 36.0],
                    egui::Button::new(if self.bypass {
                        "Reanudar filtro (Bypass ON)"
                    } else {
                        "Bypass temporal (A/B)"
                    }),
                )
                .clicked()
            {
                self.bypass = !self.bypass;
                self.push_live_controls();
            }
        });

        if let Some(err) = &self.live_status_err {
            ui.add_space(4.0);
            ui.colored_label(
                egui::Color32::from_rgb(235, 120, 120),
                format!("Aviso: {err}"),
            );
        }

        ui.add_space(10.0);
        ui.group(|ui| {
            ui.label(egui::RichText::new("Perfil de detonantes").strong());
            ui.horizontal_wrapped(|ui| {
                for p in TriggerProfileId::ALL {
                    if ui
                        .selectable_label(self.profile == p, p.label_es())
                        .clicked()
                    {
                        self.profile = p;
                        if let Some((intensity, floor_db, velvet)) = p.recommended_settings() {
                            self.intensity = intensity;
                            self.floor_db = floor_db;
                            self.comfort_velvet = velvet;
                            // Restore the neural blend this profile was tuned with.
                            let blend = p.recommended_blend();
                            if (self.neural_blend - blend).abs() > 1e-3 {
                                self.neural_blend = blend;
                                self.restart_live_if_running();
                            }
                        }
                        self.push_live_controls();
                    }
                }
            });
            ui.label(
                egui::RichText::new(self.profile.description_es())
                    .small()
                    .weak(),
            );
        });

        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(egui::RichText::new("Calibración fina en tiempo real").strong());
            let mut changed = false;

            changed |= ui
                .add(
                    egui::Slider::new(&mut self.intensity, 0.0..=1.0)
                        .text("Intensidad de alivio")
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                )
                .changed();

            changed |= ui
                .add(
                    egui::Slider::new(&mut self.floor_db, -24.0..=-8.0)
                        .text("Naturalidad (nunca mutear)")
                        .custom_formatter(|v, _| format!("{v:.1} dB mín.")),
                )
                .changed();

            changed |= ui
                .add(
                    egui::Slider::new(&mut self.comfort_velvet, 0.0..=1.0)
                        .text("Micro-velo cálido en pausas (opcional)")
                        .custom_formatter(|v, _| {
                            if v < 0.01 {
                                "Apagado".to_string()
                            } else {
                                format!("{:.0}%", v * 100.0)
                            }
                        }),
                )
                .changed();

            changed |= ui
                .add(
                    egui::Slider::new(&mut self.ceiling_db, -12.0..=-0.5)
                        .text("Techo seguro True-Peak 4x")
                        .custom_formatter(|v, _| format!("{v:.1} dBFS")),
                )
                .changed();

            changed |= ui
                .checkbox(
                    &mut self.anti_feedback,
                    "Guardia anti-acople (recomendada con micrófono)",
                )
                .changed();

            if changed {
                self.push_live_controls();
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Preset:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.preset_name_input).desired_width(140.0),
                );
                if ui.button("Guardar").clicked() {
                    let name = self.preset_name_input.trim().to_string();
                    if !name.is_empty() {
                        match save_preset(UserPreset {
                            name,
                            config: self.current_config(),
                        }) {
                            Ok(_) => {
                                self.preset_store = load_presets();
                                self.preset_msg = Some("Preset guardado.".into());
                            }
                            Err(e) => self.preset_msg = Some(format!("Error: {e}")),
                        }
                    }
                }
                let loaded_presets = self.preset_store.presets.clone();
                if !loaded_presets.is_empty() {
                    egui::ComboBox::from_id_salt("load_preset_cb")
                        .selected_text("Cargar preset...")
                        .show_ui(ui, |ui| {
                            for p in &loaded_presets {
                                if ui.selectable_label(false, &p.name).clicked() {
                                    self.preset_name_input = p.name.clone();
                                    self.apply_config(p.config);
                                    self.preset_msg = Some(format!("Cargado «{}»", p.name));
                                }
                            }
                        });
                }
                if let Some(msg) = &self.preset_msg {
                    ui.label(egui::RichText::new(msg).small().weak());
                }
            });
        });

        ui.add_space(8.0);
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Dispositivos de audio").strong());
                if ui.button("Refrescar").clicked() {
                    self.refresh_devices();
                }
            });
            let running = self.session.is_some();
            ui.add_enabled_ui(!running, |ui| {
                if self.mode == LiveMode::MicTransparency {
                    let cur_in = self
                        .selected_input_idx
                        .and_then(|i| self.devices.inputs.get(i))
                        .map(|d| d.name.as_str())
                        .unwrap_or("(Por defecto)");
                    egui::ComboBox::from_label("Micrófono de entrada")
                        .selected_text(cur_in)
                        .show_ui(ui, |ui| {
                            for (idx, dev) in self.devices.inputs.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.selected_input_idx,
                                    Some(idx),
                                    &dev.name,
                                );
                            }
                        });
                }

                let cur_out = self
                    .selected_output_idx
                    .and_then(|i| self.devices.outputs.get(i))
                    .map(|d| d.name.as_str())
                    .unwrap_or("(Por defecto)");
                egui::ComboBox::from_label("Auriculares / Salida")
                    .selected_text(cur_out)
                    .show_ui(ui, |ui| {
                        for (idx, dev) in self.devices.outputs.iter().enumerate() {
                            ui.selectable_value(
                                &mut self.selected_output_idx,
                                Some(idx),
                                &dev.name,
                            );
                        }
                    });
            });
        });

        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(egui::RichText::new("Telemetría en vivo y salud auditiva").strong());
            if let Some(sess) = &self.session {
                let (tel, sys_lat) = sess.telemetry();
                ui.label(format!("Motor activo: {}", self.engine_label()));
                ui.horizontal(|ui| {
                    ui.label("Alivio activo:");
                    ui.add(
                        egui::ProgressBar::new((tel.attenuation_db / 20.0).clamp(0.0, 1.0))
                            .text(format!("{:.1} dB", tel.attenuation_db)),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Voz/Risa protegida:");
                    ui.add(
                        egui::ProgressBar::new(tel.speech_protection.clamp(0.0, 1.0))
                            .text(format!("{:.0}%", tel.speech_protection * 100.0)),
                    );
                });
                ui.label(format!(
                    "Latencia DSP / Sistema: {:.2} ms / {:.1} ms | Hop CPU: {:.0} µs | True-Peak 4x: {:.1} dBFS",
                    tel.algorithmic_latency_ms, sys_lat, tel.last_hop_us, tel.true_peak_out_dbfs
                ));
                ui.label(format!(
                    "Nivel estimado (A): {:.1} dBA | Dosis semanal sensible WHO-ITU H.870: {:.3}%",
                    tel.est_output_dba, tel.dose_pct_weekly_sensitive
                ));
                if tel.safety_limiting || tel.shock_guard_active || tel.feedback_guard_active {
                    ui.colored_label(
                        egui::Color32::from_rgb(130, 215, 175),
                        format!(
                            "Protección activa: {}{}{}",
                            if tel.safety_limiting { "[True-Peak] " } else { "" },
                            if tel.shock_guard_active { "[Anti-Shock TTTS] " } else { "" },
                            if tel.feedback_guard_active { "[Anti-acople]" } else { "" }
                        ),
                    );
                }
            } else {
                ui.label(
                    egui::RichText::new("Pulsa «Activar alivio en vivo» para ver la telemetría.")
                        .weak(),
                );
            }
        });
    }

    fn ui_engine_group(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.label(egui::RichText::new("Motor de detección").strong());
            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_label(
                        self.engine_choice == EngineChoice::HybridEmbedded,
                        "Híbrido (MisoffNetV3 embebido)",
                    )
                    .on_hover_text("DSP psicoacústico + red neuronal causal entrenada (168 KB).")
                    .clicked()
                {
                    self.set_engine_choice(EngineChoice::HybridEmbedded);
                }
                let custom_label = match &self.custom_model {
                    Some(m) => format!("Híbrido ({})", m.file_name()),
                    None => "Híbrido (modelo propio)".to_string(),
                };
                let custom_resp = ui.add_enabled(
                    self.custom_model.is_some(),
                    egui::SelectableLabel::new(
                        self.engine_choice == EngineChoice::HybridCustom,
                        custom_label,
                    ),
                );
                if custom_resp.clicked() {
                    self.set_engine_choice(EngineChoice::HybridCustom);
                }
                if ui
                    .selectable_label(self.engine_choice == EngineChoice::DspOnly, "Solo DSP")
                    .on_hover_text("Sin red neuronal: estimador psicoacústico puro, menor uso de CPU.")
                    .clicked()
                {
                    self.set_engine_choice(EngineChoice::DspOnly);
                }
                if ui.button("Cargar .misoffnet...").clicked() {
                    self.pick_custom_model();
                }
            });

            let recommended_blend = self.profile.recommended_blend();
            ui.add_enabled_ui(self.engine_choice != EngineChoice::DspOnly, |ui| {
                let resp = ui.add(
                    egui::Slider::new(&mut self.neural_blend, 0.0..=1.0)
                        .text(format!(
                            "Mezcla neuronal ({:.0} % recomendado)",
                            recommended_blend * 100.0
                        ))
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                );
                // Applying a blend means rebuilding the engine: only restart when the user lets go.
                if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                    self.restart_live_if_running();
                }
                let is_default = (self.neural_blend - recommended_blend).abs() < 1e-3;
                if ui
                    .add_enabled(!is_default, egui::Button::new(format!("Restablecer {:.0} %", recommended_blend * 100.0)))
                    .clicked()
                {
                    self.neural_blend = recommended_blend;
                    self.restart_live_if_running();
                }
            });

            let hint = if self.session.is_some() {
                "Cambiar de motor reinicia el alivio en vivo unos instantes con la misma calibración."
            } else {
                "Se aplica al alivio en vivo, al Probador Seguro y al benchmark."
            };
            ui.label(egui::RichText::new(hint).small().weak());
            if let Some((is_err, msg)) = &self.engine_msg {
                let col = if *is_err {
                    egui::Color32::from_rgb(235, 120, 120)
                } else {
                    egui::Color32::from_rgb(130, 215, 175)
                };
                ui.colored_label(col, egui::RichText::new(msg).small());
            }
        });
    }

    fn ui_safe_tester_tab(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "Procesa primero un vídeo o audio de prueba (ej. 20 s) y revisa sus métricas objetivas antes de escucharlo.",
            )
            .weak(),
        );
        ui.add_space(6.0);

        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label("Archivo de entrada:");
                ui.text_edit_singleline(&mut self.media_input);
                if ui.button("Elegir...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter(
                            "Vídeo/Audio",
                            &["mp4", "mkv", "webm", "mov", "wav", "mp3", "m4a"],
                        )
                        .pick_file()
                    {
                        self.media_input = p.display().to_string();
                        if self.media_output.is_empty() {
                            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("clip");
                            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("mp4");
                            let out = p.with_file_name(format!("{stem}_aliviado.{ext}"));
                            self.media_output = out.display().to_string();
                        }
                    }
                }
            });

            ui.horizontal(|ui| {
                ui.label("Archivo de salida: ");
                ui.text_edit_singleline(&mut self.media_output);
                if ui.button("Guardar como...").clicked() {
                    if let Some(p) = rfd::FileDialog::new().save_file() {
                        self.media_output = p.display().to_string();
                    }
                }
            });

            ui.horizontal(|ui| {
                ui.label("Recorte opcional — Inicio (s):");
                ui.add(egui::TextEdit::singleline(&mut self.clip_start_str).desired_width(60.0));
                ui.label("Duración (s):");
                ui.add(egui::TextEdit::singleline(&mut self.clip_dur_str).desired_width(60.0));
            });
        });

        ui.add_space(8.0);
        ui.add_enabled_ui(!self.media_busy, |ui| {
            if ui
                .button(if self.media_busy {
                    "Procesando de forma segura..."
                } else {
                    "Procesar de forma segura"
                })
                .clicked()
            {
                let in_p = PathBuf::from(self.media_input.trim());
                let out_p = PathBuf::from(self.media_output.trim());
                let start = self.clip_start_str.trim().parse::<f64>().ok();
                let dur = self.clip_dur_str.trim().parse::<f64>().ok();
                let opts = ProcessOptions {
                    config: self.current_config(),
                    start_sec: start,
                    duration_sec: dur,
                    engine: self.engine_mode(),
                };
                self.media_engine_label = self.engine_label();
                let (tx, rx) = mpsc::channel();
                self.media_rx = Some(rx);
                self.media_busy = true;
                self.media_error = None;
                std::thread::spawn(move || {
                    let res = process_media_file(&in_p, &out_p, &opts).map_err(|e| e.to_string());
                    let _ = tx.send(res);
                });
            }
        });

        if let Some(err) = &self.media_error {
            ui.add_space(6.0);
            ui.colored_label(
                egui::Color32::from_rgb(235, 120, 120),
                format!("Error: {err}"),
            );
        }

        if let Some((rep, engine_label)) = &self.media_report {
            ui.add_space(8.0);
            ui.group(|ui| {
                ui.label(egui::RichText::new("Informe objetivo de verificación").strong());
                ui.label(format!("Motor: {engine_label}"));
                ui.label(format!("Duración procesada: {:.2} s", rep.duration_sec));
                ui.label(format!(
                    "Detonantes detectados: {:.1}% de frames",
                    rep.trigger_frames_pct
                ));
                ui.label(format!(
                    "Alivio medio / máximo: {:.2} dB / {:.2} dB",
                    rep.avg_trigger_attenuation_db, rep.max_trigger_attenuation_db
                ));
                ui.label(format!(
                    "Voz/armonía protegida: {:.1}% de frames",
                    rep.speech_frames_pct
                ));
                ui.label(format!(
                    "Pico / True-Peak 4x: {:.2} / {:.2} dBFS (limitador {}, anti-shock {})",
                    rep.peak_output_dbfs,
                    rep.true_peak_output_dbfs,
                    rep.safety_limiter_activations,
                    rep.shock_guard_activations
                ));
                ui.label(format!(
                    "Tiempo de proceso: {:.0} ms (RTF {:.4})",
                    rep.processing_time_ms, rep.real_time_factor
                ));
                ui.colored_label(
                    egui::Color32::from_rgb(130, 215, 175),
                    "Recomendación ética: empieza cualquier prueba voluntaria escuchando únicamente este archivo ya procesado.",
                );
            });
        }
    }

    fn ui_diagnostics_tab(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.label(egui::RichText::new("Garantías de canal auditivo sano (Nivel Médico)").strong());
            ui.label("• WOLA asimétrica 512/128 (93.75 Hz/bin, 32 bandas ERB, 5.33 ms de latencia algorítmica).");
            ui.label("• Protección vocal ampliada 70–800 Hz + peine armónico (voces graves, femeninas, risas y canto).");
            ui.label("• Pre-detección gratuita intra-hop (2.67 ms) + separación causal Transitorio/Tonal.");
            ui.label("• Limitador True-Peak 4x (ITU-R BS.1770-4) + Anti-Shock TTTS + Dosis WHO-ITU H.870.");
            ui.label("• Piso de naturalidad anti-muteo + Micro-velo cálido adaptativo opcional.");
            ui.label(format!("• Motor seleccionado: {} (se cambia en la pestaña En Vivo).", self.engine_label()));
        });

        ui.add_space(8.0);
        ui.add_enabled_ui(!self.bench_busy, |ui| {
            if ui
                .button(if self.bench_busy {
                    "Ejecutando benchmark sintético..."
                } else {
                    "Ejecutar benchmark sintético (0 exposición humana)"
                })
                .clicked()
            {
                let (tx, rx) = mpsc::channel();
                self.bench_rx = Some(rx);
                self.bench_busy = true;
                self.bench_engine_label = self.engine_label();
                let mode = self.engine_mode();
                std::thread::spawn(move || {
                    let _ = tx.send(run_benchmark_suite_with_mode(&mode));
                });
            }
        });

        if let Some((rep, engine_label)) = &self.bench_report {
            ui.add_space(8.0);
            ui.group(|ui| {
                ui.label(format!("Motor: {engine_label}"));
                ui.label(format!(
                    "Latencia algorítmica: {:.2} ms | RTF: {:.5} ({:.2}% de 1 núcleo) | Global: {}",
                    rep.algorithmic_latency_ms,
                    rep.real_time_factor,
                    rep.estimated_single_core_pct,
                    if rep.all_passed { "APROBADO" } else { "FALLO" }
                ));
                ui.add_space(4.0);
                for s in &rep.scenarios {
                    ui.horizontal(|ui| {
                        let col = if s.passed {
                            egui::Color32::from_rgb(115, 215, 165)
                        } else {
                            egui::Color32::from_rgb(235, 120, 120)
                        };
                        ui.colored_label(col, if s.passed { "[OK]" } else { "[FALLO]" });
                        ui.label(format!(
                            "{}: ΔRMS {:+.2} dB | Alivio {:.2} dB | TP {:.2} dBFS | {}",
                            s.name,
                            s.rms_delta_db,
                            s.hf_attenuation_db,
                            s.true_peak_out_dbfs,
                            s.notes
                        ));
                    });
                }
            });
        }
    }
}

fn configure_calm_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = egui::Color32::from_rgb(20, 24, 27);
    visuals.window_fill = egui::Color32::from_rgb(20, 24, 27);
    visuals.extreme_bg_color = egui::Color32::from_rgb(14, 17, 20);
    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(28, 33, 38);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(36, 44, 49);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(48, 62, 68);
    visuals.selection.bg_fill = egui::Color32::from_rgb(45, 120, 102);
    ctx.set_visuals(visuals);
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Misoff — Alivio Selectivo de Misofonía")
            .with_inner_size([760.0, 720.0])
            .with_min_inner_size([580.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Misoff",
        options,
        Box::new(|cc| Ok(Box::new(MisoffGuiApp::new(cc)))),
    )
}
