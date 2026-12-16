use std::sync::Arc;
use std::thread::JoinHandle;

use misoff_core::erb::HOP_SIZE;
use misoff_core::profile::MisoffConfig;
use misoff_core::{EngineMode, MisoffEngine, TelemetrySnapshot};
use serde::{Deserialize, Serialize};

use crate::control::{SharedControl, SharedTelemetry};
use crate::AudioError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiveMode {
    /// Captures system/browser/media audio via virtual sink (Linux) or loopback input (Windows)
    /// and routes relieved audio to physical speakers/headphones.
    SystemAudio,
    /// Captures microphone audio and sends relieved sound directly to headphones (transparency mode)
    /// with anti-feedback protection enabled.
    MicTransparency,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AudioDevicesList {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
}

pub fn list_audio_devices() -> AudioDevicesList {
    #[cfg(target_os = "linux")]
    {
        crate::linux_pulse::list_linux_devices()
    }
    #[cfg(not(target_os = "linux"))]
    {
        list_cpal_devices()
    }
}

pub struct LiveSession {
    control: Arc<SharedControl>,
    telemetry: Arc<SharedTelemetry>,
    #[cfg(target_os = "linux")]
    virtual_sink: Option<crate::pipewire_sink::PipeWireVirtualSink>,
    #[cfg(not(target_os = "linux"))]
    _cpal_streams: Option<CpalStreamsGuard>,
    worker: Option<JoinHandle<()>>,
    last_error: Arc<std::sync::Mutex<Option<String>>>,
}

impl LiveSession {
    /// Starts a live session with the default hybrid engine (DSP + embedded `MisoffNetV2`).
    pub fn start(
        mode: LiveMode,
        input_device: Option<String>,
        output_device: Option<String>,
        initial_config: MisoffConfig,
    ) -> Result<Self, AudioError> {
        Self::start_with_engine(
            mode,
            input_device,
            output_device,
            initial_config,
            EngineMode::default(),
        )
    }

    /// Starts a live session with an explicit estimator (hybrid, custom weights or DSP-only).
    pub fn start_with_engine(
        mode: LiveMode,
        input_device: Option<String>,
        output_device: Option<String>,
        initial_config: MisoffConfig,
        engine_mode: EngineMode,
    ) -> Result<Self, AudioError> {
        if !engine_mode.is_valid() {
            return Err(AudioError::Stream(
                "Archivo de modelo MisoffNetV2 inválido (cabecera o tamaño)".into(),
            ));
        }
        let mut cfg = initial_config.sanitized();
        cfg.sample_rate = 48_000;
        cfg.channels = 2;
        if mode == LiveMode::MicTransparency {
            cfg.anti_feedback = true;
        }

        let control = Arc::new(SharedControl::new(cfg));
        let telemetry = Arc::new(SharedTelemetry::default());
        let last_error = Arc::new(std::sync::Mutex::new(None));

        #[cfg(target_os = "linux")]
        {
            use crate::linux_pulse::PulseSimpleStream;
            use crate::pipewire_sink::PipeWireVirtualSink;

            let virtual_sink = if mode == LiveMode::SystemAudio {
                Some(PipeWireVirtualSink::create(true)?)
            } else {
                None
            };

            let capture_dev = if let Some(ref sink) = virtual_sink {
                Some(sink.monitor_source_name().to_string())
            } else {
                input_device
            };

            let playback_dev = if let Some(out) = output_device.filter(|s| !s.is_empty()) {
                Some(out)
            } else if let Some(ref sink) = virtual_sink {
                sink.original_default_sink().map(|s| s.to_string())
            } else {
                None
            };

            // Prevent feedback loop against our own virtual sink
            if playback_dev.as_deref() == Some("misoff_filter") {
                return Err(AudioError::Device(
                    "El dispositivo de salida no puede ser el propio sink virtual de Misoff."
                        .into(),
                ));
            }

            let ctrl_thread = Arc::clone(&control);
            let tel_thread = Arc::clone(&telemetry);
            let err_thread = Arc::clone(&last_error);

            let worker = std::thread::Builder::new()
                .name("misoff-audio-rt".into())
                .spawn(move || {
                    let mut engine = MisoffEngine::with_mode(cfg, &engine_mode)
                        .unwrap_or_else(|| MisoffEngine::new_dsp_only(cfg));
                    let rec = PulseSimpleStream::open_record(
                        capture_dev.as_deref(),
                        48_000,
                        2,
                        HOP_SIZE as u32,
                    );
                    let play = PulseSimpleStream::open_playback(
                        playback_dev.as_deref(),
                        48_000,
                        2,
                        HOP_SIZE as u32,
                    );

                    let (mut rec_stream, mut play_stream) = match (rec, play) {
                        (Ok(r), Ok(p)) => (r, p),
                        (Err(e), _) | (_, Err(e)) => {
                            if let Ok(mut g) = err_thread.lock() {
                                *g = Some(e.to_string());
                            }
                            ctrl_thread.stop();
                            return;
                        }
                    };

                    let mut hop_buf = [0.0f32; HOP_SIZE * 2];
                    let mut frame_counter = 0u32;

                    while ctrl_thread.is_running() {
                        if let Err(e) = rec_stream.read_f32(&mut hop_buf) {
                            if ctrl_thread.is_running() {
                                if let Ok(mut g) = err_thread.lock() {
                                    *g = Some(e.to_string());
                                }
                                ctrl_thread.stop();
                            }
                            break;
                        }

                        let next_cfg = ctrl_thread.snapshot_config(48_000, 2);
                        engine.update_config(next_cfg);
                        engine.process_interleaved(&mut hop_buf);

                        if let Err(e) = play_stream.write_f32(&hop_buf) {
                            if ctrl_thread.is_running() {
                                if let Ok(mut g) = err_thread.lock() {
                                    *g = Some(e.to_string());
                                }
                                ctrl_thread.stop();
                            }
                            break;
                        }

                        frame_counter = frame_counter.wrapping_add(1);
                        let sys_lat = if frame_counter % 16 == 0 {
                            rec_stream.latency_ms() + play_stream.latency_ms()
                        } else {
                            let (_, prev) = tel_thread.load();
                            prev
                        };
                        tel_thread.store(engine.telemetry(), sys_lat);
                    }
                    // Streams drop here on the owning audio thread
                })
                .map_err(|e| AudioError::Stream(format!("Failed to spawn audio thread: {e}")))?;

            Ok(Self {
                control,
                telemetry,
                virtual_sink,
                worker: Some(worker),
                last_error,
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            start_cpal_session(
                mode,
                input_device,
                output_device,
                cfg,
                engine_mode,
                control,
                telemetry,
                last_error,
            )
        }
    }

    pub fn control(&self) -> &Arc<SharedControl> {
        &self.control
    }

    pub fn telemetry(&self) -> (TelemetrySnapshot, f32) {
        self.telemetry.load()
    }

    pub fn is_running(&self) -> bool {
        self.control.is_running()
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    pub fn stop(&mut self) {
        self.control.stop();
        #[cfg(target_os = "linux")]
        if let Some(ref mut sink) = self.virtual_sink {
            sink.cleanup();
        }
        #[cfg(not(target_os = "linux"))]
        {
            self._cpal_streams = None;
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(not(target_os = "linux"))]
struct CpalStreamsGuard {
    _in_stream: cpal::Stream,
    _out_stream: cpal::Stream,
}

#[cfg(not(target_os = "linux"))]
fn list_cpal_devices() -> AudioDevicesList {
    use cpal::traits::{DeviceTrait, HostTrait};
    let host = cpal::default_host();
    let def_in = host.default_input_device().and_then(|d| d.name().ok());
    let def_out = host.default_output_device().and_then(|d| d.name().ok());

    let inputs = host
        .input_devices()
        .map(|devs| {
            devs.filter_map(|d| {
                let name = d.name().ok()?;
                Some(AudioDeviceInfo {
                    id: name.clone(),
                    is_default: def_in.as_deref() == Some(name.as_str()),
                    name,
                })
            })
            .collect()
        })
        .unwrap_or_default();

    let outputs = host
        .output_devices()
        .map(|devs| {
            devs.filter_map(|d| {
                let name = d.name().ok()?;
                Some(AudioDeviceInfo {
                    id: name.clone(),
                    is_default: def_out.as_deref() == Some(name.as_str()),
                    name,
                })
            })
            .collect()
        })
        .unwrap_or_default();

    AudioDevicesList { inputs, outputs }
}

#[cfg(not(target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn start_cpal_session(
    _mode: LiveMode,
    input_device: Option<String>,
    output_device: Option<String>,
    cfg: MisoffConfig,
    engine_mode: EngineMode,
    control: Arc<SharedControl>,
    telemetry: Arc<SharedTelemetry>,
    last_error: Arc<std::sync::Mutex<Option<String>>>,
) -> Result<LiveSession, AudioError> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use ringbuf::traits::{Consumer, Producer, Split};
    use ringbuf::HeapRb;

    let host = cpal::default_host();
    let in_dev = match input_device.filter(|s| !s.is_empty()) {
        Some(name) => host
            .input_devices()
            .ok()
            .and_then(|mut it| it.find(|d| d.name().ok().as_deref() == Some(&name)))
            .ok_or_else(|| AudioError::Device(format!("Input device not found: {name}")))?,
        None => host
            .default_input_device()
            .ok_or_else(|| AudioError::Device("No default input device".into()))?,
    };
    let out_dev = match output_device.filter(|s| !s.is_empty()) {
        Some(name) => host
            .output_devices()
            .ok()
            .and_then(|mut it| it.find(|d| d.name().ok().as_deref() == Some(&name)))
            .ok_or_else(|| AudioError::Device(format!("Output device not found: {name}")))?,
        None => host
            .default_output_device()
            .ok_or_else(|| AudioError::Device("No default output device".into()))?,
    };

    let stream_cfg = cpal::StreamConfig {
        channels: 2,
        sample_rate: cpal::SampleRate(48_000),
        buffer_size: cpal::BufferSize::Fixed(HOP_SIZE as u32),
    };

    let rb = HeapRb::<f32>::new(HOP_SIZE * 2 * 16);
    let (mut prod, mut cons) = rb.split();
    let mut engine = MisoffEngine::with_mode(cfg, &engine_mode)
        .unwrap_or_else(|| MisoffEngine::new_dsp_only(cfg));
    let ctrl_in = Arc::clone(&control);
    let ctrl_out = Arc::clone(&control);
    let tel_out = Arc::clone(&telemetry);

    let in_stream = in_dev
        .build_input_stream(
            &stream_cfg,
            move |data: &[f32], _| {
                if !ctrl_in.is_running() {
                    return;
                }
                let _ = prod.push_slice(data);
            },
            |err| eprintln!("misoff input error: {err}"),
            None,
        )
        .map_err(|e| AudioError::Stream(e.to_string()))?;

    let out_stream = out_dev
        .build_output_stream(
            &stream_cfg,
            move |data: &mut [f32], _| {
                if !ctrl_out.is_running() {
                    data.fill(0.0);
                    return;
                }
                let read = cons.pop_slice(data);
                if read < data.len() {
                    data[read..].fill(0.0);
                }
                let next_cfg = ctrl_out.snapshot_config(48_000, 2);
                engine.update_config(next_cfg);
                engine.process_interleaved(data);
                tel_out.store(engine.telemetry(), engine.algorithmic_latency_ms());
            },
            |err| eprintln!("misoff output error: {err}"),
            None,
        )
        .map_err(|e| AudioError::Stream(e.to_string()))?;

    in_stream
        .play()
        .map_err(|e| AudioError::Stream(e.to_string()))?;
    out_stream
        .play()
        .map_err(|e| AudioError::Stream(e.to_string()))?;

    Ok(LiveSession {
        control,
        telemetry,
        _cpal_streams: Some(CpalStreamsGuard {
            _in_stream: in_stream,
            _out_stream: out_stream,
        }),
        worker: None,
        last_error,
    })
}
