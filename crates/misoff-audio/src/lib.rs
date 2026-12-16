pub mod control;
#[cfg(target_os = "linux")]
pub mod linux_pulse;
pub mod live;
pub mod media;
#[cfg(target_os = "linux")]
pub mod pipewire_sink;
pub mod presets;

use thiserror::Error;

pub use live::{list_audio_devices, AudioDeviceInfo, AudioDevicesList, LiveMode, LiveSession};
pub use media::{process_media_file, ProcessOptions, ProcessReport};
pub use presets::{default_presets_path, load_presets, save_preset, PresetStore, UserPreset};

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("Audio device error: {0}")]
    Device(String),
    #[error("Audio stream error: {0}")]
    Stream(String),
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("FFmpeg error: {0}")]
    Ffmpeg(String),
}
