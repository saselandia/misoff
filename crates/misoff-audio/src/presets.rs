use std::path::PathBuf;

use misoff_core::profile::MisoffConfig;
use serde::{Deserialize, Serialize};

use crate::AudioError;

/// Saved user calibration preset persisted in JSON (`~/.config/misoff/presets.json` on Linux,
/// `%APPDATA%\misoff\presets.json` on Windows).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserPreset {
    pub name: String,
    pub config: MisoffConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresetStore {
    pub presets: Vec<UserPreset>,
}

pub fn default_presets_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA").map(|p| PathBuf::from(p).join("misoff").join("presets.json"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            Some(PathBuf::from(xdg).join("misoff").join("presets.json"))
        } else {
            std::env::var_os("HOME").map(|h| {
                PathBuf::from(h)
                    .join(".config")
                    .join("misoff")
                    .join("presets.json")
            })
        }
    }
}

pub fn load_presets() -> PresetStore {
    let Some(path) = default_presets_path() else {
        return PresetStore::default();
    };
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return PresetStore::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_preset(preset: UserPreset) -> Result<PathBuf, AudioError> {
    let path = default_presets_path().ok_or_else(|| {
        AudioError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "No se pudo determinar la carpeta de configuración del usuario",
        ))
    })?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut store = load_presets();
    if let Some(existing) = store
        .presets
        .iter_mut()
        .find(|p| p.name.eq_ignore_ascii_case(&preset.name))
    {
        existing.config = preset.config.sanitized();
    } else {
        store.presets.push(UserPreset {
            name: preset.name,
            config: preset.config.sanitized(),
        });
    }
    let json = serde_json::to_string_pretty(&store).map_err(|e| {
        AudioError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            e.to_string(),
        ))
    })?;
    std::fs::write(&path, json)?;
    Ok(path)
}
