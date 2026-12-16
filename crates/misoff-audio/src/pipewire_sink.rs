use std::process::Command;

use crate::AudioError;

const SINK_NAME: &str = "misoff_filter";

/// Manages a PipeWire/PulseAudio virtual null-sink (`Misoff_Audio_Aliviado`) so browser
/// and media-player audio routes cleanly through Misoff and restores the original default
/// sink automatically on drop.
pub struct PipeWireVirtualSink {
    module_id: Option<String>,
    original_default_sink: Option<String>,
    cleaned: bool,
}

impl PipeWireVirtualSink {
    pub fn create(set_as_default: bool) -> Result<Self, AudioError> {
        cleanup_orphaned_misoff_sinks();

        let original_default_sink = Command::new("pactl")
            .args(["get-default-sink"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty() && s != SINK_NAME);

        let out = Command::new("pactl")
            .args([
                "load-module",
                "module-null-sink",
                &format!("sink_name={SINK_NAME}"),
                "sink_properties=device.description=Misoff_Audio_Aliviado",
                "format=float32le",
                "rate=48000",
                "channels=2",
            ])
            .output()
            .map_err(|e| AudioError::Device(format!("Failed to invoke pactl: {e}")))?;

        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(AudioError::Device(format!(
                "pactl load-module failed: {}",
                err.trim()
            )));
        }

        let module_id = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if set_as_default {
            let _ = Command::new("pactl")
                .args(["set-default-sink", SINK_NAME])
                .output();
        }

        Ok(Self {
            module_id: Some(module_id),
            original_default_sink,
            cleaned: false,
        })
    }

    pub fn monitor_source_name(&self) -> &'static str {
        "misoff_filter.monitor"
    }

    pub fn original_default_sink(&self) -> Option<&str> {
        self.original_default_sink.as_deref()
    }

    pub fn cleanup(&mut self) {
        if self.cleaned {
            return;
        }
        self.cleaned = true;

        if let Some(orig) = &self.original_default_sink {
            let _ = Command::new("pactl")
                .args(["set-default-sink", orig])
                .output();
        }
        if let Some(id) = &self.module_id {
            let _ = Command::new("pactl").args(["unload-module", id]).output();
        }
    }
}

impl Drop for PipeWireVirtualSink {
    fn drop(&mut self) {
        self.cleanup();
    }
}

fn cleanup_orphaned_misoff_sinks() {
    let Ok(out) = Command::new("pactl")
        .args(["list", "short", "modules"])
        .output()
    else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if line.contains("module-null-sink") && line.contains(SINK_NAME) {
            if let Some(id) = line.split('\t').next() {
                let _ = Command::new("pactl").args(["unload-module", id]).output();
            }
        }
    }
}
