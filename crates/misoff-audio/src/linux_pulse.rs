#![allow(non_camel_case_types)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::process::Command;
use std::ptr;

use crate::live::{AudioDeviceInfo, AudioDevicesList};
use crate::AudioError;

const PA_SAMPLE_FLOAT32LE: c_int = 5;
const PA_STREAM_PLAYBACK: c_int = 1;
const PA_STREAM_RECORD: c_int = 2;

#[repr(C)]
struct PaSampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
struct PaBufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

#[repr(C)]
struct pa_simple {
    _private: [u8; 0],
}

#[link(name = "pulse-simple")]
#[link(name = "pulse")]
extern "C" {
    fn pa_simple_new(
        server: *const c_char,
        name: *const c_char,
        dir: c_int,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const PaBufferAttr,
        error: *mut c_int,
    ) -> *mut pa_simple;

    fn pa_simple_free(s: *mut pa_simple);
    fn pa_simple_read(
        s: *mut pa_simple,
        data: *mut c_void,
        bytes: usize,
        error: *mut c_int,
    ) -> c_int;
    fn pa_simple_write(
        s: *mut pa_simple,
        data: *const c_void,
        bytes: usize,
        error: *mut c_int,
    ) -> c_int;
    fn pa_simple_get_latency(s: *mut pa_simple, error: *mut c_int) -> u64;
    fn pa_strerror(error: c_int) -> *const c_char;
}

fn pulse_err_msg(err: c_int) -> String {
    unsafe {
        let p = pa_strerror(err);
        if p.is_null() {
            format!("PulseAudio error code {err}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// Synchronous low-latency PulseAudio/PipeWire stream.
/// Must only be used and dropped on the same owning audio thread.
pub struct PulseSimpleStream {
    raw: *mut pa_simple,
}

impl PulseSimpleStream {
    pub fn open_record(
        device: Option<&str>,
        rate: u32,
        channels: u8,
        hop_frames: u32,
    ) -> Result<Self, AudioError> {
        let app = CString::new("Misoff").unwrap();
        let stream = CString::new("Misoff Capture").unwrap();
        let dev_c = match device {
            Some(d) if !d.is_empty() => Some(CString::new(d).map_err(|_| {
                AudioError::Device("Invalid device name containing NUL byte".into())
            })?),
            _ => None,
        };

        let bytes_per_frame = (channels as u32) * 4;
        let fragsize = hop_frames * bytes_per_frame;
        let ss = PaSampleSpec {
            format: PA_SAMPLE_FLOAT32LE,
            rate,
            channels,
        };
        let attr = PaBufferAttr {
            maxlength: fragsize * 4,
            tlength: u32::MAX,
            prebuf: u32::MAX,
            minreq: u32::MAX,
            fragsize,
        };

        let mut err = 0;
        let raw = unsafe {
            pa_simple_new(
                ptr::null(),
                app.as_ptr(),
                PA_STREAM_RECORD,
                dev_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                stream.as_ptr(),
                &ss,
                ptr::null(),
                &attr,
                &mut err,
            )
        };
        if raw.is_null() {
            return Err(AudioError::Stream(format!(
                "Failed to open PipeWire/Pulse record stream: {}",
                pulse_err_msg(err)
            )));
        }
        Ok(Self { raw })
    }

    pub fn open_playback(
        device: Option<&str>,
        rate: u32,
        channels: u8,
        hop_frames: u32,
    ) -> Result<Self, AudioError> {
        let app = CString::new("Misoff").unwrap();
        let stream = CString::new("Misoff Playback").unwrap();
        let dev_c = match device {
            Some(d) if !d.is_empty() => Some(CString::new(d).map_err(|_| {
                AudioError::Device("Invalid device name containing NUL byte".into())
            })?),
            _ => None,
        };

        let bytes_per_frame = (channels as u32) * 4;
        let hop_bytes = hop_frames * bytes_per_frame;
        let ss = PaSampleSpec {
            format: PA_SAMPLE_FLOAT32LE,
            rate,
            channels,
        };
        let attr = PaBufferAttr {
            maxlength: hop_bytes * 6,
            tlength: hop_bytes * 2,
            prebuf: hop_bytes,
            minreq: hop_bytes,
            fragsize: u32::MAX,
        };

        let mut err = 0;
        let raw = unsafe {
            pa_simple_new(
                ptr::null(),
                app.as_ptr(),
                PA_STREAM_PLAYBACK,
                dev_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                stream.as_ptr(),
                &ss,
                ptr::null(),
                &attr,
                &mut err,
            )
        };
        if raw.is_null() {
            return Err(AudioError::Stream(format!(
                "Failed to open PipeWire/Pulse playback stream: {}",
                pulse_err_msg(err)
            )));
        }
        Ok(Self { raw })
    }

    #[inline]
    pub fn read_f32(&mut self, buf: &mut [f32]) -> Result<(), AudioError> {
        let mut err = 0;
        let bytes = std::mem::size_of_val(buf);
        let rc = unsafe { pa_simple_read(self.raw, buf.as_mut_ptr().cast(), bytes, &mut err) };
        if rc < 0 {
            return Err(AudioError::Stream(pulse_err_msg(err)));
        }
        Ok(())
    }

    #[inline]
    pub fn write_f32(&mut self, buf: &[f32]) -> Result<(), AudioError> {
        let mut err = 0;
        let bytes = std::mem::size_of_val(buf);
        let rc = unsafe { pa_simple_write(self.raw, buf.as_ptr().cast(), bytes, &mut err) };
        if rc < 0 {
            return Err(AudioError::Stream(pulse_err_msg(err)));
        }
        Ok(())
    }

    #[inline]
    pub fn latency_ms(&mut self) -> f32 {
        let mut err = 0;
        let usec = unsafe { pa_simple_get_latency(self.raw, &mut err) };
        if err != 0 {
            0.0
        } else {
            usec as f32 / 1000.0
        }
    }
}

impl Drop for PulseSimpleStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                pa_simple_free(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

fn run_pactl(args: &[&str]) -> Option<String> {
    let out = Command::new("pactl").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn list_linux_devices() -> AudioDevicesList {
    let default_sink = run_pactl(&["get-default-sink"])
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let default_source = run_pactl(&["get-default-source"])
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    let mut outputs = Vec::new();
    if let Some(raw) = run_pactl(&["list", "short", "sinks"]) {
        for line in raw.lines() {
            let mut cols = line.split('\t');
            let _idx = cols.next();
            if let Some(name) = cols.next() {
                if name == "misoff_filter" {
                    continue;
                }
                outputs.push(AudioDeviceInfo {
                    id: name.to_string(),
                    name: name.to_string(),
                    is_default: name == default_sink,
                });
            }
        }
    }

    let mut inputs = Vec::new();
    if let Some(raw) = run_pactl(&["list", "short", "sources"]) {
        for line in raw.lines() {
            let mut cols = line.split('\t');
            let _idx = cols.next();
            if let Some(name) = cols.next() {
                if name.starts_with("misoff_filter") {
                    continue;
                }
                inputs.push(AudioDeviceInfo {
                    id: name.to_string(),
                    name: name.to_string(),
                    is_default: name == default_source,
                });
            }
        }
    }

    AudioDevicesList { inputs, outputs }
}
