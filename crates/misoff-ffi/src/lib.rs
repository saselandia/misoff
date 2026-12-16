use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use misoff_core::profile::MisoffConfig;
use misoff_core::{MisoffEngine, TriggerProfileId};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MisoffTelemetryC {
    pub trigger_activity: f32,
    pub attenuation_db: f32,
    pub speech_protection: f32,
    pub algorithmic_latency_ms: f32,
    pub peak_out_dbfs: f32,
    pub safety_limiting: u8,
    pub feedback_guard_active: u8,
}

pub struct MisoffHandle {
    engine: MisoffEngine,
    channels: usize,
}

#[no_mangle]
pub extern "C" fn misoff_create(
    sample_rate: u32,
    channels: u32,
    profile_id: u32,
) -> *mut MisoffHandle {
    let res = catch_unwind(|| {
        let ch = (channels as usize).clamp(1, 2);
        let cfg = MisoffConfig {
            sample_rate,
            channels: ch,
            profile: TriggerProfileId::from_u8(profile_id as u8),
            ..MisoffConfig::default()
        };
        let engine = MisoffEngine::new(cfg);
        Box::into_raw(Box::new(MisoffHandle {
            engine,
            channels: ch,
        }))
    });
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn misoff_destroy(handle: *mut MisoffHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(handle) });
    }));
}

#[no_mangle]
pub unsafe extern "C" fn misoff_set_profile(handle: *mut MisoffHandle, profile_id: u32) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let mut cfg = h.engine.config();
    cfg.profile = TriggerProfileId::from_u8(profile_id as u8);
    h.engine.update_config(cfg);
}

#[no_mangle]
pub unsafe extern "C" fn misoff_set_intensity(handle: *mut MisoffHandle, intensity: f32) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let mut cfg = h.engine.config();
    cfg.intensity = if intensity.is_finite() { intensity } else { cfg.intensity };
    h.engine.update_config(cfg);
}

#[no_mangle]
pub unsafe extern "C" fn misoff_set_naturalness_floor(
    handle: *mut MisoffHandle,
    floor_linear: f32,
) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let mut cfg = h.engine.config();
    cfg.naturalness_floor = if floor_linear.is_finite() {
        floor_linear
    } else {
        cfg.naturalness_floor
    };
    h.engine.update_config(cfg);
}

#[no_mangle]
pub unsafe extern "C" fn misoff_set_safety_ceiling_db(
    handle: *mut MisoffHandle,
    ceiling_db: f32,
) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let mut cfg = h.engine.config();
    cfg.safety_ceiling_db = if ceiling_db.is_finite() {
        ceiling_db
    } else {
        cfg.safety_ceiling_db
    };
    h.engine.update_config(cfg);
}

#[no_mangle]
pub unsafe extern "C" fn misoff_set_anti_feedback(handle: *mut MisoffHandle, enabled: u8) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let mut cfg = h.engine.config();
    cfg.anti_feedback = enabled != 0;
    h.engine.update_config(cfg);
}

#[no_mangle]
pub unsafe extern "C" fn misoff_set_bypass(handle: *mut MisoffHandle, bypass: u8) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let mut cfg = h.engine.config();
    cfg.bypass = bypass != 0;
    h.engine.update_config(cfg);
}

#[no_mangle]
pub unsafe extern "C" fn misoff_process_interleaved(
    handle: *mut MisoffHandle,
    interleaved_samples: *mut f32,
    frame_count: u32,
) -> u32 {
    if handle.is_null() || interleaved_samples.is_null() || frame_count == 0 {
        return 0;
    }
    let h = unsafe { &mut *handle };
    let Some(total_samples) = (frame_count as usize).checked_mul(h.channels) else {
        return 0;
    };
    let buf = unsafe { slice::from_raw_parts_mut(interleaved_samples, total_samples) };
    h.engine.process_interleaved(buf);
    frame_count
}

#[no_mangle]
pub unsafe extern "C" fn misoff_get_telemetry(
    handle: *const MisoffHandle,
    out_telemetry: *mut MisoffTelemetryC,
) {
    if handle.is_null() || out_telemetry.is_null() {
        return;
    }
    let h = unsafe { &*handle };
    let tel = h.engine.telemetry();
    unsafe {
        *out_telemetry = MisoffTelemetryC {
            trigger_activity: tel.trigger_activity,
            attenuation_db: tel.attenuation_db,
            speech_protection: tel.speech_protection,
            algorithmic_latency_ms: tel.algorithmic_latency_ms,
            peak_out_dbfs: tel.peak_out_dbfs,
            safety_limiting: u8::from(tel.safety_limiting),
            feedback_guard_active: u8::from(tel.feedback_guard_active),
        };
    }
}

#[no_mangle]
pub unsafe extern "C" fn misoff_latency_samples(handle: *const MisoffHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    h.engine.algorithmic_latency_samples() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_roundtrip_and_null_safety() {
        unsafe {
            assert!(misoff_process_interleaved(std::ptr::null_mut(), std::ptr::null_mut(), 128) == 0);
            misoff_destroy(std::ptr::null_mut());

            let h = misoff_create(48_000, 2, 0);
            assert!(!h.is_null());
            assert_eq!(misoff_latency_samples(h), 256);

            misoff_set_intensity(h, 0.8);
            misoff_set_naturalness_floor(h, 0.14);
            misoff_set_safety_ceiling_db(h, -1.0);
            misoff_set_anti_feedback(h, 1);

            let mut buf = vec![0.1f32; 512 * 2];
            let processed = misoff_process_interleaved(h, buf.as_mut_ptr(), 512);
            assert_eq!(processed, 512);

            let mut tel = MisoffTelemetryC::default();
            misoff_get_telemetry(h, &mut tel);
            assert!((tel.algorithmic_latency_ms - 5.333_333_5).abs() < 0.05);

            misoff_destroy(h);
        }
    }
}
