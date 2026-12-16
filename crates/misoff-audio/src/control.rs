use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};

use misoff_core::profile::MisoffConfig;
use misoff_core::{TelemetrySnapshot, TriggerProfileId};

/// Lock-free parameter bridge shared between UI/CLI and the real-time audio thread.
pub struct SharedControl {
    profile: AtomicU8,
    intensity_bits: AtomicU32,
    floor_bits: AtomicU32,
    ceiling_db_bits: AtomicU32,
    velvet_bits: AtomicU32,
    anti_feedback: AtomicBool,
    bypass: AtomicBool,
    running: AtomicBool,
}

impl SharedControl {
    pub fn new(cfg: MisoffConfig) -> Self {
        let cfg = cfg.sanitized();
        Self {
            profile: AtomicU8::new(cfg.profile as u8),
            intensity_bits: AtomicU32::new(cfg.intensity.to_bits()),
            floor_bits: AtomicU32::new(cfg.naturalness_floor.to_bits()),
            ceiling_db_bits: AtomicU32::new(cfg.safety_ceiling_db.to_bits()),
            velvet_bits: AtomicU32::new(cfg.comfort_velvet_level.to_bits()),
            anti_feedback: AtomicBool::new(cfg.anti_feedback),
            bypass: AtomicBool::new(cfg.bypass),
            running: AtomicBool::new(true),
        }
    }

    pub fn set_profile(&self, profile: TriggerProfileId) {
        self.profile.store(profile as u8, Ordering::Relaxed);
    }

    pub fn set_intensity(&self, intensity: f32) {
        self.intensity_bits
            .store(intensity.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn set_naturalness_floor(&self, floor: f32) {
        self.floor_bits
            .store(floor.clamp(0.05, 0.50).to_bits(), Ordering::Relaxed);
    }

    pub fn set_safety_ceiling_db(&self, ceiling_db: f32) {
        self.ceiling_db_bits
            .store(ceiling_db.clamp(-12.0, -0.3).to_bits(), Ordering::Relaxed);
    }

    pub fn set_comfort_velvet_level(&self, velvet: f32) {
        self.velvet_bits
            .store(velvet.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn set_anti_feedback(&self, enabled: bool) {
        self.anti_feedback.store(enabled, Ordering::Relaxed);
    }

    pub fn set_bypass(&self, bypass: bool) {
        self.bypass.store(bypass, Ordering::Relaxed);
    }

    pub fn is_bypass(&self) -> bool {
        self.bypass.load(Ordering::Relaxed)
    }

    pub fn stop(&self) {
        self.running.store(false, Ordering::Release);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    pub fn snapshot_config(&self, sample_rate: u32, channels: usize) -> MisoffConfig {
        MisoffConfig {
            sample_rate,
            channels,
            profile: TriggerProfileId::from_u8(self.profile.load(Ordering::Relaxed)),
            intensity: f32::from_bits(self.intensity_bits.load(Ordering::Relaxed)),
            naturalness_floor: f32::from_bits(self.floor_bits.load(Ordering::Relaxed)),
            safety_ceiling_db: f32::from_bits(self.ceiling_db_bits.load(Ordering::Relaxed)),
            comfort_velvet_level: f32::from_bits(self.velvet_bits.load(Ordering::Relaxed)),
            anti_feedback: self.anti_feedback.load(Ordering::Relaxed),
            bypass: self.bypass.load(Ordering::Relaxed),
        }
    }
}

/// Lock-free telemetry bridge updated by the real-time audio thread and read by UI/CLI.
pub struct SharedTelemetry {
    trigger_activity_bits: AtomicU32,
    attenuation_db_bits: AtomicU32,
    speech_protection_bits: AtomicU32,
    algorithmic_latency_ms_bits: AtomicU32,
    system_latency_ms_bits: AtomicU32,
    last_hop_us_bits: AtomicU32,
    peak_out_dbfs_bits: AtomicU32,
    true_peak_out_dbfs_bits: AtomicU32,
    est_output_dba_bits: AtomicU32,
    dose_pct_bits: AtomicU32,
    safety_limiting: AtomicBool,
    shock_guard_active: AtomicBool,
    feedback_guard_active: AtomicBool,
}

impl Default for SharedTelemetry {
    fn default() -> Self {
        Self {
            trigger_activity_bits: AtomicU32::new(0.0f32.to_bits()),
            attenuation_db_bits: AtomicU32::new(0.0f32.to_bits()),
            speech_protection_bits: AtomicU32::new(0.0f32.to_bits()),
            algorithmic_latency_ms_bits: AtomicU32::new(5.333f32.to_bits()),
            system_latency_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            last_hop_us_bits: AtomicU32::new(0.0f32.to_bits()),
            peak_out_dbfs_bits: AtomicU32::new((-100.0f32).to_bits()),
            true_peak_out_dbfs_bits: AtomicU32::new((-100.0f32).to_bits()),
            est_output_dba_bits: AtomicU32::new(30.0f32.to_bits()),
            dose_pct_bits: AtomicU32::new(0.0f32.to_bits()),
            safety_limiting: AtomicBool::new(false),
            shock_guard_active: AtomicBool::new(false),
            feedback_guard_active: AtomicBool::new(false),
        }
    }
}

impl SharedTelemetry {
    pub fn store(&self, snap: TelemetrySnapshot, system_latency_ms: f32) {
        self.trigger_activity_bits
            .store(snap.trigger_activity.to_bits(), Ordering::Relaxed);
        self.attenuation_db_bits
            .store(snap.attenuation_db.to_bits(), Ordering::Relaxed);
        self.speech_protection_bits
            .store(snap.speech_protection.to_bits(), Ordering::Relaxed);
        self.algorithmic_latency_ms_bits
            .store(snap.algorithmic_latency_ms.to_bits(), Ordering::Relaxed);
        self.system_latency_ms_bits
            .store(system_latency_ms.to_bits(), Ordering::Relaxed);
        self.last_hop_us_bits
            .store(snap.last_hop_us.to_bits(), Ordering::Relaxed);
        self.peak_out_dbfs_bits
            .store(snap.peak_out_dbfs.to_bits(), Ordering::Relaxed);
        self.true_peak_out_dbfs_bits
            .store(snap.true_peak_out_dbfs.to_bits(), Ordering::Relaxed);
        self.est_output_dba_bits
            .store(snap.est_output_dba.to_bits(), Ordering::Relaxed);
        self.dose_pct_bits
            .store(snap.dose_pct_weekly_sensitive.to_bits(), Ordering::Relaxed);
        self.safety_limiting
            .store(snap.safety_limiting, Ordering::Relaxed);
        self.shock_guard_active
            .store(snap.shock_guard_active, Ordering::Relaxed);
        self.feedback_guard_active
            .store(snap.feedback_guard_active, Ordering::Relaxed);
    }

    pub fn load(&self) -> (TelemetrySnapshot, f32) {
        let snap = TelemetrySnapshot {
            trigger_activity: f32::from_bits(self.trigger_activity_bits.load(Ordering::Relaxed)),
            attenuation_db: f32::from_bits(self.attenuation_db_bits.load(Ordering::Relaxed)),
            speech_protection: f32::from_bits(self.speech_protection_bits.load(Ordering::Relaxed)),
            algorithmic_latency_ms: f32::from_bits(
                self.algorithmic_latency_ms_bits.load(Ordering::Relaxed),
            ),
            last_hop_us: f32::from_bits(self.last_hop_us_bits.load(Ordering::Relaxed)),
            peak_out_dbfs: f32::from_bits(self.peak_out_dbfs_bits.load(Ordering::Relaxed)),
            true_peak_out_dbfs: f32::from_bits(
                self.true_peak_out_dbfs_bits.load(Ordering::Relaxed),
            ),
            est_output_dba: f32::from_bits(self.est_output_dba_bits.load(Ordering::Relaxed)),
            dose_pct_weekly_sensitive: f32::from_bits(self.dose_pct_bits.load(Ordering::Relaxed)),
            safety_limiting: self.safety_limiting.load(Ordering::Relaxed),
            shock_guard_active: self.shock_guard_active.load(Ordering::Relaxed),
            feedback_guard_active: self.feedback_guard_active.load(Ordering::Relaxed),
        };
        let sys_lat = f32::from_bits(self.system_latency_ms_bits.load(Ordering::Relaxed));
        (snap, sys_lat)
    }
}
