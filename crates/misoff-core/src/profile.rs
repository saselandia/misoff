use serde::{Deserialize, Serialize};

use crate::erb::NUM_ERB_BANDS;

/// Supported misophonia trigger profiles tailored to different listener sensitivities
/// without compromising general clarity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum TriggerProfileId {
    /// Wet mouth sounds, lip smacks, chewing, cutlery, and snack crunches.
    #[default]
    EatingMouth = 0,
    /// Audible breathing, sniffing, throat clearing, and slurping airflow.
    BreathingSniff = 1,
    /// Mouse clicks, mechanical keyboards, pen clicks, and sharp tapping.
    ClicksTapping = 2,
    /// Balanced everyday protection across impulsive, wet, and turbulent triggers.
    Balanced = 3,
}

impl TriggerProfileId {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::EatingMouth,
            1 => Self::BreathingSniff,
            2 => Self::ClicksTapping,
            3 => Self::Balanced,
            _ => Self::Balanced,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "eating" | "eating_mouth" | "mouth" | "boca" | "comida" => Some(Self::EatingMouth),
            "breathing" | "breathing_sniff" | "sniff" | "respiracion" => Some(Self::BreathingSniff),
            "clicks" | "clicks_tapping" | "tapping" | "clics" => Some(Self::ClicksTapping),
            "balanced" | "universal" | "equilibrado" => Some(Self::Balanced),
            _ => None,
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::EatingMouth => "Boca y Masticación",
            Self::BreathingSniff => "Respiración y Sorbos",
            Self::ClicksTapping => "Clics y Tecleo",
            Self::Balanced => "Universal Equilibrado",
        }
    }

    pub fn description_es(self) -> &'static str {
        match self {
            Self::EatingMouth => {
                "Suaviza chasquidos húmedos, labios, masticación y crujidos manteniendo voces y risas."
            }
            Self::BreathingSniff => {
                "Atenúa turbulencia nasal, sorbos y respiración audible sin apagar el habla."
            }
            Self::ClicksTapping => {
                "Redondea micro-impulsos secos de ratón, teclado o golpes repetitivos."
            }
            Self::Balanced => {
                "Protección general suave y poco intrusiva para el día a día."
            }
        }
    }

    pub const ALL: [Self; 4] = [
        Self::EatingMouth,
        Self::BreathingSniff,
        Self::ClicksTapping,
        Self::Balanced,
    ];
}

/// Feature weighting and ERB sensitivity curve for a given trigger profile.
#[derive(Debug, Clone)]
pub struct TriggerProfile {
    pub id: TriggerProfileId,
    pub impulse_weight: f32,
    pub hf_flux_weight: f32,
    pub wet_flatness_weight: f32,
    pub roughness_weight: f32,
    pub burst_density_weight: f32,
    pub airflow_weight: f32,
    /// Per-ERB-band sensitivity multiplier in [0.0, 1.5].
    pub band_sensitivity: [f32; NUM_ERB_BANDS],
    /// Minimum linear gain allowed per ERB band before applying user's naturalness floor.
    /// Low bands remain near 1.0 to avoid hollowness; critical trigger bands allow deeper relief.
    pub band_min_floor: [f32; NUM_ERB_BANDS],
    /// Attack time constant in milliseconds.
    pub attack_ms: f32,
    /// Release time constant in milliseconds.
    pub release_ms: f32,
    /// Hold time in milliseconds before releasing after a trigger burst.
    pub hold_ms: f32,
    /// How strongly voicing + harmonicity protects speech bands (0.0 .. 1.0).
    pub vocal_protection: f32,
}

impl TriggerProfile {
    /// Builds a profile calibrated for the given ERB center frequencies (Hz).
    pub fn for_id(id: TriggerProfileId, band_centers_hz: &[f32; NUM_ERB_BANDS]) -> Self {
        let mut band_sensitivity = [0.0f32; NUM_ERB_BANDS];
        let mut band_min_floor = [0.85f32; NUM_ERB_BANDS];

        for (b, &fc) in band_centers_hz.iter().enumerate() {
            // Baseline floor: never mute low frequencies; keep mid speech bands respectful;
            // allow deep yet natural attenuation in 1.5 - 12 kHz trigger region.
            band_min_floor[b] = if fc < 350.0 {
                0.85
            } else if fc < 900.0 {
                0.55
            } else if fc < 1600.0 {
                0.32
            } else if fc < 13000.0 {
                0.10
            } else {
                0.18
            };

            band_sensitivity[b] = match id {
                TriggerProfileId::EatingMouth => {
                    if fc < 300.0 {
                        0.08
                    } else if fc < 900.0 {
                        0.28
                    } else if fc < 1800.0 {
                        0.68
                    } else if fc < 10500.0 {
                        1.25
                    } else {
                        0.95
                    }
                }
                TriggerProfileId::BreathingSniff => {
                    if fc < 350.0 {
                        0.10
                    } else if fc < 750.0 {
                        0.55
                    } else if fc < 5500.0 {
                        1.15
                    } else if fc < 10000.0 {
                        0.95
                    } else {
                        0.65
                    }
                }
                TriggerProfileId::ClicksTapping => {
                    if fc < 400.0 {
                        0.08
                    } else if fc < 1400.0 {
                        0.45
                    } else if fc < 12000.0 {
                        1.30
                    } else {
                        1.0
                    }
                }
                TriggerProfileId::Balanced => {
                    if fc < 350.0 {
                        0.08
                    } else if fc < 1000.0 {
                        0.32
                    } else if fc < 10000.0 {
                        1.05
                    } else {
                        0.80
                    }
                }
            };
        }

        match id {
            TriggerProfileId::EatingMouth => Self {
                id,
                impulse_weight: 0.36,
                hf_flux_weight: 0.20,
                wet_flatness_weight: 0.16,
                roughness_weight: 0.22,
                burst_density_weight: 0.14,
                airflow_weight: 0.04,
                band_sensitivity,
                band_min_floor,
                attack_ms: 2.2,
                release_ms: 58.0,
                hold_ms: 14.0,
                vocal_protection: 0.86,
            },
            TriggerProfileId::BreathingSniff => Self {
                id,
                impulse_weight: 0.12,
                hf_flux_weight: 0.18,
                wet_flatness_weight: 0.16,
                roughness_weight: 0.12,
                burst_density_weight: 0.08,
                airflow_weight: 0.44,
                band_sensitivity,
                band_min_floor,
                attack_ms: 6.0,
                release_ms: 95.0,
                hold_ms: 18.0,
                vocal_protection: 0.88,
            },
            TriggerProfileId::ClicksTapping => Self {
                id,
                impulse_weight: 0.50,
                hf_flux_weight: 0.24,
                wet_flatness_weight: 0.10,
                roughness_weight: 0.12,
                burst_density_weight: 0.12,
                airflow_weight: 0.02,
                band_sensitivity,
                band_min_floor,
                attack_ms: 1.5,
                release_ms: 42.0,
                hold_ms: 8.0,
                vocal_protection: 0.84,
            },
            TriggerProfileId::Balanced => Self {
                id,
                impulse_weight: 0.30,
                hf_flux_weight: 0.20,
                wet_flatness_weight: 0.15,
                roughness_weight: 0.18,
                burst_density_weight: 0.12,
                airflow_weight: 0.18,
                band_sensitivity,
                band_min_floor,
                attack_ms: 3.0,
                release_ms: 65.0,
                hold_ms: 12.0,
                vocal_protection: 0.86,
            },
        }
    }
}

/// Runtime configuration for `MisoffEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MisoffConfig {
    /// Sample rate in Hz (default 48000).
    pub sample_rate: u32,
    /// Number of interleaved audio channels (1 or 2).
    pub channels: usize,
    /// Active trigger profile.
    pub profile: TriggerProfileId,
    /// Relief intensity in [0.0, 1.0]. Higher values attenuate triggers more strongly.
    pub intensity: f32,
    /// Minimum linear gain floor in critical bands [0.05, 0.50]. Prevents artificial muting.
    pub naturalness_floor: f32,
    /// Maximum allowed output peak in dBFS [-12.0, -0.3]. Default -1.0 dBFS.
    pub safety_ceiling_db: f32,
    /// Enables narrowband howling/feedback suppression (recommended for mic passthrough).
    pub anti_feedback: bool,
    /// Smoothly bypasses trigger attenuation while keeping the hearing-safety chain active.
    pub bypass: bool,
}

impl Default for MisoffConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
            profile: TriggerProfileId::EatingMouth,
            intensity: 0.78,
            naturalness_floor: 0.14,
            safety_ceiling_db: -1.0,
            anti_feedback: false,
            bypass: false,
        }
    }
}

impl MisoffConfig {
    pub fn sanitized(mut self) -> Self {
        self.sample_rate = self.sample_rate.clamp(16_000, 192_000);
        self.channels = self.channels.clamp(1, 2);
        self.intensity = self.intensity.clamp(0.0, 1.0);
        self.naturalness_floor = self.naturalness_floor.clamp(0.05, 0.50);
        self.safety_ceiling_db = self.safety_ceiling_db.clamp(-12.0, -0.3);
        self
    }
}
