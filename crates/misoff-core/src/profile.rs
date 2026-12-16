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
    /// Audible breathing, sniffing, throat clearing, and slurping airflow. Superseded by
    /// `EatingAsmr`, which now softens breathing and sipping as well.
    BreathingSniff = 1,
    /// Mouse clicks, mechanical keyboards, pen clicks, cutlery, and sharp tapping.
    ClicksTapping = 2,
    /// Balanced everyday protection across impulsive, wet, and turbulent triggers.
    Balanced = 3,
    /// Surgical close-mic media mode (YouTube, podcasts, streams, K-pop/mukbangs):
    /// softens pre-speech saliva clicks, swallows, and harsh sibilance while leaving voice/music intact.
    VoiceCloseMic = 4,
    /// Structural low-frequency impacts (footsteps, muffled bass thumping 25 - 145 Hz).
    SubBassImpact = 5,
    /// Sustained close-mic chewing with adaptive midrange relief.
    EatingAsmr = 6,
}

impl TriggerProfileId {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::EatingMouth,
            1 => Self::BreathingSniff,
            2 => Self::ClicksTapping,
            3 => Self::Balanced,
            4 => Self::VoiceCloseMic,
            5 => Self::SubBassImpact,
            6 => Self::EatingAsmr,
            _ => Self::Balanced,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "eating" | "eating_mouth" | "mouth" | "boca" | "comida" => Some(Self::EatingMouth),
            "asmr" | "eating-asmr" | "eating_asmr" => Some(Self::EatingAsmr),
            "breathing" | "breathing_sniff" | "sniff" | "respiracion" => Some(Self::BreathingSniff),
            "clicks" | "clicks_tapping" | "tapping" | "clics" => Some(Self::ClicksTapping),
            "balanced" | "universal" | "equilibrado" => Some(Self::Balanced),
            "voice_close_mic" | "voice-close-mic" | "closemic" | "podcast" | "media" => {
                Some(Self::VoiceCloseMic)
            }
            "sub_bass" | "sub-bass" | "subbass" | "bass" | "pisadas" | "impactos" => {
                Some(Self::SubBassImpact)
            }
            _ => None,
        }
    }

    /// Settings this profile is tuned for: `(intensity, naturalness floor in dB, velvet level)`.
    /// The safety ceiling is never part of a preset.
    pub fn recommended_settings(self) -> Option<(f32, f32, f32)> {
        match self {
            Self::EatingAsmr => Some((1.0, -22.0, 0.0)),
            _ => None,
        }
    }

    /// Neural blend the profile was tuned with. The ASMR profile gains relief on chewing,
    /// breathing and sipping at 75 % with no audible voice cost in listening tests.
    pub fn recommended_blend(self) -> f32 {
        match self {
            Self::EatingAsmr => 0.75,
            _ => crate::DEFAULT_NEURAL_BLEND,
        }
    }

    /// Maps superseded profiles to the one that replaces them in the UI.
    pub fn current(self) -> Self {
        match self {
            Self::EatingMouth | Self::BreathingSniff => Self::EatingAsmr,
            other => other,
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::EatingMouth => "Boca y Masticación",
            Self::EatingAsmr => "Masticación, saliva y respiración",
            Self::BreathingSniff => "Respiración y Sorbos",
            Self::ClicksTapping => "Clics y Tecleo",
            Self::Balanced => "Universal Equilibrado",
            Self::VoiceCloseMic => "Voz Cercana (YouTube/Podcast)",
            Self::SubBassImpact => "Impactos Graves (Pisadas/Bajos)",
        }
    }

    pub fn description_es(self) -> &'static str {
        match self {
            Self::EatingMouth => {
                "Suaviza chasquidos húmedos, labios, masticación y crujidos manteniendo voces y risas."
            }
            Self::EatingAsmr => {
                "Masticación, chasquidos de saliva, sorbos y respiración audible, también en ASMR. Se retira sola ante voz o música."
            }
            Self::BreathingSniff => {
                "Atenúa turbulencia nasal, sorbos, respiración audible y carraspeo sin apagar el habla."
            }
            Self::ClicksTapping => {
                "Redondea micro-impulsos secos de ratón, teclado, cubiertos o golpes repetitivos."
            }
            Self::Balanced => {
                "Protección general suave y poco intrusiva calibrada para uso continuo todo el día."
            }
            Self::VoiceCloseMic => {
                "Modo quirúrgico para micrófono cercano: alivia chasquidos de saliva y tragos entre frases dejando voz y música intactas."
            }
            Self::SubBassImpact => {
                "Suaviza pisadas amortiguadas y golpes repetitivos en sub-graves (25–145 Hz) sin afectar el habla."
            }
        }
    }

    /// Every profile, including the superseded ones still reachable through the CLI,
    /// stored presets and the C ABI. Safety tests iterate over this list.
    pub const EVERY: [Self; 7] = [
        Self::EatingMouth,
        Self::BreathingSniff,
        Self::ClicksTapping,
        Self::Balanced,
        Self::VoiceCloseMic,
        Self::SubBassImpact,
        Self::EatingAsmr,
    ];

    /// Profiles offered in the UI. `EatingMouth` and `BreathingSniff` are superseded by
    /// `EatingAsmr` and kept only so stored presets, the CLI and the C ABI (IDs 0 and 1)
    /// keep working.
    pub const ALL: [Self; 5] = [
        Self::EatingAsmr,
        Self::VoiceCloseMic,
        Self::ClicksTapping,
        Self::SubBassImpact,
        Self::Balanced,
    ];
}

const AIRFLOW_W: f32 = 0.30;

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
    pub sub_bass_weight: f32,
    /// Per-ERB-band sensitivity multiplier in [0.0, 1.5].
    pub band_sensitivity: [f32; NUM_ERB_BANDS],
    /// Minimum linear gain allowed per ERB band before applying user's naturalness floor.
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
    /// Builds a profile calibrated for the 32 ERB center frequencies (Hz).
    pub fn for_id(id: TriggerProfileId, band_centers_hz: &[f32; NUM_ERB_BANDS]) -> Self {
        let mut band_sensitivity = [0.0f32; NUM_ERB_BANDS];
        let mut band_min_floor = [0.85f32; NUM_ERB_BANDS];

        for (b, &fc) in band_centers_hz.iter().enumerate() {
            band_min_floor[b] = if id == TriggerProfileId::SubBassImpact {
                // Dedicated low-frequency relief floor (~ -14 dB in 25 - 150 Hz) while leaving voice clear
                if fc < 155.0 {
                    0.20
                } else if fc < 300.0 {
                    0.55
                } else {
                    0.82
                }
            } else if fc < 350.0 {
                0.85
            } else if fc < 900.0 {
                0.56
            } else if fc < 1600.0 {
                0.32
            } else if fc < 13_000.0 {
                0.10
            } else {
                0.18
            };

            band_sensitivity[b] = match id {
                TriggerProfileId::EatingAsmr => {
                    // Chewing + saliva curve, widened to the 600 Hz - 5.5 kHz breathing/sipping
                    // turbulence region. Below 600 Hz stays close to the chewing curve so voice
                    // fundamentals and the first formant are left alone.
                    if fc < 300.0 {
                        0.06
                    } else if fc < 600.0 {
                        0.30
                    } else if fc < 900.0 {
                        0.62
                    } else if fc < 1800.0 {
                        1.02
                    } else if fc < 10_500.0 {
                        1.28
                    } else {
                        0.95
                    }
                }
                TriggerProfileId::EatingMouth => {
                    if fc < 300.0 {
                        0.06
                    } else if fc < 900.0 {
                        0.26
                    } else if fc < 1800.0 {
                        0.72
                    } else if fc < 10_500.0 {
                        1.28
                    } else {
                        0.95
                    }
                }
                TriggerProfileId::VoiceCloseMic => {
                    // Ultra-surgical: preserve < 1.8 kHz speech warmth & music; focus on 2.2 - 14 kHz wet clicks
                    if fc < 400.0 {
                        0.03
                    } else if fc < 1500.0 {
                        0.12
                    } else if fc < 2300.0 {
                        0.45
                    } else if fc < 12_500.0 {
                        1.32
                    } else {
                        1.05
                    }
                }
                TriggerProfileId::BreathingSniff => {
                    if fc < 140.0 {
                        0.12
                    } else if fc < 600.0 {
                        0.55
                    } else if fc < 5500.0 {
                        1.18
                    } else if fc < 10_000.0 {
                        0.95
                    } else {
                        0.60
                    }
                }
                TriggerProfileId::ClicksTapping => {
                    if fc < 400.0 {
                        0.06
                    } else if fc < 1400.0 {
                        0.42
                    } else if fc < 12_000.0 {
                        1.32
                    } else {
                        1.02
                    }
                }
                TriggerProfileId::SubBassImpact => {
                    if fc < 155.0 {
                        1.35
                    } else if fc < 280.0 {
                        0.65
                    } else {
                        0.10
                    }
                }
                TriggerProfileId::Balanced => {
                    if fc < 350.0 {
                        0.06
                    } else if fc < 1000.0 {
                        0.30
                    } else if fc < 10_000.0 {
                        1.06
                    } else {
                        0.80
                    }
                }
            };
        }

        match id {
            TriggerProfileId::EatingAsmr => Self {
                id,
                impulse_weight: 0.34,
                hf_flux_weight: 0.20,
                wet_flatness_weight: 0.16,
                roughness_weight: 0.20,
                burst_density_weight: 0.12,
                airflow_weight: AIRFLOW_W,
                sub_bass_weight: 0.0,
                band_sensitivity,
                band_min_floor,
                attack_ms: 1.8,
                release_ms: 64.0,
                hold_ms: 14.0,
                vocal_protection: 0.88,
            },
            TriggerProfileId::EatingMouth => Self {
                id,
                impulse_weight: 0.36,
                hf_flux_weight: 0.20,
                wet_flatness_weight: 0.16,
                roughness_weight: 0.22,
                burst_density_weight: 0.14,
                airflow_weight: 0.04,
                sub_bass_weight: 0.0,
                band_sensitivity,
                band_min_floor,
                attack_ms: 1.8,
                release_ms: 56.0,
                hold_ms: 14.0,
                vocal_protection: 0.88,
            },
            TriggerProfileId::VoiceCloseMic => Self {
                id,
                impulse_weight: 0.48,
                hf_flux_weight: 0.22,
                wet_flatness_weight: 0.16,
                roughness_weight: 0.14,
                burst_density_weight: 0.08,
                airflow_weight: 0.02,
                sub_bass_weight: 0.0,
                band_sensitivity,
                band_min_floor,
                attack_ms: 1.2,
                release_ms: 34.0,
                hold_ms: 7.0,
                vocal_protection: 0.93,
            },
            TriggerProfileId::BreathingSniff => Self {
                id,
                impulse_weight: 0.12,
                hf_flux_weight: 0.18,
                wet_flatness_weight: 0.16,
                roughness_weight: 0.14,
                burst_density_weight: 0.08,
                airflow_weight: 0.44,
                sub_bass_weight: 0.0,
                band_sensitivity,
                band_min_floor,
                attack_ms: 5.5,
                release_ms: 92.0,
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
                sub_bass_weight: 0.0,
                band_sensitivity,
                band_min_floor,
                attack_ms: 1.3,
                release_ms: 40.0,
                hold_ms: 8.0,
                vocal_protection: 0.85,
            },
            TriggerProfileId::SubBassImpact => Self {
                id,
                impulse_weight: 0.08,
                hf_flux_weight: 0.04,
                wet_flatness_weight: 0.02,
                roughness_weight: 0.04,
                burst_density_weight: 0.06,
                airflow_weight: 0.02,
                sub_bass_weight: 0.88,
                band_sensitivity,
                band_min_floor,
                attack_ms: 3.5,
                release_ms: 85.0,
                hold_ms: 16.0,
                vocal_protection: 0.90,
            },
            TriggerProfileId::Balanced => Self {
                id,
                impulse_weight: 0.30,
                hf_flux_weight: 0.20,
                wet_flatness_weight: 0.15,
                roughness_weight: 0.18,
                burst_density_weight: 0.12,
                airflow_weight: 0.18,
                sub_bass_weight: 0.0,
                band_sensitivity,
                band_min_floor,
                attack_ms: 2.8,
                release_ms: 62.0,
                hold_ms: 12.0,
                vocal_protection: 0.88,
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
    /// Maximum allowed True-Peak output ceiling in dBFS [-12.0, -0.3]. Default -1.0 dBFS.
    pub safety_ceiling_db: f32,
    /// Optional Adaptive Velvet Comfort floor [0.0, 1.0] (0.0 = off; 1.0 = max -42 dBFS
    /// warm pink/brown noise injected strictly during attenuated triggers in silent pauses).
    #[serde(default)]
    pub comfort_velvet_level: f32,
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
            comfort_velvet_level: 0.0,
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
        self.comfort_velvet_level = self.comfort_velvet_level.clamp(0.0, 1.0);
        self
    }
}
