use std::f32::consts::PI;

use crate::erb::{ErbFilterbank, HOP_SIZE, NUM_BINS, NUM_ERB_BANDS};
use crate::profile::{MisoffConfig, TriggerProfile, TriggerProfileId};

/// Saliva click limiter: largest allowed jump over the bed (linear, 4 = +12 dB),
/// bed time constant and fast-envelope release.
const CLICK_MAX_RISE: f32 = 4.0;
const CLICK_BED_TAU_S: f32 = 0.015;
const CLICK_FAST_RELEASE_S: f32 = 0.003;
/// Crossover of the click limiter: saliva clicks carry much of their energy at 1 - 4 kHz.
const CLICK_SPLIT_HZ: f32 = 1000.0;
/// De-crackler for a confirmed chewing scene: the wet, crackly texture of chewing is a dense
/// train of micro-impulses. Limiting each one to a small rise over a very short bed keeps the
/// sound's level and body but smooths its grain, turning the crackle into a softer rustle.
const CRACKLE_MAX_RISE: f32 = 1.6;
const CRACKLE_BED_TAU_S: f32 = 0.004;

/// Fraction of the base relief withdrawn in the ASMR profile while someone is talking.
const TALK_RELIEF_CUT: f32 = 0.7;

/// Largest pitch change between consecutive hops (normalized 70 - 800 Hz scale, ~9 Hz)
/// that still counts as one continuous voice. Breathing and sipping excite the voicing
/// detector with a pitch that jumps from hop to hop.
const STEADY_PITCH_STEP: f32 = 0.012;
/// With learned voice evidence, breathing no longer inflates speech presence, so the talk
/// thresholds can sit this much lower and still catch laughter and speech over music.
const LEARNED_TALK_OFFSET: f32 = 0.10;
const MUSIC_MEMORY_S: f32 = 8.0;
const MUSIC_RISE_S: f32 = 2.0;
const MUSIC_MEMORY_KNEE: f32 = 0.4;

/// Causal evidence of a sustained musical bed. Energy continuity alone would
/// also protect steady airflow, so require persistent bass or tonal peaks.
#[derive(Default)]
pub(crate) struct MusicContext {
    mean_amplitude: f32,
    mean_power: f32,
    tonal_fraction: f32,
    airflow: f32,
    voice: f32,
    protection: f32,
}

impl MusicContext {
    /// `neural_voice` is the learned voice evidence, or `None` without a neural model.
    pub(crate) fn update(
        &mut self,
        spectrum: &[f32; NUM_BINS],
        airflow: f32,
        neural_voice: Option<f32>,
        erb: &ErbFilterbank,
    ) -> f32 {
        let mut bass = 0.0;
        let mut mids = 0.0;
        let mut peak = 0.0_f32;
        for (&power, &hz) in spectrum.iter().zip(&erb.bin_freqs_hz) {
            if hz < 250.0 {
                bass += power;
            } else if hz < 4200.0 {
                mids += power;
                peak = peak.max(power);
            } else {
                break;
            }
        }
        let power = spectrum.iter().sum::<f32>();
        if !power.is_finite() {
            *self = Self::default();
            return 0.0;
        }
        let tonal =
            power > 1e-6 && (bass > 0.50 * power || (mids > 0.03 * power && peak > 0.22 * mids));
        let dt = HOP_SIZE as f32 / erb.sample_rate as f32;
        let alpha = 1.0 - (-dt / 0.19).exp();
        self.mean_amplitude += alpha * (power.sqrt() - self.mean_amplitude);
        self.mean_power += alpha * (power - self.mean_power);
        self.tonal_fraction += alpha * (u8::from(tonal) as f32 - self.tonal_fraction);

        // E[amplitude]^2 / E[power] approaches one for sustained signals.
        let continuity = self.mean_amplitude.powi(2) / (self.mean_power + 1e-9);
        // Require stronger evidence to enter than to stay protected between beats.
        let sustained = ((continuity - 0.82 + 0.14 * self.protection) / 0.08).clamp(0.0, 1.0);
        let pitched =
            ((self.tonal_fraction - 0.68 + 0.16 * self.protection) / 0.13).clamp(0.0, 1.0);
        // Slurps and sips can look sustained and pitched, but they carry turbulent airflow
        // that music lacks. Without a voice in the room, that airflow vetoes the protection.
        let smooth = 1.0 - (-dt / 0.3).exp();
        self.airflow += smooth * (airflow.clamp(0.0, 1.0) - self.airflow);
        let breathy = match neural_voice.filter(|v| v.is_finite()) {
            Some(voice) => {
                self.voice += smooth * (voice.clamp(0.0, 1.0) - self.voice);
                let unvoiced = 1.0 - ((self.voice - 0.08) / 0.08).clamp(0.0, 1.0);
                ((self.airflow - 0.04) / 0.08).clamp(0.0, 1.0) * unvoiced
            }
            None => 0.0,
        };
        let target = sustained * pitched * (1.0 - breathy);
        let tau = if target > self.protection {
            0.025
        } else {
            0.42
        };
        self.protection += (1.0 - (-dt / tau).exp()) * (target - self.protection);
        self.protection
    }
}

/// Stereo-linked organic spectral suppressor + zero-cost lookahead HF micro-transient softener
/// + optional Adaptive Velvet Comfort floor (warm low-level masking strictly during silent pauses).
pub struct SelectiveSuppressor {
    sample_rate: u32,
    band_gains: [f32; NUM_ERB_BANDS],
    band_hold_frames: [u16; NUM_ERB_BANDS],
    target_gains: [f32; NUM_ERB_BANDS],
    smoothed_band_gains: [f32; NUM_ERB_BANDS],
    bin_gains: [f32; NUM_BINS],
    chewing_envelope: f32,
    /// Slow evidence (seconds) that the scene is sustained chewing without speech.
    /// Keeps relief engaged between chews so each new onset arrives already softened.
    chewing_scene: f32,
    /// Slow (~0.8 s) evidence of ongoing talk from voicing and syllabic context. The neural
    /// speech shield alone stays low for real speech over music, so ASMR relief also needs this.
    speech_presence: f32,
    /// Evidence that the current sound is a mouth click with no voice under it.
    dry_click: f32,
    /// Pitch-track continuity: last voiced pitch and slow averages of steady and voiced hops.
    prev_pitch: f32,
    steady_pitch: f32,
    voiced_avg: f32,
    /// Smoothed learned voice evidence from the neural speech shield.
    neural_voice: f32,
    /// Music protection held for a few seconds, so speech between musical phrases still counts.
    music_memory: f32,
    /// How far the talk thresholds are lowered (non-zero only with learned voice evidence).
    talk_offset: f32,
    speech_hold_ms: f32,
    bypass_blend: f32, // 1.0 = active, 0.0 = bypassed
    // Zero-latency / pre-detected HF (>2 kHz) transient softener state per channel
    hf_lp_alpha: f32,
    hf_lp_state: [f32; 2],
    hf_env: f32,
    hf_env_attack: f32,
    hf_env_release: f32,
    // Saliva/lip click limiter (> 2 kHz), active in the ASMR profile even while talking
    click_lp_state: [f32; 2],
    /// User intensity before music protection: clicks are limited relative to their bed,
    /// so they stay softened over background music while drum hits rise from a loud bed.
    pub click_intensity: f32,
    click_fast_env: f32,
    click_slow_env: f32,
    click_fast_release: f32,
    click_slow_alpha: f32,
    click_lp_alpha: f32,
    crackle_bed_env: f32,
    crackle_bed_alpha: f32,
    // Chewing-scene midrange transient shaper (450 Hz - 2 kHz crunch body)
    mid_lp_alpha: f32,
    mid_lp_state: [f32; 2],
    mid_fast_env: f32,
    mid_slow_env: f32,
    mid_slow_alpha: f32,
    // Optional Adaptive Velvet Comfort warm noise generator (deterministic zero-alloc)
    velvet_rng: u64,
    velvet_lp_alpha: f32,
    velvet_hp_alpha: f32,
    velvet_lp_state: [f32; 2],
    velvet_hp_state: [f32; 2],
    velvet_env: f32,
    pub last_avg_attenuation_db: f32,
}

impl SelectiveSuppressor {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(16_000) as f32;
        let dt = 1.0 / sr;
        Self {
            sample_rate,
            band_gains: [1.0; NUM_ERB_BANDS],
            band_hold_frames: [0; NUM_ERB_BANDS],
            target_gains: [1.0; NUM_ERB_BANDS],
            smoothed_band_gains: [1.0; NUM_ERB_BANDS],
            bin_gains: [1.0; NUM_BINS],
            chewing_envelope: 0.0,
            chewing_scene: 0.0,
            speech_presence: 0.0,
            dry_click: 0.0,
            prev_pitch: 0.0,
            steady_pitch: 0.0,
            voiced_avg: 0.0,
            neural_voice: 0.0,
            music_memory: 0.0,
            talk_offset: 0.0,
            speech_hold_ms: 0.0,
            bypass_blend: 1.0,
            hf_lp_alpha: 1.0 - (-2.0 * PI * 2000.0 / sr).exp(),
            hf_lp_state: [0.0; 2],
            hf_env: 0.0,
            hf_env_attack: 1.0 - (-dt / 0.00025).exp(),
            hf_env_release: 1.0 - (-dt / 0.018).exp(),
            click_lp_state: [0.0; 2],
            click_intensity: 0.0,
            click_fast_env: 0.0,
            click_slow_env: 0.0,
            click_fast_release: 1.0 - (-dt / CLICK_FAST_RELEASE_S).exp(),
            click_slow_alpha: 1.0 - (-dt / CLICK_BED_TAU_S).exp(),
            click_lp_alpha: 1.0 - (-2.0 * PI * CLICK_SPLIT_HZ / sr).exp(),
            crackle_bed_env: 0.0,
            crackle_bed_alpha: 1.0 - (-dt / CRACKLE_BED_TAU_S).exp(),
            mid_lp_alpha: 1.0 - (-2.0 * PI * 450.0 / sr).exp(),
            mid_lp_state: [0.0; 2],
            mid_fast_env: 0.0,
            mid_slow_env: 0.0,
            mid_slow_alpha: 1.0 - (-dt / 0.30).exp(),
            velvet_rng: 0x9E37_79B9_7F4A_7C15,
            velvet_lp_alpha: 1.0 - (-2.0 * PI * 2200.0 / sr).exp(),
            velvet_hp_alpha: 1.0 - (-2.0 * PI * 180.0 / sr).exp(),
            velvet_lp_state: [0.0; 2],
            velvet_hp_state: [0.0; 2],
            velvet_env: 0.0,
            last_avg_attenuation_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.chewing_envelope = 0.0;
        self.chewing_scene = 0.0;
        self.speech_presence = 0.0;
        self.dry_click = 0.0;
        self.prev_pitch = 0.0;
        self.steady_pitch = 0.0;
        self.voiced_avg = 0.0;
        self.neural_voice = 0.0;
        self.music_memory = 0.0;
        self.talk_offset = 0.0;
        self.speech_hold_ms = 0.0;
        self.band_gains.fill(1.0);
        self.band_hold_frames.fill(0);
        self.target_gains.fill(1.0);
        self.smoothed_band_gains.fill(1.0);
        self.bin_gains.fill(1.0);
        self.hf_lp_state.fill(0.0);
        self.hf_env = 0.0;
        self.velvet_lp_state.fill(0.0);
        self.velvet_hp_state.fill(0.0);
        self.velvet_env = 0.0;
        self.last_avg_attenuation_db = 0.0;
        self.click_lp_state = [0.0; 2];
        self.click_fast_env = 0.0;
        self.click_slow_env = 0.0;
        self.crackle_bed_env = 0.0;
        self.mid_lp_state = [0.0; 2];
        self.mid_fast_env = 0.0;
        self.mid_slow_env = 0.0;
    }

    #[inline]
    fn next_velvet_sample(&mut self, ch: usize) -> f32 {
        let mut x = self.velvet_rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.velvet_rng = x;
        let white = ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        // Band-limited warm brown/pink noise in 180 - 2200 Hz
        self.velvet_lp_state[ch] += self.velvet_lp_alpha * (white - self.velvet_lp_state[ch]);
        let lp = self.velvet_lp_state[ch];
        self.velvet_hp_state[ch] += self.velvet_hp_alpha * (lp - self.velvet_hp_state[ch]);
        lp - self.velvet_hp_state[ch]
    }

    /// Slow talk evidence in [0, 1] (see `update_speech_presence`).
    pub fn speech_presence(&self) -> f32 {
        self.speech_presence
    }

    /// Feeds causal voicing (70 - 800 Hz), syllabic context, the normalized pitch estimate
    /// and, when a neural model runs, its learned voice evidence for the current hop.
    ///
    /// DSP voicing also fires on breathing and sipping, so voicing only counts as talk while
    /// the pitch track stays continuous or the learned voice evidence agrees. Without a
    /// neural model every voiced hop counts, as before.
    pub fn update_speech_presence(
        &mut self,
        voicing: f32,
        speech_context: f32,
        pitch_norm: f32,
        neural_voice: Option<f32>,
        music_protection: f32,
        dry_click: f32,
    ) {
        let hop_s = HOP_SIZE as f32 / self.sample_rate.max(16_000) as f32;
        // Mouth clicks in a pause: fast attack, ~40 ms release.
        let dry = if dry_click.is_finite() {
            dry_click.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dry_tau = if dry > self.dry_click { 0.002 } else { 0.040 };
        self.dry_click += (1.0 - (-hop_s / dry_tau).exp()) * (dry - self.dry_click);
        let smooth = 1.0 - (-hop_s / 0.3).exp();
        let voiced = voicing > 0.5 && pitch_norm.is_finite();
        let steady = voiced
            && self.prev_pitch > 0.0
            && (pitch_norm - self.prev_pitch).abs() < STEADY_PITCH_STEP;
        self.steady_pitch += smooth * (f32::from(u8::from(steady)) - self.steady_pitch);
        self.voiced_avg += smooth * (f32::from(u8::from(voiced)) - self.voiced_avg);
        self.prev_pitch = if voiced { pitch_norm.max(1e-3) } else { 0.0 };

        let music = music_protection.clamp(0.0, 1.0);
        let music_tau = if music > self.music_memory {
            MUSIC_RISE_S
        } else {
            MUSIC_MEMORY_S
        };
        self.music_memory += (1.0 - (-hop_s / music_tau).exp()) * (music - self.music_memory);
        let weight = match neural_voice.filter(|v| v.is_finite()) {
            Some(voice) => {
                self.neural_voice += smooth * (voice.clamp(0.0, 1.0) - self.neural_voice);
                self.talk_offset = LEARNED_TALK_OFFSET;
                let continuity = if self.voiced_avg > 0.05 {
                    self.steady_pitch / (self.voiced_avg + 1e-3)
                } else {
                    0.0
                };
                // Over a music bed both cues weaken, so keep counting voicing there.
                ((continuity - 0.25) / 0.30)
                    .max((self.neural_voice - 0.04) / 0.10)
                    .max((self.music_memory - MUSIC_MEMORY_KNEE) / MUSIC_MEMORY_KNEE)
                    .clamp(0.0, 1.0)
            }
            None => {
                self.talk_offset = 0.0;
                1.0
            }
        };
        let evidence = voicing.max(speech_context) * weight;
        if evidence.is_finite() {
            // A click with no voice under it ends the talk memory quickly.
            let tau = if self.dry_click > 0.5 { 0.06 } else { 0.8 };
            let evidence = evidence.clamp(0.0, 1.0) * (1.0 - self.dry_click);
            self.speech_presence +=
                (1.0 - (-hop_s / tau).exp()) * (evidence - self.speech_presence);
        }
    }

    fn apply_chewing_relief(
        &mut self,
        band_triggers: &[f32; NUM_ERB_BANDS],
        speech_protect: f32,
        effective_intensity: f32,
        naturalness_floor: f32,
        hop_ms: f32,
        erb: &ErbFilterbank,
    ) {
        // Require activity across several oral bands. A single narrow peak
        // should not duck the midrange. Release quickly when speech returns.
        let mut activity = 0.0;
        let mut count = 0;
        for (b, &hz) in erb.band_centers_hz.iter().enumerate() {
            if (1200.0..=9500.0).contains(&hz) {
                activity += band_triggers[b];
                count += 1;
            }
        }
        let broadband = ((activity / count.max(1) as f32 - 0.10) / 0.22).clamp(0.0, 1.0);
        let unvoiced = ((0.55 - speech_protect) / 0.28)
            .clamp(0.0, 1.0)
            .max(self.dry_click);
        // Sustained talk (measured: speech >= 0.47 at p5, chewing <= 0.45 at p90) withdraws
        // the extra relief; the regular per-band suppression still handles wet clicks in speech.
        let talk_gate = ((0.55 - self.talk_offset - self.speech_presence) / 0.09)
            .clamp(0.0, 1.0)
            .max(self.dry_click);
        // Carry the voice shield through unvoiced consonants between syllables.
        self.speech_hold_ms = if speech_protect > 0.68 && self.dry_click < 0.5 {
            100.0
        } else {
            (self.speech_hold_ms - hop_ms).max(0.0)
        };
        let raw = if self.speech_hold_ms > 0.0 {
            0.0
        } else {
            broadband * unvoiced * talk_gate
        };
        // Scene memory: rises over ~120 ms of chewing, decays over ~2.5 s of quiet,
        // and collapses within ~15 ms when speech appears.
        let scene_tau = if self.speech_hold_ms > 0.0 || talk_gate < 0.5 {
            15.0
        } else if raw > self.chewing_scene {
            120.0
        } else {
            2500.0
        };
        self.chewing_scene += (1.0 - (-hop_ms / scene_tau).exp()) * (raw - self.chewing_scene);
        let target = raw.max(0.85 * self.chewing_scene);
        let tau_ms = if self.speech_hold_ms > 0.0 {
            4.0
        } else if target > self.chewing_envelope {
            5.0
        } else {
            350.0
        };
        let alpha = 1.0 - (-hop_ms / tau_ms).exp();
        self.chewing_envelope += alpha * (target - self.chewing_envelope);
        let depth = self.chewing_envelope * effective_intensity;
        let floor = naturalness_floor.max(0.10);
        for (gain, &hz) in self
            .smoothed_band_gains
            .iter_mut()
            .zip(&erb.band_centers_hz)
        {
            let weight =
                ((hz - 150.0) / 240.0).clamp(0.0, 1.0) * ((23500.0 - hz) / 7500.0).clamp(0.0, 1.0);
            *gain -= (*gain - floor).max(0.0) * depth * weight;
        }
    }

    /// Updates spectral gains from trigger probabilities while enforcing no-muting floors,
    /// harmonic speech protection, transient-vs-tonal bin refinement, organic hold/release,
    /// and neighbor-band smoothness.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_bin_gains(
        &mut self,
        band_triggers: &[f32; NUM_ERB_BANDS],
        bin_tonality: &[f32; NUM_BINS],
        bin_transient_ratio: &[f32; NUM_BINS],
        speech_protect: f32,
        config: &MisoffConfig,
        profile: &TriggerProfile,
        erb: &ErbFilterbank,
    ) -> &[f32; NUM_BINS] {
        let hop_ms = (HOP_SIZE as f32 / self.sample_rate.max(16_000) as f32) * 1000.0;
        let attack_alpha = 1.0 - (-hop_ms / profile.attack_ms.max(0.5)).exp();
        let release_alpha = 1.0 - (-hop_ms / profile.release_ms.max(5.0)).exp();
        let hold_frames = (profile.hold_ms / hop_ms).round() as u16;

        // Smooth 20 ms bypass ramp (no clicks)
        let bypass_step = hop_ms / 20.0;
        if config.bypass {
            self.bypass_blend = (self.bypass_blend - bypass_step).max(0.0);
        } else {
            self.bypass_blend = (self.bypass_blend + bypass_step).min(1.0);
        }

        let mut effective_intensity = config.intensity * self.bypass_blend;
        if profile.id == TriggerProfileId::EatingAsmr {
            // During sustained talk, keep only part of the base relief so voices stay natural.
            let talk = ((self.speech_presence - 0.50 + self.talk_offset) / 0.08).clamp(0.0, 1.0)
                * (1.0 - self.dry_click);
            effective_intensity *= 1.0 - TALK_RELIEF_CUT * talk;
        }

        // 1. Target per-band gain with hard no-muting floor
        for b in 0..NUM_ERB_BANDS {
            let floor = profile.band_min_floor[b].max(config.naturalness_floor);
            let trig = (band_triggers[b] * effective_intensity).clamp(0.0, 1.0);
            let atten = trig.powf(0.85);
            let tgt = (1.0 - atten * (1.0 - floor)).clamp(floor, 1.0);
            self.target_gains[b] = tgt;
        }

        // 2. Asymmetric temporal smoothing + brief hold
        for b in 0..NUM_ERB_BANDS {
            let tgt = self.target_gains[b];
            let cur = self.band_gains[b];
            if tgt < cur {
                self.band_gains[b] = cur + attack_alpha * (tgt - cur);
                self.band_hold_frames[b] = hold_frames;
            } else if self.band_hold_frames[b] > 0 {
                self.band_hold_frames[b] -= 1;
            } else {
                self.band_gains[b] = cur + release_alpha * (tgt - cur);
            }
        }

        // 3. Neighbor spectral smoothing [0.15, 0.70, 0.15] prevents musical noise
        for b in 0..NUM_ERB_BANDS {
            let prev = if b == 0 {
                self.band_gains[0]
            } else {
                self.band_gains[b - 1]
            };
            let next = if b + 1 == NUM_ERB_BANDS {
                self.band_gains[b]
            } else {
                self.band_gains[b + 1]
            };
            self.smoothed_band_gains[b] = 0.15 * prev + 0.70 * self.band_gains[b] + 0.15 * next;
        }

        let intensive = profile.id == TriggerProfileId::EatingAsmr;
        if intensive || self.chewing_envelope > 1e-5 {
            self.apply_chewing_relief(
                band_triggers,
                if intensive { speech_protect } else { 1.0 },
                effective_intensity,
                config.naturalness_floor,
                hop_ms,
                erb,
            );
        } else {
            self.chewing_envelope = 0.0;
            self.chewing_scene = 0.0;
            self.speech_hold_ms = 0.0;
        }
        let scene = if intensive {
            self.chewing_scene * effective_intensity
        } else {
            0.0
        };

        // Telemetry: measure average attenuation in the active profile's critical bands
        let (f_lo, f_hi) = match profile.id {
            TriggerProfileId::SubBassImpact => (25.0, 165.0),
            TriggerProfileId::EatingAsmr => (350.0, 12_000.0),
            _ => (1500.0, 12_000.0),
        };
        let mut atten_db_sum = 0.0f32;
        let mut crit_count = 0usize;
        for (b, &fc) in erb.band_centers_hz.iter().enumerate() {
            if fc >= f_lo && fc <= f_hi {
                let g = self.smoothed_band_gains[b].max(0.01);
                atten_db_sum += -20.0 * g.log10();
                crit_count += 1;
            }
        }
        self.last_avg_attenuation_db = if crit_count > 0 {
            (atten_db_sum / crit_count as f32).max(0.0)
        } else {
            0.0
        };

        // 4. Map ERB gains to 257 FFT bins + Causal Tonal/Transient surgical refinement
        erb.bands_to_bins(&self.smoothed_band_gains, &mut self.bin_gains);

        let harmonic_shield = (0.38 + 0.54 * speech_protect).clamp(0.38, 0.92);
        for k in 1..NUM_BINS {
            let fc = erb.bin_freqs_hz[k];
            // Protect harmonic peaks up to 4.8 kHz (covers female speech/laughter/singing formants)
            if fc < 4800.0 {
                let ton = bin_tonality[k] * harmonic_shield;
                self.bin_gains[k] =
                    (self.bin_gains[k] + ton * (1.0 - self.bin_gains[k])).clamp(0.05, 1.0);
            }
            // Extra surgical damping on non-tonal broadband transient bins > 1.8 kHz
            // In a chewing scene, also damp onset bins down to 700 Hz (crunch body).
            let lo_hz = if scene > 0.05 { 700.0 } else { 1800.0 };
            if profile.id != TriggerProfileId::SubBassImpact && fc >= lo_hz && fc <= 12_500.0 {
                let tr = bin_transient_ratio[k] * (1.0 - bin_tonality[k]) * effective_intensity;
                if tr > 0.15 {
                    let floor = config.naturalness_floor.max(0.08);
                    let depth = 0.35 + 0.40 * scene;
                    let extra = (1.0 - depth * tr).clamp(1.0 - depth, 1.0);
                    self.bin_gains[k] = (self.bin_gains[k] * extra).clamp(floor, 1.0);
                }
            }
        }

        &self.bin_gains
    }

    /// Limits how far a sub-millisecond rise above 2 kHz can jump over the recent bed
    /// (`CLICK_MAX_RISE`, tracked over `CLICK_BED_TAU_S`). Saliva and lip clicks last 1 - 4 ms
    /// and usually fall in pauses, where the bed is near silence, so they lose most of their
    /// energy. Sibilants and plosive bursts last longer, the bed catches up within a few
    /// milliseconds and only their first edge is rounded, which keeps speech intelligible.
    fn limit_clicks(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
        depth: f32,
        crackle_depth: f32,
        config: &MisoffConfig,
    ) {
        let depth = depth.clamp(0.0, 1.0);
        let crackle_depth = crackle_depth.clamp(0.0, 1.0);
        let floor = config.naturalness_floor.max(0.10);
        for i in 0..HOP_SIZE {
            let xl = hop_l[i];
            self.click_lp_state[0] += self.click_lp_alpha * (xl - self.click_lp_state[0]);
            let hpl = xl - self.click_lp_state[0];
            let (peak, hpr) = if channels == 2 {
                let xr = hop_r[i];
                self.click_lp_state[1] += self.click_lp_alpha * (xr - self.click_lp_state[1]);
                let h = xr - self.click_lp_state[1];
                (hpl.abs().max(h.abs()), h)
            } else {
                (hpl.abs(), 0.0)
            };
            let alpha = if peak > self.click_fast_env {
                self.hf_env_attack
            } else {
                self.click_fast_release
            };
            self.click_fast_env += alpha * (peak - self.click_fast_env);
            self.click_slow_env += self.click_slow_alpha * (peak - self.click_slow_env);
            self.crackle_bed_env += self.crackle_bed_alpha * (peak - self.crackle_bed_env);
            // Ignore near-silent detail (below about -66 dBFS).
            if depth < 0.02 || self.click_fast_env < 5e-4 {
                continue;
            }
            let limit = (CLICK_MAX_RISE * (self.click_slow_env + 2.5e-4) / self.click_fast_env)
                .clamp(floor, 1.0);
            let mut g = 1.0 - depth * (1.0 - limit);
            if crackle_depth > 0.02 {
                let grain = (CRACKLE_MAX_RISE * self.crackle_bed_env / self.click_fast_env)
                    .clamp(floor, 1.0);
                g = g.min(1.0 - crackle_depth * (1.0 - grain));
            }
            hop_l[i] = self.click_lp_state[0] + hpl * g;
            if channels == 2 {
                hop_r[i] = self.click_lp_state[1] + hpr * g;
            }
        }
    }

    /// Chewing-scene transient shaper for the 450 Hz - 2 kHz crunch body. Limits how far a
    /// fast onset can rise above the recent bed (~6 dB) instead of lowering the bed itself,
    /// so the scene keeps its natural level while crunches lose their sharpness. It acts only
    /// in a confirmed chewing scene (which collapses as soon as speech or music appears).
    fn shape_mid_transients(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
        scene: f32,
        speech_protect: f32,
        config: &MisoffConfig,
    ) {
        let depth = (scene * (1.0 - speech_protect)).clamp(0.0, 1.0);
        let floor = config.naturalness_floor.max(0.18);
        for i in 0..HOP_SIZE {
            let xl = hop_l[i];
            self.mid_lp_state[0] += self.mid_lp_alpha * (xl - self.mid_lp_state[0]);
            // The HF softener already ran: split only what remains above 450 Hz.
            let upper_l = xl - self.mid_lp_state[0];
            let (peak, upper_r) = if channels == 2 {
                let xr = hop_r[i];
                self.mid_lp_state[1] += self.mid_lp_alpha * (xr - self.mid_lp_state[1]);
                let u = xr - self.mid_lp_state[1];
                (upper_l.abs().max(u.abs()), u)
            } else {
                (upper_l.abs(), 0.0)
            };
            let alpha = if peak > self.mid_fast_env {
                self.hf_env_attack
            } else {
                self.hf_env_release
            };
            self.mid_fast_env += alpha * (peak - self.mid_fast_env);
            self.mid_slow_env += self.mid_slow_alpha * (peak - self.mid_slow_env);
            if depth < 0.02 || self.mid_fast_env < 1e-5 {
                continue;
            }
            let limit = (2.0 * self.mid_slow_env / self.mid_fast_env).clamp(floor, 1.0);
            let g = 1.0 - depth * (1.0 - limit);
            hop_l[i] = self.mid_lp_state[0] + upper_l * g;
            if channels == 2 {
                hop_r[i] = self.mid_lp_state[1] + upper_r * g;
            }
        }
    }

    /// Zero-latency micro-transient softener with free 2.67 ms intra-hop pre-detection lookahead
    /// (`pre_impulse_score` from the incoming hop before WOLA emits the current hop), plus optional
    /// Adaptive Velvet Comfort noise injected strictly during attenuated triggers in silent pauses.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn soften_hf_transients_hop(
        &mut self,
        channels: usize,
        hop_l: &mut [f32; HOP_SIZE],
        hop_r: &mut [f32; HOP_SIZE],
        impulse_score: f32,
        pre_impulse_score: f32,
        neural_transient_sting: f32,
        speech_protect: f32,
        config: &MisoffConfig,
    ) {
        let combined_imp = impulse_score
            .max(pre_impulse_score * 0.92)
            .max(neural_transient_sting);
        let scene = if config.profile == TriggerProfileId::EatingAsmr {
            self.chewing_scene * config.intensity * self.bypass_blend
        } else {
            0.0
        };
        let drive =
            (combined_imp * config.intensity * self.bypass_blend * (1.0 - 0.45 * speech_protect))
                .max(scene)
                .clamp(0.0, 1.0);

        if drive < 0.02 {
            for i in 0..HOP_SIZE {
                self.hf_lp_state[0] += self.hf_lp_alpha * (hop_l[i] - self.hf_lp_state[0]);
                if channels == 2 {
                    self.hf_lp_state[1] += self.hf_lp_alpha * (hop_r[i] - self.hf_lp_state[1]);
                }
            }
        } else {
            let min_hf_gain = (1.0 - (0.68 + 0.14 * scene) * drive)
                .max(config.naturalness_floor.max(0.22 - 0.04 * scene));
            for i in 0..HOP_SIZE {
                let xl = hop_l[i];
                self.hf_lp_state[0] += self.hf_lp_alpha * (xl - self.hf_lp_state[0]);
                let hpl = xl - self.hf_lp_state[0];

                let (peak_hf, hpr_val) = if channels == 2 {
                    let xr = hop_r[i];
                    self.hf_lp_state[1] += self.hf_lp_alpha * (xr - self.hf_lp_state[1]);
                    let hpr = xr - self.hf_lp_state[1];
                    (hpl.abs().max(hpr.abs()), hpr)
                } else {
                    (hpl.abs(), 0.0)
                };

                let alpha = if peak_hf > self.hf_env {
                    self.hf_env_attack
                } else {
                    self.hf_env_release
                };
                self.hf_env += alpha * (peak_hf - self.hf_env);

                // Pre-triggered smooth ramp: when pre_impulse_score is active, lower threshold
                // slightly so the very first samples of a saliva click are already rounded.
                let thresh = if pre_impulse_score > 0.35 {
                    0.007
                } else {
                    0.011
                } * (1.0 - 0.5 * scene);
                let excess = ((self.hf_env - thresh) / 0.055).clamp(0.0, 1.0);
                let g_hf = 1.0 - excess * (1.0 - min_hf_gain);

                hop_l[i] = self.hf_lp_state[0] + hpl * g_hf;
                if channels == 2 {
                    hop_r[i] = self.hf_lp_state[1] + hpr_val * g_hf;
                }
            }
        }

        if config.profile == TriggerProfileId::EatingAsmr {
            let depth = self.click_intensity * self.bypass_blend;
            let crackle = (scene * (1.0 - speech_protect)).clamp(0.0, 1.0);
            self.limit_clicks(channels, hop_l, hop_r, depth, crackle, config);
        }
        self.shape_mid_transients(channels, hop_l, hop_r, scene, speech_protect, config);

        // Optional Adaptive Velvet Comfort Floor (Savard et al. source-veiling in silent pauses)
        // Never constant white noise: only gently fades in up to -42 dBFS (0.0079 linear) when
        // comfort_velvet_level > 0, active attenuation > 3 dB, and speech_protect is low.
        if config.comfort_velvet_level > 0.005 && self.bypass_blend > 0.05 {
            let atten_act = ((self.last_avg_attenuation_db - 2.5) / 10.0).clamp(0.0, 1.0);
            let pause_gate = (1.0 - speech_protect * 1.3).clamp(0.0, 1.0);
            let target_v =
                config.comfort_velvet_level * 0.0079 * atten_act * pause_gate * self.bypass_blend;
            for i in 0..HOP_SIZE {
                self.velvet_env += 0.015 * (target_v - self.velvet_env);
                if self.velvet_env > 1e-6 {
                    hop_l[i] += self.next_velvet_sample(0) * self.velvet_env;
                    if channels == 2 {
                        hop_r[i] += self.next_velvet_sample(1) * self.velvet_env;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn presence(pitch: impl Fn(usize) -> f32, neural_voice: Option<f32>) -> f32 {
        let mut s = SelectiveSuppressor::new(48_000);
        // Three seconds of strongly voiced hops.
        for i in 0..1125 {
            s.update_speech_presence(0.8, 0.6, pitch(i), neural_voice, 0.0, 0.0);
        }
        s.speech_presence
    }

    #[test]
    fn breathing_like_voicing_is_not_talk() {
        // Breathing excites the voicing detector with a pitch that jumps every hop.
        let jumpy = |i: usize| 0.1 + 0.4 * ((i * 7919) % 13) as f32 / 13.0;
        let steady = |i: usize| 0.30 + 0.0005 * (i % 20) as f32;
        assert!(presence(jumpy, Some(0.01)) < 0.1);
        // A continuous pitch track or learned voice evidence keeps counting as talk.
        assert!(presence(steady, Some(0.01)) > 0.7);
        assert!(presence(jumpy, Some(0.6)) > 0.7);
        // Without a neural model the earlier behaviour is kept.
        assert!(presence(jumpy, None) > 0.7);
    }

    #[test]
    fn breathing_profile_opens_as_unified_profile() {
        assert_eq!(
            TriggerProfileId::BreathingSniff.current(),
            TriggerProfileId::EatingAsmr
        );
        assert!(!TriggerProfileId::ALL.contains(&TriggerProfileId::BreathingSniff));
    }
}
