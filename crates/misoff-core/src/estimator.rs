use crate::erb::{ErbFilterbank, NUM_ERB_BANDS};
use crate::features::FrameFeatures;
use crate::profile::TriggerProfile;

/// Pluggable trigger estimation interface. Allows swapping or blending the
/// deterministic psychoacoustic estimator with a future causal micro-neural model.
pub trait TriggerEstimator: Send {
    fn estimate(
        &mut self,
        features: &FrameFeatures,
        profile: &TriggerProfile,
        erb: &ErbFilterbank,
        out_band_trigger: &mut [f32; NUM_ERB_BANDS],
        out_speech_protect: &mut f32,
    );

    fn reset(&mut self);
    fn name(&self) -> &'static str;
}

/// Zero-latency causal psychoacoustic estimator (active from day 1).
#[derive(Debug, Default)]
pub struct PsychoacousticEstimator {
    smoothed_activity: f32,
}

impl PsychoacousticEstimator {
    pub fn new() -> Self {
        Self::default()
    }
}

impl TriggerEstimator for PsychoacousticEstimator {
    fn estimate(
        &mut self,
        features: &FrameFeatures,
        profile: &TriggerProfile,
        erb: &ErbFilterbank,
        out_band_trigger: &mut [f32; NUM_ERB_BANDS],
        out_speech_protect: &mut f32,
    ) {
        // Global trigger likelihood from profile-weighted features
        let raw_score = profile.impulse_weight * features.impulse_score
            + profile.hf_flux_weight * features.hf_flux
            + profile.wet_flatness_weight * features.wet_flatness
            + profile.roughness_weight * features.roughness_score
            + profile.burst_density_weight * features.burst_density
            + profile.airflow_weight * features.airflow_score;

        // Speech protection factor combines instantaneous pitch voicing and syllabic context
        let raw_speech = (0.65 * features.voicing + 0.55 * features.speech_context).clamp(0.0, 1.0);
        let speech_protect = (raw_speech * profile.vocal_protection).clamp(0.0, 0.96);
        *out_speech_protect = speech_protect;

        // Soft knee suppresses false positives during clean speech/music while letting
        // sharp wet/crunchy bursts punch through when unvoiced or high-frequency impulsive
        let unvoiced_factor = (1.0 - 0.55 * raw_speech).clamp(0.35, 1.0);
        let gated_score = ((raw_score * unvoiced_factor - 0.11) / 0.52).clamp(0.0, 1.0);

        // Slightly fast attack, gentle decay on global likelihood
        let alpha = if gated_score > self.smoothed_activity {
            0.55
        } else {
            0.18
        };
        self.smoothed_activity += alpha * (gated_score - self.smoothed_activity);

        // Compute mean ERB band energy to focus suppression on bands actually carrying trigger energy
        let mut mean_e = 0.0f32;
        for &e in &features.band_energy {
            mean_e += e;
        }
        mean_e = (mean_e / NUM_ERB_BANDS as f32).max(1e-10);

        for b in 0..NUM_ERB_BANDS {
            let fc = erb.band_centers_hz[b];
            let sens = profile.band_sensitivity[b];
            let rel_band = (features.band_energy[b] / (mean_e * 0.25 + 1e-9)).sqrt().clamp(0.35, 1.35);

            // Protect core vocal bands (150 - 2400 Hz) strongly when speech is active;
            // allow high-frequency (> 2.2 kHz) wet clicks/crunches to still be softened
            // even when someone is speaking & eating simultaneously.
            let band_speech_shield = if fc < 2200.0 {
                1.0 - 0.90 * speech_protect
            } else if fc < 3600.0 {
                1.0 - 0.55 * speech_protect
            } else {
                1.0 - 0.20 * speech_protect
            };

            let trig = (self.smoothed_activity * sens * rel_band * band_speech_shield).clamp(0.0, 1.0);
            out_band_trigger[b] = trig;
        }
    }

    fn reset(&mut self) {
        self.smoothed_activity = 0.0;
    }

    fn name(&self) -> &'static str {
        "PsychoacousticEstimator"
    }
}

/// Compact fixed-topology causal MLP/GRU neural model format (`MisoffNetV1`) for Phase 2
/// GPU-trained trigger refinement with zero heap allocations during inference.
pub const NEURAL_INPUT_DIM: usize = 30; // 24 log-ERB energies + 6 causal features
pub const NEURAL_HIDDEN_DIM: usize = 32;
pub const NEURAL_OUTPUT_DIM: usize = NUM_ERB_BANDS + 1; // 24 band triggers + 1 speech protect

#[derive(Debug, Clone)]
pub struct MisoffNetV1 {
    /// Input-to-hidden weights [NEURAL_HIDDEN_DIM][NEURAL_INPUT_DIM]
    pub w_ih: [[f32; NEURAL_INPUT_DIM]; NEURAL_HIDDEN_DIM],
    /// Recurrent hidden-to-hidden weights [NEURAL_HIDDEN_DIM][NEURAL_HIDDEN_DIM]
    pub w_hh: [[f32; NEURAL_HIDDEN_DIM]; NEURAL_HIDDEN_DIM],
    pub b_h: [f32; NEURAL_HIDDEN_DIM],
    /// Hidden-to-output weights [NEURAL_OUTPUT_DIM][NEURAL_HIDDEN_DIM]
    pub w_ho: [[f32; NEURAL_HIDDEN_DIM]; NEURAL_OUTPUT_DIM],
    pub b_o: [f32; NEURAL_OUTPUT_DIM],
}

impl Default for MisoffNetV1 {
    fn default() -> Self {
        Self {
            w_ih: [[0.0; NEURAL_INPUT_DIM]; NEURAL_HIDDEN_DIM],
            w_hh: [[0.0; NEURAL_HIDDEN_DIM]; NEURAL_HIDDEN_DIM],
            b_h: [0.0; NEURAL_HIDDEN_DIM],
            w_ho: [[0.0; NEURAL_HIDDEN_DIM]; NEURAL_OUTPUT_DIM],
            b_o: [0.0; NEURAL_OUTPUT_DIM],
        }
    }
}

impl MisoffNetV1 {
    /// Serializes/deserializes compact little-endian weights (`MISOFFN1` magic header).
    pub const MAGIC: &'static [u8; 8] = b"MISOFFN1";

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let expected_floats = NEURAL_HIDDEN_DIM * NEURAL_INPUT_DIM
            + NEURAL_HIDDEN_DIM * NEURAL_HIDDEN_DIM
            + NEURAL_HIDDEN_DIM
            + NEURAL_OUTPUT_DIM * NEURAL_HIDDEN_DIM
            + NEURAL_OUTPUT_DIM;
        if bytes.len() != 8 + expected_floats * 4 || &bytes[0..8] != Self::MAGIC {
            return None;
        }
        let mut off = 8usize;
        let mut next_f32 = || -> f32 {
            let arr = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            off += 4;
            let v = f32::from_le_bytes(arr);
            if v.is_finite() { v } else { 0.0 }
        };

        let mut net = Self::default();
        for row in &mut net.w_ih {
            for w in row.iter_mut() {
                *w = next_f32();
            }
        }
        for row in &mut net.w_hh {
            for w in row.iter_mut() {
                *w = next_f32();
            }
        }
        for b in &mut net.b_h {
            *b = next_f32();
        }
        for row in &mut net.w_ho {
            for w in row.iter_mut() {
                *w = next_f32();
            }
        }
        for b in &mut net.b_o {
            *b = next_f32();
        }
        Some(net)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 9000);
        out.extend_from_slice(Self::MAGIC);
        for row in &self.w_ih {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for row in &self.w_hh {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &b in &self.b_h {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for row in &self.w_ho {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &b in &self.b_o {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}

/// Blends the deterministic psychoacoustic estimator with an optional causal neural model.
/// Falls back transparently to pure psychoacoustic estimation if no neural weights are loaded.
pub struct HybridNeuralEstimator {
    psycho: PsychoacousticEstimator,
    model: Option<MisoffNetV1>,
    blend_alpha: f32,
    hidden_state: [f32; NEURAL_HIDDEN_DIM],
    next_hidden: [f32; NEURAL_HIDDEN_DIM],
    input_vec: [f32; NEURAL_INPUT_DIM],
    dsp_triggers: [f32; NUM_ERB_BANDS],
}

impl HybridNeuralEstimator {
    pub fn new(model: Option<MisoffNetV1>, blend_alpha: f32) -> Self {
        Self {
            psycho: PsychoacousticEstimator::new(),
            model,
            blend_alpha: blend_alpha.clamp(0.0, 1.0),
            hidden_state: [0.0; NEURAL_HIDDEN_DIM],
            next_hidden: [0.0; NEURAL_HIDDEN_DIM],
            input_vec: [0.0; NEURAL_INPUT_DIM],
            dsp_triggers: [0.0; NUM_ERB_BANDS],
        }
    }
}

impl TriggerEstimator for HybridNeuralEstimator {
    fn estimate(
        &mut self,
        features: &FrameFeatures,
        profile: &TriggerProfile,
        erb: &ErbFilterbank,
        out_band_trigger: &mut [f32; NUM_ERB_BANDS],
        out_speech_protect: &mut f32,
    ) {
        let mut dsp_speech = 0.0f32;
        self.psycho.estimate(
            features,
            profile,
            erb,
            &mut self.dsp_triggers,
            &mut dsp_speech,
        );

        let Some(net) = &self.model else {
            *out_band_trigger = self.dsp_triggers;
            *out_speech_protect = dsp_speech;
            return;
        };

        for b in 0..NUM_ERB_BANDS {
            self.input_vec[b] = (features.band_energy[b] + 1e-8).ln() * 0.1;
        }
        self.input_vec[24] = features.impulse_score;
        self.input_vec[25] = features.hf_flux;
        self.input_vec[26] = features.wet_flatness;
        self.input_vec[27] = features.roughness_score;
        self.input_vec[28] = features.burst_density;
        self.input_vec[29] = features.airflow_score;

        for h in 0..NEURAL_HIDDEN_DIM {
            let mut acc = net.b_h[h];
            for i in 0..NEURAL_INPUT_DIM {
                acc += net.w_ih[h][i] * self.input_vec[i];
            }
            for hh in 0..NEURAL_HIDDEN_DIM {
                acc += net.w_hh[h][hh] * self.hidden_state[hh];
            }
            self.next_hidden[h] = acc.tanh();
        }
        self.hidden_state = self.next_hidden;

        let alpha = self.blend_alpha;
        for b in 0..NUM_ERB_BANDS {
            let mut logit = net.b_o[b];
            for h in 0..NEURAL_HIDDEN_DIM {
                logit += net.w_ho[b][h] * self.hidden_state[h];
            }
            let nn_trig = sigmoid(logit) * profile.band_sensitivity[b].min(1.0);
            out_band_trigger[b] = ((1.0 - alpha) * self.dsp_triggers[b] + alpha * nn_trig).clamp(0.0, 1.0);
        }

        let mut sp_logit = net.b_o[NUM_ERB_BANDS];
        for h in 0..NEURAL_HIDDEN_DIM {
            sp_logit += net.w_ho[NUM_ERB_BANDS][h] * self.hidden_state[h];
        }
        let nn_speech = sigmoid(sp_logit);
        *out_speech_protect = ((1.0 - alpha) * dsp_speech + alpha * nn_speech).clamp(0.0, 0.96);
    }

    fn reset(&mut self) {
        self.psycho.reset();
        self.hidden_state.fill(0.0);
        self.next_hidden.fill(0.0);
    }

    fn name(&self) -> &'static str {
        if self.model.is_some() {
            "HybridNeuralEstimator"
        } else {
            "HybridNeuralEstimator(DSP-Fallback)"
        }
    }
}
