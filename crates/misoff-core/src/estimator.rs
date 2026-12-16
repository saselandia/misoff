use crate::dataset::NeuralFeatureNormalizer;
use crate::erb::{ErbFilterbank, NUM_ERB_BANDS};
use crate::features::FrameFeatures;
use crate::profile::{TriggerProfile, TriggerProfileId};

/// Pluggable trigger estimation interface. Allows swapping or blending the deterministic
/// psychoacoustic estimator with the causal `MisoffNetV2` micro-neural network.
pub trait TriggerEstimator: Send {
    fn estimate(
        &mut self,
        features: &FrameFeatures,
        profile: &TriggerProfile,
        erb: &ErbFilterbank,
        out_band_trigger: &mut [f32; NUM_ERB_BANDS],
        out_speech_protect: &mut f32,
        out_transient_sting: &mut f32,
    );

    fn reset(&mut self);
    fn name(&self) -> &'static str;

    /// Learned voice evidence of the latest hop, kept apart from DSP voicing, which also
    /// fires on breathing. `None` when the estimator has no neural model.
    fn neural_voice(&self) -> Option<f32> {
        None
    }
}

/// Zero-latency causal psychoacoustic estimator (active from day 1 across all 6 profiles).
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
        out_transient_sting: &mut f32,
    ) {
        let raw_score = profile.impulse_weight * features.impulse_score
            + profile.hf_flux_weight * features.hf_flux
            + profile.wet_flatness_weight * features.wet_flatness
            + profile.roughness_weight * features.roughness_score
            + profile.burst_density_weight * features.burst_density
            + profile.airflow_weight * features.airflow_score
            + profile.sub_bass_weight * features.sub_bass_impact_score;

        // Extended vocal protection covers male, female, high-pitched laughter (70-800 Hz), and singing
        let raw_speech = (0.58 * features.voicing
            + 0.48 * features.speech_context
            + 0.25 * features.harmonic_comb_ratio)
            .clamp(0.0, 1.0);
        let speech_protect = (raw_speech * profile.vocal_protection).clamp(0.0, 0.96);
        *out_speech_protect = speech_protect;

        let unvoiced_factor = if profile.id == TriggerProfileId::SubBassImpact {
            (1.0 - 0.35 * raw_speech).clamp(0.55, 1.0)
        } else {
            (1.0 - 0.58 * raw_speech).clamp(0.32, 1.0)
        };
        let knee_offset = if profile.id == TriggerProfileId::VoiceCloseMic {
            0.14
        } else {
            0.11
        };
        let gated_score = ((raw_score * unvoiced_factor - knee_offset) / 0.50).clamp(0.0, 1.0);

        let alpha = if gated_score > self.smoothed_activity {
            0.58
        } else {
            0.18
        };
        self.smoothed_activity += alpha * (gated_score - self.smoothed_activity);

        *out_transient_sting = (features.impulse_score.max(features.pre_impulse_score)
            * (1.0 - 0.45 * speech_protect))
            .clamp(0.0, 1.0);

        let mut mean_e = 0.0f32;
        for &e in &features.band_energy {
            mean_e += e;
        }
        mean_e = (mean_e / NUM_ERB_BANDS as f32).max(1e-10);

        for b in 0..NUM_ERB_BANDS {
            let fc = erb.band_centers_hz[b];
            let sens = profile.band_sensitivity[b];
            let rel_band = (features.band_energy[b] / (mean_e * 0.22 + 1e-9))
                .sqrt()
                .clamp(0.35, 1.38);

            let band_speech_shield = if profile.id == TriggerProfileId::SubBassImpact {
                if fc < 160.0 {
                    1.0 - 0.20 * speech_protect
                } else {
                    1.0 - 0.92 * speech_protect
                }
            } else if fc < 2300.0 {
                1.0 - 0.92 * speech_protect
            } else if fc < 3800.0 {
                1.0 - 0.58 * speech_protect
            } else {
                1.0 - 0.20 * speech_protect
            };

            let trig =
                (self.smoothed_activity * sens * rel_band * band_speech_shield).clamp(0.0, 1.0);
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

/// Hop RMS below which the input counts as digital silence (-80 dBFS).
pub const SILENCE_RMS: f32 = 1e-4;
/// Silent hops after which the neural context restarts (~0.5 s at 48 kHz).
pub const SILENCE_RESET_HOPS: u32 = 188;
/// Signal hops over which the neural share fades in after a (re)start (~1 s at 48 kHz).
pub const NEURAL_RAMP_HOPS: f32 = 375.0;

/// Compact fixed-topology causal neural model (`MisoffNetV2`):
/// `44` causal features -> `Linear(44 -> 64) + LayerNorm + SiLU`
/// -> `CausalConv1D(64 -> 64, kernel=3)` + SiLU
/// -> `2 x GroupedGRU(64, groups=2)`
/// -> `34` outputs (`32` ERB band triggers + `speech_shield` + `transient_sting`).
/// ~66k parameters, 0.00 ms extra latency, zero heap allocations in `estimate`.
pub const NEURAL_INPUT_DIM: usize = 44; // 32 log-ERB + 6 macro deltas + 6 psychoacoustic features
pub const NEURAL_HIDDEN_DIM: usize = 64;
pub const NEURAL_GROUPS: usize = 2;
pub const NEURAL_GROUP_DIM: usize = NEURAL_HIDDEN_DIM / NEURAL_GROUPS; // 32
pub const NEURAL_CONV_K: usize = 3;
pub const NEURAL_OUTPUT_DIM: usize = NUM_ERB_BANDS + 2; // 32 band triggers + speech_shield + transient_sting

#[derive(Debug, Clone)]
pub struct GroupedGruWeights {
    // 2 independent GRU groups of width 32: gates [z, r, n] => 3 * 32 = 96 per group
    pub w_ih: [[[f32; NEURAL_GROUP_DIM]; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
    pub w_hh: [[[f32; NEURAL_GROUP_DIM]; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
    pub b_ih: [[f32; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
    pub b_hh: [[f32; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
}

impl Default for GroupedGruWeights {
    fn default() -> Self {
        Self {
            w_ih: [[[0.0; NEURAL_GROUP_DIM]; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
            w_hh: [[[0.0; NEURAL_GROUP_DIM]; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
            b_ih: [[0.0; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
            b_hh: [[0.0; NEURAL_GROUP_DIM * 3]; NEURAL_GROUPS],
        }
    }
}

#[derive(Debug, Clone)]
pub struct MisoffNetV2 {
    pub w_in: [[f32; NEURAL_INPUT_DIM]; NEURAL_HIDDEN_DIM],
    pub b_in: [f32; NEURAL_HIDDEN_DIM],
    pub ln_gamma: [f32; NEURAL_HIDDEN_DIM],
    pub ln_beta: [f32; NEURAL_HIDDEN_DIM],
    /// Causal Conv1D: `[out_ch][in_ch][k]` (k=0 oldest, k=2 newest)
    pub conv_w: [[[f32; NEURAL_CONV_K]; NEURAL_HIDDEN_DIM]; NEURAL_HIDDEN_DIM],
    pub conv_b: [f32; NEURAL_HIDDEN_DIM],
    pub gru1: GroupedGruWeights,
    pub gru2: GroupedGruWeights,
    pub w_out: [[f32; NEURAL_HIDDEN_DIM]; NEURAL_OUTPUT_DIM],
    pub b_out: [f32; NEURAL_OUTPUT_DIM],
}

impl Default for MisoffNetV2 {
    fn default() -> Self {
        Self {
            w_in: [[0.0; NEURAL_INPUT_DIM]; NEURAL_HIDDEN_DIM],
            b_in: [0.0; NEURAL_HIDDEN_DIM],
            ln_gamma: [1.0; NEURAL_HIDDEN_DIM],
            ln_beta: [0.0; NEURAL_HIDDEN_DIM],
            conv_w: [[[0.0; NEURAL_CONV_K]; NEURAL_HIDDEN_DIM]; NEURAL_HIDDEN_DIM],
            conv_b: [0.0; NEURAL_HIDDEN_DIM],
            gru1: GroupedGruWeights::default(),
            gru2: GroupedGruWeights::default(),
            w_out: [[0.0; NEURAL_HIDDEN_DIM]; NEURAL_OUTPUT_DIM],
            b_out: [0.0; NEURAL_OUTPUT_DIM],
        }
    }
}

impl MisoffNetV2 {
    pub const MAGIC: &'static [u8; 8] = b"MISOFFN2";

    fn gru_float_count() -> usize {
        NEURAL_GROUPS * (2 * NEURAL_GROUP_DIM * 3 * NEURAL_GROUP_DIM + 2 * NEURAL_GROUP_DIM * 3)
    }

    pub fn expected_float_count() -> usize {
        NEURAL_HIDDEN_DIM * NEURAL_INPUT_DIM
            + NEURAL_HIDDEN_DIM * 3
            + NEURAL_HIDDEN_DIM * NEURAL_HIDDEN_DIM * NEURAL_CONV_K
            + NEURAL_HIDDEN_DIM
            + 2 * Self::gru_float_count()
            + NEURAL_OUTPUT_DIM * NEURAL_HIDDEN_DIM
            + NEURAL_OUTPUT_DIM
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let expected_bytes = 8 + Self::expected_float_count() * 4;
        if bytes.len() != expected_bytes || &bytes[0..8] != Self::MAGIC {
            return None;
        }
        let mut off = 8usize;
        let mut next_f32 = || -> f32 {
            let arr = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            off += 4;
            let v = f32::from_le_bytes(arr);
            if v.is_finite() {
                v
            } else {
                0.0
            }
        };

        let mut net = Self::default();
        for row in &mut net.w_in {
            for w in row.iter_mut() {
                *w = next_f32();
            }
        }
        for b in &mut net.b_in {
            *b = next_f32();
        }
        for g in &mut net.ln_gamma {
            *g = next_f32();
        }
        for b in &mut net.ln_beta {
            *b = next_f32();
        }
        for oc in &mut net.conv_w {
            for ic in oc.iter_mut() {
                for k in ic.iter_mut() {
                    *k = next_f32();
                }
            }
        }
        for b in &mut net.conv_b {
            *b = next_f32();
        }

        let mut read_gru = |g: &mut GroupedGruWeights| {
            for grp in &mut g.w_ih {
                for row in grp.iter_mut() {
                    for w in row.iter_mut() {
                        *w = next_f32();
                    }
                }
            }
            for grp in &mut g.w_hh {
                for row in grp.iter_mut() {
                    for w in row.iter_mut() {
                        *w = next_f32();
                    }
                }
            }
            for grp in &mut g.b_ih {
                for b in grp.iter_mut() {
                    *b = next_f32();
                }
            }
            for grp in &mut g.b_hh {
                for b in grp.iter_mut() {
                    *b = next_f32();
                }
            }
        };
        read_gru(&mut net.gru1);
        read_gru(&mut net.gru2);

        for row in &mut net.w_out {
            for w in row.iter_mut() {
                *w = next_f32();
            }
        }
        for b in &mut net.b_out {
            *b = next_f32();
        }
        Some(net)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + Self::expected_float_count() * 4);
        out.extend_from_slice(Self::MAGIC);
        let mut push = |v: f32| out.extend_from_slice(&v.to_le_bytes());

        for row in &self.w_in {
            for &w in row {
                push(w);
            }
        }
        for &b in &self.b_in {
            push(b);
        }
        for &g in &self.ln_gamma {
            push(g);
        }
        for &b in &self.ln_beta {
            push(b);
        }
        for oc in &self.conv_w {
            for ic in oc {
                for &k in ic {
                    push(k);
                }
            }
        }
        for &b in &self.conv_b {
            push(b);
        }

        let mut write_gru = |g: &GroupedGruWeights| {
            for grp in &g.w_ih {
                for row in grp {
                    for &w in row {
                        push(w);
                    }
                }
            }
            for grp in &g.w_hh {
                for row in grp {
                    for &w in row {
                        push(w);
                    }
                }
            }
            for grp in &g.b_ih {
                for &b in grp {
                    push(b);
                }
            }
            for grp in &g.b_hh {
                for &b in grp {
                    push(b);
                }
            }
        };
        write_gru(&self.gru1);
        write_gru(&self.gru2);

        for row in &self.w_out {
            for &w in row {
                push(w);
            }
        }
        for &b in &self.b_out {
            push(b);
        }
        out
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn step_grouped_gru(
    w: &GroupedGruWeights,
    input: &[f32; NEURAL_HIDDEN_DIM],
    state: &mut [f32; NEURAL_HIDDEN_DIM],
    out: &mut [f32; NEURAL_HIDDEN_DIM],
) {
    let mut gates_i = [0.0f32; NEURAL_GROUP_DIM * 3];
    let mut gates_h = [0.0f32; NEURAL_GROUP_DIM * 3];

    for g in 0..NEURAL_GROUPS {
        let base = g * NEURAL_GROUP_DIM;
        for row in 0..(NEURAL_GROUP_DIM * 3) {
            let mut ai = w.b_ih[g][row];
            let mut ah = w.b_hh[g][row];
            for c in 0..NEURAL_GROUP_DIM {
                ai += w.w_ih[g][row][c] * input[base + c];
                ah += w.w_hh[g][row][c] * state[base + c];
            }
            gates_i[row] = ai;
            gates_h[row] = ah;
        }
        for u in 0..NEURAL_GROUP_DIM {
            let r = sigmoid(gates_i[u] + gates_h[u]);
            let z = sigmoid(gates_i[NEURAL_GROUP_DIM + u] + gates_h[NEURAL_GROUP_DIM + u]);
            let n = (gates_i[2 * NEURAL_GROUP_DIM + u] + r * gates_h[2 * NEURAL_GROUP_DIM + u])
                .clamp(-10.0, 10.0)
                .tanh();
            let h_next = (1.0 - z) * n + z * state[base + u];
            state[base + u] = h_next;
            out[base + u] = h_next;
        }
    }
}

/// Blends the deterministic psychoacoustic estimator with an optional causal `MisoffNetV2`
/// neural model. Falls back transparently to pure DSP if no weights are loaded.
pub struct HybridNeuralEstimator {
    psycho: PsychoacousticEstimator,
    model: Option<Box<MisoffNetV2>>,
    blend_alpha: f32,
    // Running causal feature normalization for 32 ERB log energies (shared with training)
    normalizer: NeuralFeatureNormalizer,
    // Zero-alloc scratch & recurrent state buffers
    input_vec: [f32; NEURAL_INPUT_DIM],
    lin_out: [f32; NEURAL_HIDDEN_DIM],
    conv_hist: [[f32; NEURAL_HIDDEN_DIM]; NEURAL_CONV_K],
    conv_out: [f32; NEURAL_HIDDEN_DIM],
    gru1_state: [f32; NEURAL_HIDDEN_DIM],
    gru1_out: [f32; NEURAL_HIDDEN_DIM],
    gru2_state: [f32; NEURAL_HIDDEN_DIM],
    gru2_out: [f32; NEURAL_HIDDEN_DIM],
    dsp_triggers: [f32; NUM_ERB_BANDS],
    neural_voice: f32,
    /// Consecutive hops below `SILENCE_RMS`.
    silent_hops: u32,
}

impl HybridNeuralEstimator {
    pub fn new(model: Option<MisoffNetV2>, blend_alpha: f32) -> Self {
        Self {
            psycho: PsychoacousticEstimator::new(),
            model: model.map(Box::new),
            blend_alpha: blend_alpha.clamp(0.0, 1.0),
            normalizer: NeuralFeatureNormalizer::default(),
            input_vec: [0.0; NEURAL_INPUT_DIM],
            lin_out: [0.0; NEURAL_HIDDEN_DIM],
            conv_hist: [[0.0; NEURAL_HIDDEN_DIM]; NEURAL_CONV_K],
            conv_out: [0.0; NEURAL_HIDDEN_DIM],
            gru1_state: [0.0; NEURAL_HIDDEN_DIM],
            gru1_out: [0.0; NEURAL_HIDDEN_DIM],
            gru2_state: [0.0; NEURAL_HIDDEN_DIM],
            gru2_out: [0.0; NEURAL_HIDDEN_DIM],
            dsp_triggers: [0.0; NUM_ERB_BANDS],
            neural_voice: 0.0,
            silent_hops: 0,
        }
    }
}

impl HybridNeuralEstimator {
    fn reset_neural_context(&mut self) {
        self.normalizer.reset();
        self.conv_hist = [[0.0; NEURAL_HIDDEN_DIM]; NEURAL_CONV_K];
        self.gru1_state.fill(0.0);
        self.gru2_state.fill(0.0);
        self.neural_voice = 0.0;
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
        out_transient_sting: &mut f32,
    ) {
        let mut dsp_speech = 0.0f32;
        let mut dsp_sting = 0.0f32;
        self.psycho.estimate(
            features,
            profile,
            erb,
            &mut self.dsp_triggers,
            &mut dsp_speech,
            &mut dsp_sting,
        );

        if self.model.is_none() {
            *out_band_trigger = self.dsp_triggers;
            *out_speech_protect = dsp_speech;
            *out_transient_sting = dsp_sting;
            return;
        }

        // A long digital silence (paused player, idle stream) ends the acoustic context.
        // Left running, the normalizer drifts towards `ln(1e-9)` and the recurrent state
        // settles on "silence", so the first ~1.5 s of audio afterwards reads as a loud
        // broadband onset and is over-attenuated (sounds muffled). Once the pause is long
        // enough, the network restarts exactly as at stream start, which is where every
        // training sequence begins, and stays there until the signal comes back. The DSP
        // state already converges to its start value on its own.
        if features.frame_rms < SILENCE_RMS {
            self.silent_hops = self.silent_hops.saturating_add(1);
            if self.silent_hops >= SILENCE_RESET_HOPS {
                if self.silent_hops == SILENCE_RESET_HOPS {
                    self.reset_neural_context();
                }
                *out_band_trigger = self.dsp_triggers;
                *out_speech_protect = dsp_speech;
                *out_transient_sting = dsp_sting;
                return;
            }
        } else {
            self.silent_hops = 0;
        }
        let Some(net) = &self.model else {
            return;
        };

        // 1. Build 44-dim causal normalized input vector (bit-exact with training)
        self.normalizer
            .build_input_vec(features, &mut self.input_vec);

        // 2. Linear(44 -> 64) + LayerNorm + SiLU
        let mut mean = 0.0f32;
        for h in 0..NEURAL_HIDDEN_DIM {
            let mut acc = net.b_in[h];
            for i in 0..NEURAL_INPUT_DIM {
                acc += net.w_in[h][i] * self.input_vec[i];
            }
            self.lin_out[h] = acc;
            mean += acc;
        }
        mean /= NEURAL_HIDDEN_DIM as f32;
        let mut var = 0.0f32;
        for &v in &self.lin_out {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var / NEURAL_HIDDEN_DIM as f32 + 1e-5).sqrt();
        for h in 0..NEURAL_HIDDEN_DIM {
            let norm = (self.lin_out[h] - mean) * inv_std * net.ln_gamma[h] + net.ln_beta[h];
            self.lin_out[h] = silu(norm);
        }

        // 3. Causal Conv1D (k=3) + SiLU
        self.conv_hist[0] = self.conv_hist[1];
        self.conv_hist[1] = self.conv_hist[2];
        self.conv_hist[2] = self.lin_out;
        for oc in 0..NEURAL_HIDDEN_DIM {
            let mut acc = net.conv_b[oc];
            for ic in 0..NEURAL_HIDDEN_DIM {
                let w = &net.conv_w[oc][ic];
                acc += w[0] * self.conv_hist[0][ic]
                    + w[1] * self.conv_hist[1][ic]
                    + w[2] * self.conv_hist[2][ic];
            }
            self.conv_out[oc] = silu(acc);
        }

        // 4. Two stacked Grouped-GRU(64, groups=2) layers (channel-shuffled between layers)
        step_grouped_gru(
            &net.gru1,
            &self.conv_out,
            &mut self.gru1_state,
            &mut self.gru1_out,
        );
        // Interleave groups so gru2 mixes information across both groups
        let mut shuffled = [0.0f32; NEURAL_HIDDEN_DIM];
        for i in 0..NEURAL_GROUP_DIM {
            shuffled[i] = self.gru1_out[i * 2];
            shuffled[NEURAL_GROUP_DIM + i] = self.gru1_out[i * 2 + 1];
        }
        step_grouped_gru(
            &net.gru2,
            &shuffled,
            &mut self.gru2_state,
            &mut self.gru2_out,
        );

        // 5. Output heads blended cleanly with psychoacoustic estimator
        // The network starts cold (no level statistics, empty recurrent state) and over-attenuates
        // its first second of audio. Its share fades in over NEURAL_RAMP_HOPS of signal, with the
        // DSP estimator carrying the relief meanwhile.
        let ramp = (self.normalizer.frames() as f32 / NEURAL_RAMP_HOPS).min(1.0);
        let alpha = self.blend_alpha * ramp;
        for b in 0..NUM_ERB_BANDS {
            let mut logit = net.b_out[b];
            for h in 0..NEURAL_HIDDEN_DIM {
                logit += net.w_out[b][h] * self.gru2_out[h];
            }
            let nn_trig = sigmoid(logit) * profile.band_sensitivity[b].min(1.0);
            out_band_trigger[b] =
                ((1.0 - alpha) * self.dsp_triggers[b] + alpha * nn_trig).clamp(0.0, 1.0);
        }

        let mut sp_logit = net.b_out[NUM_ERB_BANDS];
        let mut st_logit = net.b_out[NUM_ERB_BANDS + 1];
        for h in 0..NEURAL_HIDDEN_DIM {
            sp_logit += net.w_out[NUM_ERB_BANDS][h] * self.gru2_out[h];
            st_logit += net.w_out[NUM_ERB_BANDS + 1][h] * self.gru2_out[h];
        }
        self.neural_voice = sigmoid(sp_logit);
        *out_speech_protect =
            ((1.0 - alpha) * dsp_speech + alpha * self.neural_voice).clamp(0.0, 0.96);
        *out_transient_sting =
            ((1.0 - alpha) * dsp_sting + alpha * sigmoid(st_logit)).clamp(0.0, 1.0);
    }

    fn reset(&mut self) {
        self.psycho.reset();
        self.reset_neural_context();
        self.silent_hops = 0;
    }

    fn neural_voice(&self) -> Option<f32> {
        // A zero blend means the user asked for DSP decisions only.
        (self.model.is_some() && self.blend_alpha > 0.0).then_some(self.neural_voice)
    }

    fn name(&self) -> &'static str {
        if self.model.is_some() {
            "HybridNeuralEstimator(MisoffNetV2)"
        } else {
            "HybridNeuralEstimator(DSP-Fallback)"
        }
    }
}
