"""
Offline PyTorch GPU training & binary exporter for MisoffNetV2 (`MISOFFN2`).

Matches the exact causal zero-alloc topology in `crates/misoff-core/src/estimator.rs`:
  Input(44) -> Linear(44, 64) + LayerNorm + SiLU
            -> CausalConv1D(64, 64, k=3) + SiLU
            -> GroupedGRU(64, groups=2) -> ChannelShuffle -> GroupedGRU(64, groups=2)
            -> Linear(64, 34) [32 ERB triggers + speech_shield + transient_sting]

Key design rule:
  The target waveform NEVER mutes triggers to zero; it preserves the naturalness floor
  while heavily penalizing high-frequency trigger leakage (2-12 kHz) and vocal degradation
  (150-4500 Hz).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"MISOFFN2"
INPUT_DIM = 44
HIDDEN_DIM = 64
GROUPS = 2
GROUP_DIM = HIDDEN_DIM // GROUPS  # 32
CONV_K = 3
NUM_ERB_BANDS = 32
OUTPUT_DIM = NUM_ERB_BANDS + 2  # 34


class GroupedGRU(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM, groups: int = GROUPS):
        super().__init__()
        assert hidden_dim % groups == 0
        self.groups = groups
        self.group_dim = hidden_dim // groups
        self.grus = nn.ModuleList(
            [nn.GRU(self.group_dim, self.group_dim, batch_first=True) for _ in range(groups)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, hidden_dim]
        chunks = torch.chunk(x, self.groups, dim=-1)
        outs = [gru(c)[0] for gru, c in zip(self.grus, chunks)]
        return torch.cat(outs, dim=-1)


class MisoffNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_in = nn.Linear(INPUT_DIM, HIDDEN_DIM)
        self.ln = nn.LayerNorm(HIDDEN_DIM)
        self.conv = nn.Conv1d(HIDDEN_DIM, HIDDEN_DIM, kernel_size=CONV_K, padding=0)
        self.gru1 = GroupedGRU(HIDDEN_DIM, GROUPS)
        self.gru2 = GroupedGRU(HIDDEN_DIM, GROUPS)
        self.fc_out = nn.Linear(HIDDEN_DIM, OUTPUT_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 44]
        h = F.silu(self.ln(self.fc_in(x)))
        # Causal left-padding of (CONV_K - 1) frames -> 0 ms lookahead
        h_c = h.transpose(1, 2)
        h_c = F.pad(h_c, (CONV_K - 1, 0))
        h = F.silu(self.conv(h_c)).transpose(1, 2)
        h = self.gru1(h)
        # Channel shuffle across groups (matches Rust `estimator.rs` interleave)
        even = h[..., 0::2]
        odd = h[..., 1::2]
        h = torch.cat([even, odd], dim=-1)
        h = self.gru2(h)
        return torch.sigmoid(self.fc_out(h))


def asymmetric_misoff_loss(
    pred: torch.Tensor,
    target_band_triggers: torch.Tensor,
    target_speech_mask: torch.Tensor,
    target_sting: torch.Tensor,
    hf_band_mask: torch.Tensor,
) -> torch.Tensor:
    """Asymmetric psychoacoustic loss:
    - 4x penalty on under-detecting HF triggers (2 - 12 kHz) so clicks never leak.
    - 5x penalty on false-positive triggering during clean voiced speech/laughter.
    - Smoothness regularization on frame-to-frame deltas to prevent pumping.
    """
    pred_trig = pred[..., :NUM_ERB_BANDS]
    pred_speech = pred[..., NUM_ERB_BANDS]
    pred_sting = pred[..., NUM_ERB_BANDS + 1]

    err = pred_trig - target_band_triggers
    # Under-suppression of active triggers (err < 0 where target > 0.3)
    leak_weight = 1.0 + 3.0 * ((err < 0) & (target_band_triggers > 0.3)).float() * hf_band_mask
    # False triggering on clean speech (err > 0 where target_speech > 0.5 and target_trig < 0.1)
    voice_guard_weight = (
        1.0
        + 4.0
        * ((err > 0) & (target_band_triggers < 0.1)).float()
        * target_speech_mask.unsqueeze(-1)
    )
    loss_bands = torch.mean(leak_weight * voice_guard_weight * (err ** 2))
    loss_speech = F.binary_cross_entropy(pred_speech.clamp(1e-5, 1.0 - 1e-5), target_speech_mask)
    loss_sting = F.mse_loss(pred_sting, target_sting)
    loss_smooth = torch.mean((pred_trig[:, 1:, :] - pred_trig[:, :-1, :]) ** 2)
    return loss_bands + 0.5 * loss_speech + 0.4 * loss_sting + 0.15 * loss_smooth


def export_misoffnet_v2(model: MisoffNetV2, out_path: Path) -> None:
    """Exports weights in exact little-endian `MISOFFN2` binary layout read by `misoff-core`."""
    model.eval()
    floats: list[float] = []

    def extend_tensor(t: torch.Tensor) -> None:
        floats.extend(t.detach().cpu().contiguous().view(-1).to(torch.float32).tolist())

    extend_tensor(model.fc_in.weight)  # [64, 44]
    extend_tensor(model.fc_in.bias)    # [64]
    extend_tensor(model.ln.weight)     # [64]
    extend_tensor(model.ln.bias)       # [64]
    extend_tensor(model.conv.weight)   # [64, 64, 3]
    extend_tensor(model.conv.bias)     # [64]

    for gru_layer in (model.gru1, model.gru2):
        # PyTorch GRU gate order is [r, z, n], matching `step_grouped_gru` in Rust!
        for g in gru_layer.grus:
            extend_tensor(g.weight_ih_l0)  # [96, 32]
        for g in gru_layer.grus:
            extend_tensor(g.weight_hh_l0)  # [96, 32]
        for g in gru_layer.grus:
            extend_tensor(g.bias_ih_l0)    # [96]
        for g in gru_layer.grus:
            extend_tensor(g.bias_hh_l0)    # [96]

    extend_tensor(model.fc_out.weight)  # [34, 64]
    extend_tensor(model.fc_out.bias)    # [34]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(f"<{len(floats)}f", *floats))
    print(f"Exported MisoffNetV2 ({len(floats)} params, {8 + len(floats)*4} bytes) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/export causal MisoffNetV2 weights")
    parser.add_argument("--export-init", type=Path, help="Export an initialized .misoffnet smoke file")
    args = parser.parse_args()

    model = MisoffNetV2()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"MisoffNetV2 parameter count: {total_params:,}")
    if args.export_init:
        export_misoffnet_v2(model, args.export_init)


if __name__ == "__main__":
    main()
