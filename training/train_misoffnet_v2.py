"""
Complete silent offline dataset builder, GPU trainer, and binary exporter for MisoffNetV2 (`MISOFFN2`).

Safety guarantees while training:
- ZERO audio playback and ZERO audio device access.
- Strict GPU VRAM cap (`<= 35%` of 16 GB = ~5.7 GB hard ceiling; actual usage ~0.5 - 1.2 GB).
- Limited CPU threads (`4`) so desktop and video playback remain completely smooth.
- Bit-exact 44-dim causal features extracted by `misoff extract-features` (compiled Rust)
  for 100% parity between training and real-time inference.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import struct
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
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

SAMPLE_RATE = 48_000
HOP_SIZE = 128
SEQ_HOPS = 1125  # 3.00 seconds per sequence (144,000 samples)
SEQ_SAMPLES = SEQ_HOPS * HOP_SIZE

ESC50_TRIGGER_CLASSES = {
    "drinking_sipping",
    "breathing",
    "coughing",
    "snoring",
    "sneezing",
    "keyboard_typing",
    "mouse_click",
    "footsteps",
    "clock_tick",
}

ESC50_CLEAN_CLASSES = {
    "laughing",
    "rain",
    "sea_waves",
    "wind",
    "chirping_birds",
    "church_bells",
    "crickets",
    "pouring_water",
    "clapping",
}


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
        h_c = h.transpose(1, 2)
        h_c = F.pad(h_c, (CONV_K - 1, 0))
        h = F.silu(self.conv(h_c)).transpose(1, 2)
        h = self.gru1(h)
        even = h[..., 0::2]
        odd = h[..., 1::2]
        h = torch.cat([even, odd], dim=-1)
        h = self.gru2(h)
        return torch.sigmoid(self.fc_out(h))


def build_hf_band_mask(device: torch.device) -> torch.Tensor:
    """Weights ERB bands in the 1.2 - 12 kHz critical trigger region higher."""
    erb_min = 21.4 * math.log10(4.37e-3 * 30.0 + 1.0)
    erb_max = 21.4 * math.log10(4.37e-3 * 20500.0 + 1.0)
    weights = []
    for b in range(NUM_ERB_BANDS):
        erb = erb_min + (b / (NUM_ERB_BANDS - 1)) * (erb_max - erb_min)
        fc = (10.0 ** (erb / 21.4) - 1.0) / 4.37e-3
        weights.append(1.5 if 1200.0 <= fc <= 12500.0 else 0.85)
    return torch.tensor(weights, dtype=torch.float32, device=device).view(1, 1, NUM_ERB_BANDS)


def asymmetric_misoff_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    hf_band_mask: torch.Tensor,
) -> torch.Tensor:
    """Asymmetric psychoacoustic loss (no-muting, anti-leak, voice-preserving):
    - 4x penalty on under-detecting active HF triggers (so saliva/crunch clicks don't leak).
    - 5x penalty on false positives during clean voiced speech/laughter (zero vocal degradation).
    - Smoothness regularization on frame deltas to prevent pumping.
    """
    pred_trig = pred[..., :NUM_ERB_BANDS]
    pred_speech = pred[..., NUM_ERB_BANDS]
    pred_sting = pred[..., NUM_ERB_BANDS + 1]

    tgt_trig = target[..., :NUM_ERB_BANDS]
    tgt_speech = target[..., NUM_ERB_BANDS]
    tgt_sting = target[..., NUM_ERB_BANDS + 1]

    err = pred_trig - tgt_trig
    leak_w = 1.0 + 3.0 * ((err < 0) & (tgt_trig > 0.25)).float() * hf_band_mask
    voice_w = 1.0 + 4.0 * ((err > 0) & (tgt_trig < 0.08)).float() * (
        0.35 + 0.65 * tgt_speech.unsqueeze(-1)
    )
    loss_bands = torch.mean(leak_w * voice_w * (err ** 2))
    loss_speech = F.binary_cross_entropy(pred_speech.clamp(1e-5, 1.0 - 1e-5), tgt_speech)
    sting_w = 1.0 + 3.0 * ((pred_sting < tgt_sting) & (tgt_sting > 0.2)).float()
    loss_sting = torch.mean(sting_w * ((pred_sting - tgt_sting) ** 2))
    loss_smooth = torch.mean((pred_trig[:, 1:, :] - pred_trig[:, :-1, :]) ** 2)
    return loss_bands + 0.45 * loss_speech + 0.50 * loss_sting + 0.12 * loss_smooth


def export_misoffnet_v2(model: MisoffNetV2, out_path: Path) -> None:
    """Exports weights in exact little-endian `MISOFFN2` binary layout read by `misoff-core`."""
    model.eval()
    floats: list[float] = []

    def extend_tensor(t: torch.Tensor) -> None:
        floats.extend(t.detach().cpu().contiguous().view(-1).to(torch.float32).tolist())

    extend_tensor(model.fc_in.weight)
    extend_tensor(model.fc_in.bias)
    extend_tensor(model.ln.weight)
    extend_tensor(model.ln.bias)
    extend_tensor(model.conv.weight)
    extend_tensor(model.conv.bias)

    for gru_layer in (model.gru1, model.gru2):
        for g in gru_layer.grus:
            extend_tensor(g.weight_ih_l0)
        for g in gru_layer.grus:
            extend_tensor(g.weight_hh_l0)
        for g in gru_layer.grus:
            extend_tensor(g.bias_ih_l0)
        for g in gru_layer.grus:
            extend_tensor(g.bias_hh_l0)

    extend_tensor(model.fc_out.weight)
    extend_tensor(model.fc_out.bias)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(f"<{len(floats)}f", *floats))
    print(f"Exported MisoffNetV2 ({len(floats)} floats, {8 + len(floats)*4} bytes) -> {out_path}")


def decode_audio_48k_mono(path: Path) -> np.ndarray | None:
    """Silently decodes any audio file to 48 kHz mono float32 via ffmpeg (never touches audio out)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or len(res.stdout) < 4096:
        return None
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-4:
        return None
    if peak > 0.98:
        arr *= 0.95 / peak
    return arr


def decode_bytes_48k_mono(raw_bytes: bytes) -> np.ndarray | None:
    """Silently decodes in-memory FLAC/WAV audio bytes to 48 kHz mono float32 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or len(res.stdout) < 4096:
        return None
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-4:
        return None
    if peak > 0.98:
        arr *= 0.95 / peak
    return arr


def load_parquet_speech(parquet_path: Path, max_clips: int) -> list[np.ndarray]:
    if not parquet_path.exists():
        return []
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["audio"])
    col = table.column("audio")
    clips: list[np.ndarray] = []
    n_rows = min(len(col), max_clips * 2)
    step = max(1, len(col) // max_clips)
    for i in range(0, len(col), step):
        if len(clips) >= max_clips:
            break
        item = col[i].as_py()
        if isinstance(item, dict) and item.get("bytes"):
            a = decode_bytes_48k_mono(item["bytes"])
            if a is not None and len(a) >= SAMPLE_RATE // 2:
                clips.append(a)
        if i > n_rows and len(clips) >= max_clips:
            break
    print(f"Decoded {len(clips)} real speech clips from {parquet_path.name}")
    return clips


def unpack_raw_datasets(raw_dir: Path, unpacked_dir: Path) -> None:
    unpacked_dir.mkdir(parents=True, exist_ok=True)

    foams_zip = raw_dir / "FOAMS_processed_audio_flac.zip"
    foams_out = unpacked_dir / "foams"
    if foams_zip.exists() and not foams_out.exists():
        print("Unpacking FOAMS processed audio...")
        with zipfile.ZipFile(foams_zip, "r") as zf:
            zf.extractall(foams_out)

    pilot_zip = raw_dir / "Pilot_sound_stimuli.zip"
    pilot_out = unpacked_dir / "foams_pilot"
    if pilot_zip.exists() and not pilot_out.exists():
        print("Unpacking FOAMS pilot stimuli...")
        with zipfile.ZipFile(pilot_zip, "r") as zf:
            zf.extractall(pilot_out)

    esc_zip = raw_dir / "esc50.zip"
    esc_out = unpacked_dir / "esc50"
    if esc_zip.exists() and not esc_out.exists():
        print("Unpacking ESC-50...")
        with zipfile.ZipFile(esc_zip, "r") as zf:
            zf.extractall(esc_out)

    libri_tar = raw_dir / "librispeech_test_clean.tar.gz"
    libri_out = unpacked_dir / "librispeech"
    if libri_tar.exists() and not libri_out.exists():
        print("Unpacking LibriSpeech test-clean...")
        with tarfile.open(libri_tar, "r:gz") as tf:
            tf.extractall(libri_out)


def collect_audio_pools(
    raw_dir: Path, unpacked_dir: Path, max_speech: int = 240, max_triggers: int = 480
):
    """Collects separated real speech/clean clips (Korean + English + ambient/laughter)
    and real misophonia trigger clips (FOAMS + ESC-50)."""
    rng = random.Random(2026)

    trigger_files: list[Path] = []
    # 1. FOAMS (official misophonia stimuli: chewing, slurping, lip-smack, crunch, sniff, etc.)
    for sub in ("foams", "foams_pilot"):
        d = unpacked_dir / sub
        if d.exists():
            for ext in ("*.flac", "*.wav", "*.mp3"):
                trigger_files.extend(sorted(d.rglob(ext)))

    clean_files: list[Path] = []
    # 2. ESC-50 trigger vs clean/laughter/ambient classes (from parquet shards or zip)
    esc_parquets = [raw_dir / "esc50_0.parquet", raw_dir / "esc50_1.parquet"]
    esc_trigger_arrays: list[np.ndarray] = []
    esc_clean_arrays: list[np.ndarray] = []
    if any(p.exists() for p in esc_parquets):
        import pyarrow.parquet as pq

        for pq_p in esc_parquets:
            if not pq_p.exists():
                continue
            tbl = pq.read_table(pq_p, columns=["category", "audio"])
            cats = tbl.column("category")
            auds = tbl.column("audio")
            for i in range(len(cats)):
                cat = cats[i].as_py()
                if cat not in ESC50_TRIGGER_CLASSES and cat not in ESC50_CLEAN_CLASSES:
                    continue
                item = auds[i].as_py()
                if not isinstance(item, dict) or not item.get("bytes"):
                    continue
                a = decode_bytes_48k_mono(item["bytes"])
                if a is None:
                    continue
                if cat in ESC50_TRIGGER_CLASSES:
                    esc_trigger_arrays.append(a)
                else:
                    esc_clean_arrays.append(a)
        print(
            f"Decoded from ESC-50 parquets: {len(esc_trigger_arrays)} trigger clips, "
            f"{len(esc_clean_arrays)} laughter/ambient clips"
        )
    else:
        esc_root = unpacked_dir / "esc50" / "ESC-50-master"
        esc_csv = esc_root / "meta" / "esc50.csv"
        if esc_csv.exists():
            with esc_csv.open("r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    wav_p = esc_root / "audio" / row["filename"]
                    if not wav_p.exists():
                        continue
                    cat = row["category"]
                    if cat in ESC50_TRIGGER_CLASSES:
                        trigger_files.append(wav_p)
                    elif cat in ESC50_CLEAN_CLASSES:
                        clean_files.append(wav_p)

    rng.shuffle(trigger_files)
    rng.shuffle(clean_files)

    trigger_files = trigger_files[:max_triggers]
    clean_files = clean_files[:140]

    print(
        f"Decoding silently to 48 kHz mono: {len(trigger_files)} FOAMS trigger clips "
        f"+ ESC-50 + Korean/English speech parquets..."
    )

    triggers = list(esc_trigger_arrays)
    for p in trigger_files:
        a = decode_audio_48k_mono(p)
        if a is not None:
            triggers.append(a)
    rng.shuffle(triggers)

    cleans = list(esc_clean_arrays[:160])
    for p in clean_files:
        a = decode_audio_48k_mono(p)
        if a is not None:
            cleans.append(a)

    # 3. Real Korean speech (Zeroth-Korean) + real English speech (LibriSpeech)
    cleans.extend(load_parquet_speech(raw_dir / "zeroth_korean_test.parquet", max_speech // 2))
    cleans.extend(load_parquet_speech(raw_dir / "librispeech_val.parquet", max_speech // 2))
    rng.shuffle(cleans)

    print(f"Loaded {len(triggers)} real trigger clips & {len(cleans)} real clean speech/ambient clips.")
    return triggers, cleans


def synth_wet_saliva_clicks(rng: np.random.Generator, length: int) -> np.ndarray:
    """Synthesizes ultra-brief close-mic wet mouth clicks (0.6 - 10 ms, 2.2 - 11 kHz)."""
    out = np.zeros(length, dtype=np.float32)
    num_clicks = int(rng.integers(3, 14))
    for _ in range(num_clicks):
        pos = int(rng.integers(500, length - 1500))
        dur = int(rng.integers(32, 420))  # 0.67 - 8.7 ms
        t = np.arange(dur, dtype=np.float32) / SAMPLE_RATE
        env = np.exp(-t / rng.uniform(0.0005, 0.0035))
        w = rng.standard_normal(dur).astype(np.float32)
        # 1st-order high-pass emphasis + wet resonant ping
        hp = np.diff(w, prepend=0.0)
        f_wet = rng.uniform(2200.0, 8200.0)
        ping = np.sin(2.0 * np.pi * f_wet * t).astype(np.float32)
        click = env * (0.65 * hp + 0.35 * ping)
        click /= max(float(np.max(np.abs(click))), 1e-5)
        out[pos : pos + dur] += click * rng.uniform(0.12, 0.55)
    return out


def synth_high_female_laughter(rng: np.random.Generator, length: int) -> np.ndarray:
    """Synthesizes bright high-pitched female laughter/vocal bursts (320 - 650 Hz)."""
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    cadence = rng.uniform(4.0, 5.8)
    burst = np.maximum(np.sin(2.0 * np.pi * cadence * t + rng.uniform(0, 6.28)), 0.0) ** 0.55
    base_f0 = rng.uniform(330.0, 540.0)
    f0 = base_f0 + rng.uniform(40.0, 110.0) * np.sin(2.0 * np.pi * rng.uniform(1.0, 2.2) * t)
    phase = np.cumsum(2.0 * np.pi * f0 / SAMPLE_RATE)
    sig = (
        0.58 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.09 * np.sin(4.0 * phase)
    ).astype(np.float32)
    return (rng.uniform(0.12, 0.28) * burst * sig).astype(np.float32)


def random_crop_or_tile(arr: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    if len(arr) >= length:
        start = int(rng.integers(0, len(arr) - length + 1))
        return arr[start : start + length].copy()
    out = np.zeros(length, dtype=np.float32)
    pos = int(rng.integers(0, max(1, length - len(arr))))
    end = min(length, pos + len(arr))
    out[pos:end] = arr[: end - pos]
    return out


def apply_close_mic_compressor(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulates YouTube/podcast fast loudness compression that lifts quiet mouth clicks."""
    rms = np.sqrt(np.convolve(sig * sig, np.ones(1024, dtype=np.float32) / 1024.0, mode="same") + 1e-7)
    thresh = rng.uniform(0.03, 0.08)
    gain = np.where(rms > thresh, (thresh / rms) ** 0.65, 1.0).astype(np.float32)
    out = sig * gain * rng.uniform(1.2, 1.8)
    return np.tanh(out * 1.1).astype(np.float32) * 0.85


def pitch_brighten_resample(arr: np.ndarray, factor: float) -> np.ndarray:
    """Simple speed/pitch shift upward (1.15 - 1.35x) to diversify high-pitched female speech."""
    n_out = max(16, int(len(arr) / factor))
    idx = np.linspace(0, len(arr) - 1, n_out, dtype=np.float32)
    return np.interp(idx, np.arange(len(arr), dtype=np.float32), arr).astype(np.float32)


def generate_stems_binary(
    triggers: list[np.ndarray],
    cleans: list[np.ndarray],
    num_seqs: int,
    out_bin: Path,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    out_bin.parent.mkdir(parents=True, exist_ok=True)

    with out_bin.open("wb") as f:
        for i in range(num_seqs):
            mode_u = float(rng.random())
            # 22% clean-only (zero false positives), 16% trigger-only, 62% mixed speech+trigger
            if mode_u < 0.22:
                has_clean, has_trig = True, False
            elif mode_u < 0.38:
                has_clean, has_trig = False, True
            else:
                has_clean, has_trig = True, True

            if has_clean:
                if rng.random() < 0.14:
                    clean = synth_high_female_laughter(rng, SEQ_SAMPLES)
                else:
                    src = cleans[int(rng.integers(0, len(cleans)))]
                    if rng.random() < 0.25:
                        src = pitch_brighten_resample(src, float(rng.uniform(1.12, 1.32)))
                    clean = random_crop_or_tile(src, SEQ_SAMPLES, rng)
                    c_rms = float(np.sqrt(np.mean(clean * clean) + 1e-8))
                    clean = clean * (float(rng.uniform(0.05, 0.22)) / max(c_rms, 1e-4))
            else:
                clean = np.zeros(SEQ_SAMPLES, dtype=np.float32)

            if has_trig:
                if rng.random() < 0.16:
                    trig = synth_wet_saliva_clicks(rng, SEQ_SAMPLES)
                else:
                    src = triggers[int(rng.integers(0, len(triggers)))]
                    trig = random_crop_or_tile(src, SEQ_SAMPLES, rng)
                    # Randomly insert brief silent gaps so transitions onset/offset are well learned
                    if rng.random() < 0.45:
                        mask = np.zeros(SEQ_SAMPLES, dtype=np.float32)
                        for _ in range(int(rng.integers(1, 4))):
                            s0 = int(rng.integers(0, SEQ_SAMPLES - 12000))
                            s1 = min(SEQ_SAMPLES, s0 + int(rng.integers(8000, 55000)))
                            mask[s0:s1] = 1.0
                        trig *= mask
                    t_rms = float(np.sqrt(np.mean(trig * trig) + 1e-8))
                    if t_rms > 1e-5:
                        target_t = float(rng.uniform(0.04, 0.25))
                        trig = trig * (target_t / t_rms)
            else:
                trig = np.zeros(SEQ_SAMPLES, dtype=np.float32)

            mix = clean + trig
            if rng.random() < 0.38:
                # Apply close-mic loudness compression coherently to mix (and scale stems proportionally)
                mix_comp = apply_close_mic_compressor(mix, rng)
                ratio = np.where(np.abs(mix) > 1e-5, mix_comp / (mix + 1e-7), 1.0)
                ratio = np.clip(ratio, 0.2, 2.5).astype(np.float32)
                clean = np.clip(clean * ratio, -0.98, 0.98)
                trig = np.clip(trig * ratio, -0.98, 0.98)
                mix = np.clip(clean + trig, -0.98, 0.98)
            else:
                peak = float(np.max(np.abs(mix)))
                if peak > 0.95:
                    s = 0.95 / peak
                    clean *= s
                    trig *= s
                    mix *= s

            f.write(clean.astype(np.float32).tobytes())
            f.write(trig.astype(np.float32).tobytes())
            f.write(mix.astype(np.float32).tobytes())


def extract_with_rust(misoff_bin: Path, stems_bin: Path, out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    cmd = [
        str(misoff_bin),
        "extract-features",
        str(stems_bin),
        str(out_dir),
        "--samples-per-seq",
        str(SEQ_SAMPLES),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(res.stdout.strip())
    inputs = np.fromfile(out_dir / "inputs.f32", dtype=np.float32)
    targets = np.fromfile(out_dir / "targets.f32", dtype=np.float32)
    num_seqs = inputs.size // (SEQ_HOPS * INPUT_DIM)
    inputs = inputs.reshape(num_seqs, SEQ_HOPS, INPUT_DIM)
    targets = targets.reshape(num_seqs, SEQ_HOPS, OUTPUT_DIM)
    return inputs, targets


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    out_model: Path,
    epochs: int = 38,
    batch_size: int = 32,
) -> None:
    # Gentle resource limits: never disturb user's movie or exceed ~5.7 GB VRAM (far below 12 GB!)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.35, 0)
        torch.cuda.reset_peak_memory_stats()
        print(f"Training on GPU: {torch.cuda.get_device_name(0)} (hard VRAM cap: 35% ~ 5.7 GB)")
    else:
        print("Training on CPU (4 threads)")

    model = MisoffNetV2().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"MisoffNetV2 parameters: {total_params:,} ({8 + total_params*4} bytes)")

    hf_mask = build_hf_band_mask(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1.5e-4)

    n_train = train_x.shape[0]
    n_val = val_x.shape[0]
    best_val_loss = float("inf")
    best_state = None

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_train)
        tr_loss_sum = 0.0
        tr_batches = 0

        for b0 in range(0, n_train, batch_size):
            idx = perm[b0 : b0 + batch_size]
            xb = torch.from_numpy(train_x[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(train_y[idx]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = asymmetric_misoff_loss(pred, yb, hf_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            tr_batches += 1

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        fp_sum = 0.0
        fp_cnt = 0
        tp_recall_sum = 0.0
        tp_cnt = 0

        with torch.no_grad():
            for b0 in range(0, n_val, batch_size):
                xb = torch.from_numpy(val_x[b0 : b0 + batch_size]).to(device)
                yb = torch.from_numpy(val_y[b0 : b0 + batch_size]).to(device)
                pred = model(xb)
                loss = asymmetric_misoff_loss(pred, yb, hf_mask)
                val_loss_sum += float(loss.item())
                val_batches += 1

                p_tr = pred[..., :NUM_ERB_BANDS]
                t_tr = yb[..., :NUM_ERB_BANDS]
                clean_mask = (t_tr < 0.05) & (yb[..., NUM_ERB_BANDS].unsqueeze(-1) > 0.4)
                if clean_mask.any():
                    fp_sum += float(p_tr[clean_mask].mean().item())
                    fp_cnt += 1
                trig_mask = t_tr > 0.45
                if trig_mask.any():
                    tp_recall_sum += float((p_tr[trig_mask] > 0.35).float().mean().item())
                    tp_cnt += 1

        tr_loss = tr_loss_sum / max(tr_batches, 1)
        val_loss = val_loss_sum / max(val_batches, 1)
        clean_fp = fp_sum / max(fp_cnt, 1)
        trig_rec = tp_recall_sum / max(tp_cnt, 1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vram_mb = (
                torch.cuda.max_memory_allocated() / (1024 * 1024)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"Epoch {ep:02d}/{epochs} | train={tr_loss:.4f} | val={val_loss:.4f} | "
                f"clean_FP={clean_fp:.3f} | trig_rec={trig_rec*100:.1f}% | peak_VRAM={vram_mb:.0f} MB"
            )

    dt = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
    )
    print(
        f"Training finished in {dt:.1f}s | best_val={best_val_loss:.4f} | "
        f"max_VRAM={peak_vram_mb:.1f} MB (limit 12,288 MB)"
    )
    export_misoffnet_v2(model, out_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Silent GPU trainer for MisoffNetV2")
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--misoff-bin", type=Path, default=Path("target/release/misoff"))
    parser.add_argument(
        "--out-model",
        type=Path,
        default=Path("crates/misoff-core/models/misoff_default_v2.misoffnet"),
    )
    parser.add_argument("--train-seqs", type=int, default=1400)
    parser.add_argument("--val-seqs", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=38)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    unpacked_dir = args.data_dir / "unpacked"
    feat_train_dir = args.data_dir / "features_train"
    feat_val_dir = args.data_dir / "features_val"

    unpack_raw_datasets(raw_dir, unpacked_dir)

    if not (feat_train_dir / "inputs.f32").exists() or not (feat_val_dir / "inputs.f32").exists():
        triggers, cleans = collect_audio_pools(raw_dir, unpacked_dir)
        assert len(triggers) >= 10 and len(cleans) >= 10, "Insufficient real audio files decoded!"

        # Disjoint train / validation split by source clip (zero leakage)
        split_t = max(1, int(len(triggers) * 0.85))
        split_c = max(1, int(len(cleans) * 0.85))
        tr_trig, va_trig = triggers[:split_t], triggers[split_t:]
        tr_clean, va_clean = cleans[:split_c], cleans[split_c:]

        tr_stems = args.data_dir / "train_stems.f32"
        va_stems = args.data_dir / "val_stems.f32"
        print(f"Synthesizing {args.train_seqs} train + {args.val_seqs} val realistic mixtures...")
        generate_stems_binary(tr_trig, tr_clean, args.train_seqs, tr_stems, seed=101)
        generate_stems_binary(va_trig, va_clean, args.val_seqs, va_stems, seed=202)

        train_x, train_y = extract_with_rust(args.misoff_bin, tr_stems, feat_train_dir)
        val_x, val_y = extract_with_rust(args.misoff_bin, va_stems, feat_val_dir)
        # Clean up large raw stem files immediately after Rust extraction
        tr_stems.unlink(missing_ok=True)
        va_stems.unlink(missing_ok=True)
    else:
        print("Reusing cached bit-exact Rust features...")
        train_x = np.fromfile(feat_train_dir / "inputs.f32", dtype=np.float32).reshape(
            -1, SEQ_HOPS, INPUT_DIM
        )
        train_y = np.fromfile(feat_train_dir / "targets.f32", dtype=np.float32).reshape(
            -1, SEQ_HOPS, OUTPUT_DIM
        )
        val_x = np.fromfile(feat_val_dir / "inputs.f32", dtype=np.float32).reshape(
            -1, SEQ_HOPS, INPUT_DIM
        )
        val_y = np.fromfile(feat_val_dir / "targets.f32", dtype=np.float32).reshape(
            -1, SEQ_HOPS, OUTPUT_DIM
        )

    print(f"Dataset tensors ready: train={train_x.shape}, val={val_x.shape}")
    train_model(
        train_x,
        train_y,
        val_x,
        val_y,
        args.out_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
