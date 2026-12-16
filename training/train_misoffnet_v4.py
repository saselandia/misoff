"""MisoffNetV4: refine V3 on wet mouth clicks inside real speech and over music.

Same causal architecture and MISOFFN2 runtime format as V3, so V4 is a drop-in
candidate and V3 stays the fallback. Silent: no audio is ever played.
Run from the repository root:

    training/.venv/bin/python training/train_misoffnet_v4.py prepare
    training/.venv/bin/python training/train_misoffnet_v4.py train

The engine binaries are copied to training/data/v4/bin before preparation, so
features and gates stay bit-exact even if the working tree is rebuilt meanwhile.
"""
import ctypes as c
import itertools
import json
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import train_misoffnet_v2 as base
from long_v3 import read_train, save, SHARDS
from prepare_v3 import SHARD, decode, recordings
from train_misoffnet_v3 import GIB, guard

DATA = Path("training/data")
RUN = DATA / "v4"
BIN = RUN / "bin"
V3 = Path("crates/misoff-core/models/misoff_default_v3.misoffnet")
REFS = DATA / "references"
COUNTS = {"train": 48, "val": 4}
EPOCHS = 24
SR = base.SAMPLE_RATE
N = base.SEQ_SAMPLES
# Wet clicks heard in the cook reference (selection only, never trained on).
COOK_CLICKS = (6.387, 6.711, 8.426, 22.219, 25.023)


# ---------------------------------------------------------------- synthesis

def resonate(x, f, q):
    """Two-pole resonator, normalised to unit peak gain at f."""
    w = 2 * np.pi * f / SR
    r = np.exp(-w / (2 * q))
    a1, a2 = -2 * r * np.cos(w), r * r
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for i, v in enumerate(x):
        y0 = v - a1 * y1 - a2 * y2
        y[i] = y0
        y2, y1 = y1, y0
    return y * (1 - r)


def wet_click(rng):
    """Tongue/lip separation through saliva: 1-4 resonant micro-pulses."""
    out = np.zeros(int(0.03 * SR), dtype=np.float64)
    at = 0
    for _ in range(int(rng.integers(1, 5))):
        size = int(rng.integers(16, 120))
        t = np.arange(size) / SR
        burst = np.diff(rng.standard_normal(size + 1)) * np.exp(-t / rng.uniform(2e-4, 1.6e-3))
        pulse = 0.12 * burst
        for _ in range(int(rng.integers(1, 3))):
            pulse = pulse + resonate(burst, rng.uniform(1800, 8500), rng.uniform(1.5, 7))
        end = min(len(out), at + size)
        out[at:end] += pulse[:end - at] * rng.uniform(0.4, 1.0)
        at += int(rng.uniform(1e-4, 2.6e-3) * SR)
        if at >= len(out) - 120:
            break
    if rng.random() < 0.2:
        # Lip smack: a short damped low thump under the wet tick.
        t = np.arange(int(0.012 * SR)) / SR
        out[:len(t)] += (rng.uniform(.03, .15) * np.sin(2 * np.pi * rng.uniform(180, 700) * t)
                         * np.exp(-t / rng.uniform(.002, .006)) * np.abs(out).max())
    # Saliva and close-mic proximity dull the very top octave by a random amount.
    tilt = rng.uniform(0, .45)
    out = (1 - tilt) * out + tilt * np.r_[0, out[:-1]]
    return out / max(np.abs(out).max(), 1e-9)


def crackle(rng):
    """Sticky saliva: a dense 5-60 ms train of tiny clicks."""
    length = int(rng.uniform(.005, .06) * SR)
    out = np.zeros(length + 400)
    for _ in range(int(rng.integers(3, 26))):
        size = int(rng.integers(8, 40))
        at = int(rng.integers(0, length))
        burst = np.diff(rng.standard_normal(size + 1)) * np.exp(-np.arange(size) / rng.uniform(2, 12))
        out[at:at + size] += burst * rng.uniform(.2, 1)
    out = 0.5 * out + resonate(out, rng.uniform(2500, 8000), rng.uniform(1, 3))
    return out / max(np.abs(out).max(), 1e-9)


def music_bed(rng):
    """Chords, bass and a periodic hi-hat: regular percussion is clean, not a trigger."""
    t = np.arange(N) / SR
    out = np.zeros(N)
    step = rng.uniform(.25, 1.0)
    for start in np.arange(0, 3, step):
        a, b = int(start * SR), min(N, int((start + step) * SR))
        tt = t[:b - a]
        env = np.minimum(1, tt / .01) * np.exp(-tt / rng.uniform(.3, 2))
        root = 110 * 2 ** (rng.integers(0, 24) / 12)
        for ratio in (1, 1.26, 1.5, 2 * rng.choice([1, 1.12])):
            for h in range(1, 6):
                out[a:b] += env * np.sin(2 * np.pi * root * ratio * h * tt) * .5 / h ** 1.4
        out[a:b] += env * .8 * np.sin(np.pi * root * tt)
    rms = np.sqrt(np.mean(out ** 2)) + 1e-9
    out *= rng.uniform(.03, .12) / rms
    if rng.random() < .85:
        beat = 60 / rng.uniform(70, 150) / rng.choice([1, 2, 4])
        hat = np.zeros(N)
        level = rng.uniform(.01, .08)
        decay = rng.uniform(.004, .05)
        for start in np.arange(rng.uniform(0, beat), 3, beat):
            size = int(min(.15, 6 * decay) * SR)
            a = int(start * SR)
            noise = np.diff(rng.standard_normal(size + 1))
            hat[a:a + size] += (noise * np.exp(-np.arange(size) / SR / decay))[:N - a] * level
        out += hat
    return out


def speech_envelope(x):
    hop = 480
    frames = x[:len(x) // hop * hop].reshape(-1, hop)
    return np.repeat(np.sqrt(np.mean(frames ** 2, axis=1)), hop)


def place(rng, clean, where):
    """Mix wet clicks into speech at voiced frames, onsets or pauses."""
    trigger = np.zeros(N)
    env = speech_envelope(clean)
    env = np.pad(env, (0, N - len(env)))
    peak = max(env.max(), 1e-4)
    voiced = np.flatnonzero(env > .3 * peak)
    pauses = np.flatnonzero(env < .05 * peak)
    for _ in range(int(rng.integers(3, 16))):
        pool = voiced if where == "speech" else pauses if where == "pause" else np.arange(N)
        if where == "mixed":
            pool = voiced if rng.random() < .6 else np.arange(N)
        if len(pool) == 0:
            pool = np.arange(N)
        at = int(rng.choice(pool[pool < N - 4000])) if (pool < N - 4000).any() else 1000
        event = crackle(rng) if rng.random() < .25 else wet_click(rng)
        # Clicks range from barely audible to clearly above the local speech peak.
        level = max(env[at], .2 * peak) * 10 ** (rng.uniform(-10, 10) / 20) * 2.5
        trigger[at:at + len(event)] += event[:N - at] * level
    return trigger


def sequence(rng, speech, kind):
    """kind = i % 8: 0-2 clicks in speech, 3 pauses, 4 speech only,
    5 clicks over music, 6 music only, 7 speech over music with clicks."""
    clean = np.zeros(N)
    if kind != 5 and kind != 6:
        src = speech[int(rng.integers(len(speech)))]
        if rng.random() < .25:
            src = base.pitch_brighten_resample(src, float(rng.uniform(1.1, 1.3)))
        clean = base.random_crop_or_tile(src, N, rng).astype(np.float64)
        clean *= rng.uniform(.05, .22) / (np.sqrt(np.mean(clean ** 2)) + 1e-6)
    if kind in (5, 6, 7):
        clean = clean + music_bed(rng)
    trigger = np.zeros(N)
    if kind in (0, 1, 2):
        trigger = place(rng, clean, "speech" if kind < 2 else "mixed")
    elif kind == 3:
        trigger = place(rng, clean, "pause")
    elif kind in (5, 7):
        trigger = place(rng, clean, "mixed")
    mix = clean + trigger
    if rng.random() < .35:
        # Close-mic loudness compression lifts quiet mouth clicks, applied coherently.
        compressed = base.apply_close_mic_compressor(mix.astype(np.float32), rng)
        ratio = np.clip(np.where(np.abs(mix) > 1e-5, compressed / (mix + 1e-7), 1), .2, 2.5)
        clean, trigger = clean * ratio, trigger * ratio
        mix = clean + trigger
    scale = .94 / max(.94, float(np.abs(mix).max()))
    return [(s * scale).astype("<f4") for s in (clean, trigger, mix)]


def speech_pools():
    pools = {"train": [], "val": []}
    items = ((k, t, r) for k, t, r in recordings()
             if not t and (k.startswith("librispeech") or k.startswith("zeroth")))
    with ThreadPoolExecutor(10) as pool:
        while batch := list(itertools.islice(items, 96)):
            for split, _, audio in pool.map(decode, batch):
                if split in pools:
                    pools[split].append(audio)
    print({k: len(v) for k, v in pools.items()}, "speech clips")
    return pools


def prepare():
    RUN.mkdir(exist_ok=True)
    if not (BIN / "misoff").exists():
        raise FileNotFoundError("Copy target/release/misoff and libmisoff_ffi.so to training/data/v4/bin")
    pools = speech_pools()

    def generate(job):
        split, index = job
        dest = RUN / f"{split}-{index:03}"
        if dest.exists():
            return
        rng = np.random.default_rng(440000 + 1000 * (split == "val") + index)
        with TemporaryDirectory(dir=RUN) as temp:
            folder = Path(temp)
            stems = folder / "stems.f32"
            with stems.open("wb") as stream:
                for i in range(SHARD):
                    for signal in sequence(rng, pools[split], i % 8):
                        signal.tofile(stream)
            subprocess.run([BIN / "misoff", "extract-features", stems, folder,
                            "--samples-per-seq", str(N)], check=True, stdout=subprocess.DEVNULL)
            for name, width in [("inputs", 44), ("targets", 34)]:
                if (folder / f"{name}.f32").stat().st_size != SHARD * base.SEQ_HOPS * width * 4:
                    raise ValueError(f"Incomplete shard {dest}")
            if split == "train":
                stems.unlink()
            folder.rename(dest)

    jobs = [(split, i) for split, count in COUNTS.items() for i in range(count)]
    with ThreadPoolExecutor(10) as pool:
        for done, _ in enumerate(pool.map(generate, jobs), 1):
            print("v4 data", done, "/", len(jobs), flush=True)
    (RUN / "ready").touch()


# ---------------------------------------------------------------- model I/O

def import_misoffnet(path):
    """Inverse of base.export_misoffnet_v2."""
    raw = path.read_bytes()
    if not raw.startswith(base.MAGIC):
        raise ValueError("Not a MISOFFN2 model")
    values = torch.tensor(struct.unpack(f"<{(len(raw) - 8) // 4}f", raw[8:]))
    model = base.MisoffNetV2()
    order = [model.fc_in.weight, model.fc_in.bias, model.ln.weight, model.ln.bias,
             model.conv.weight, model.conv.bias]
    for layer in (model.gru1, model.gru2):
        for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            order += [getattr(g, name) for g in layer.grus]
    order += [model.fc_out.weight, model.fc_out.bias]
    at = 0
    with torch.no_grad():
        for tensor in order:
            tensor.copy_(values[at:at + tensor.numel()].view_as(tensor))
            at += tensor.numel()
    if at != len(values):
        raise ValueError("Unexpected model size")
    return model


def focus(split, name, width):
    parts = [np.fromfile(RUN / f"{split}-{i:03}" / f"{name}.f32", dtype="f4")
             for i in range(COUNTS[split])]
    return torch.from_numpy(np.concatenate(parts).reshape(-1, base.SEQ_HOPS, width))


# ---------------------------------------------------------------- gates

ffi = None


def engine(signal, weights, blend=0.75, profile=6):
    global ffi
    if ffi is None:
        ffi = c.CDLL(str(BIN / "libmisoff_ffi.so"))
        ffi.misoff_create_with_model.argtypes = [c.c_uint32] * 3 + [c.c_char_p, c.c_uint32, c.c_float]
        ffi.misoff_create_with_model.restype = c.c_void_p
        ffi.misoff_process_interleaved.argtypes = [c.c_void_p, c.c_void_p, c.c_uint32]
        ffi.misoff_process_interleaved.restype = c.c_uint32
        ffi.misoff_set_intensity.argtypes = [c.c_void_p, c.c_float]
        ffi.misoff_set_naturalness_floor.argtypes = [c.c_void_p, c.c_float]
        ffi.misoff_destroy.argtypes = [c.c_void_p]
    channels = 1 if signal.ndim == 1 else signal.shape[1]
    handle = ffi.misoff_create_with_model(SR, channels, profile, weights, len(weights), blend)
    if not handle:
        raise RuntimeError("Engine creation failed")
    try:
        ffi.misoff_set_intensity(handle, 1.0)
        ffi.misoff_set_naturalness_floor(handle, 10 ** (-22 / 20))
        audio = np.ascontiguousarray(np.pad(signal, (0, 256) if channels == 1 else ((0, 256), (0, 0))),
                                     dtype=np.float32)
        if ffi.misoff_process_interleaved(handle, audio.ctypes.data, len(audio)) != len(audio):
            raise RuntimeError("Engine rejected audio")
        return audio[256:]
    finally:
        ffi.misoff_destroy(handle)


def hf_db(before, after, lo=1500, hi=12000):
    def energy(x):
        spectrum = np.abs(np.fft.rfft(x if x.ndim == 1 else x.mean(1))) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        return spectrum[(f >= lo) & (f < hi)].sum() + 1e-18
    return float(10 * np.log10(energy(before) / energy(after)))


def reference(name):
    return np.fromfile(REFS / name, dtype="<f4").reshape(-1, 2)


def gates(weights):
    """Perceptual proxies on held-out material. Larger relief, smaller losses."""
    result = {}
    cook = reference("cook_saliva_30s_48000_stereo.f32")
    out = engine(cook.copy(), weights)
    result["cook_click_hf_db"] = float(np.mean([
        hf_db(cook[int(t * SR) - 480:int(t * SR) + 960], out[int(t * SR) - 480:int(t * SR) + 960])
        for t in COOK_CLICKS]))
    for key, name in [("speech_music_loss_db", "speech_music_60s_48000_stereo.f32"),
                      ("music_loss_db", "music_high_forever_48000_stereo.f32"),
                      ("zach_hf_db", "zach_choi_--ZI0dSbbNU_16s_48000_stereo.f32")]:
        audio = reference(name)[:40 * SR]
        out = engine(audio.copy(), weights)
        result[key] = hf_db(audio[int(2.5 * SR):], out[int(2.5 * SR):])
    groups = {}
    for i in range(COUNTS["val"]):
        stems = np.memmap(RUN / f"val-{i:03}" / "stems.f32", dtype="f4", mode="r", shape=(SHARD, 3, N))
        for j, (clean, trigger, mix) in enumerate(stems):
            out = engine(np.array(mix), weights)
            kind = j % 8
            if kind in (4, 6):
                groups.setdefault("val_clean_loss_db", []).append(hf_db(mix, out))
            else:
                # Only the 10 ms frames where the click outweighs the speech in 1.5-12 kHz.
                def frames(x):
                    blocks = np.asarray(x)[:N // 480 * 480].reshape(-1, 480)
                    spectrum = np.abs(np.fft.rfft(blocks * np.hanning(480), axis=1)) ** 2
                    return spectrum[:, 15:120].sum(1) + 1e-18
                hit = frames(trigger) > 2 * frames(clean)
                if hit.any():
                    groups.setdefault("val_click_hf_db", []).append(
                        float(10 * np.log10(frames(mix)[hit].sum() / frames(out)[hit].sum())))
    result.update({k: float(np.mean(v)) for k, v in groups.items()})
    with TemporaryDirectory(dir=RUN) as temp:
        path = Path(temp) / "m.misoffnet"
        path.write_bytes(weights)
        report = subprocess.run([BIN / "misoff", "bench", "--model", path, "--model-blend", "0.5",
                                 "--json"], capture_output=True)
    bench = json.loads(report.stdout)
    result["bench_passed"] = bool(bench["all_passed"])
    result["bench_voice_loss_db"] = {s["name"]: s["hf_attenuation_db"]
                                     for s in bench["scenarios"]}["clean_female_voice"]
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()}


def eligible(m, v3):
    return (m["bench_passed"]
            and m["bench_voice_loss_db"] <= v3["bench_voice_loss_db"] + 0.10
            and m["speech_music_loss_db"] <= v3["speech_music_loss_db"] + 0.30
            and m["music_loss_db"] <= v3["music_loss_db"] + 0.20
            and m["val_clean_loss_db"] <= v3["val_clean_loss_db"] + 0.30
            and m["zach_hf_db"] >= v3["zach_hf_db"] - 0.50)


def merit(m):
    return m["cook_click_hf_db"] + m["val_click_hf_db"]


# ---------------------------------------------------------------- training

def train(smoke=False):
    torch.manual_seed(20261216)
    torch.set_num_threads(8)
    cap = min(10, guard() / 1024 - 4)
    if cap < 5:
        raise RuntimeError("Insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap * GIB / torch.cuda.get_device_properties(0).total_memory)
    folder = RUN / ("pilot" if smoke else "run")
    folder.mkdir(exist_ok=True)
    reference_file = folder / "v3.json"
    if not reference_file.exists():
        v3 = gates(V3.read_bytes())
        reference_file.write_text(json.dumps(v3))
        with (folder / "metrics.jsonl").open("a") as log:
            log.write(json.dumps({"model": "v3", **v3}) + "\n")
    v3 = json.loads(reference_file.read_text())
    print("V3 reference", v3, flush=True)
    # Gates run on the CPU in separate processes, so the GPU keeps training meanwhile.
    pending = []

    anchor = import_misoffnet(V3).cuda().eval().requires_grad_(False)
    model = import_misoffnet(V3).cuda()
    epochs = 1 if smoke else EPOCHS
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00001)
    checkpoint = folder / "v4.resume"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        start = state["epoch"]
    mask = base.build_hf_band_mask(torch.device("cuda"))
    x, y = read_train(2 if smoke else SHARDS)
    fx, fy = (t.cuda() for t in (focus("train", "inputs", 44), focus("train", "targets", 34)))
    for epoch in range(start, epochs):
        model.train()
        for step, idx in enumerate(torch.randperm(len(x)).split(64)):
            if step % 32 == 0:
                guard()
            if smoke and step == 20:
                break
            chosen = torch.randint(len(fx), (64,), device="cuda")
            original = x[idx].float().cuda()
            inputs = torch.cat((original, fx[chosen]))
            target = torch.cat((y[idx].float().cuda(), fy[chosen]))
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = base.asymmetric_misoff_loss(prediction, target, mask)
            # Keep V3's decisions on the general mix, so music and breathing do not regress.
            loss += 0.65 * (prediction[:len(idx)] - anchor(original)).square().mean()
            # Wet clicks inside speech: missing them is the error the user hears.
            error = prediction[len(idx):, :, :32] - fy[chosen][..., :32]
            active = fy[chosen][..., :32] > .35
            loss += 2.5 * (active * mask * error.neg().relu().square()).mean()
            # Never let speech consonants and harmonics pay for it.
            clean = (fy[chosen][..., :32] < .05) & (fy[chosen][..., 32:33] > .3)
            loss += 3.0 * (clean * error.relu().square()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        path = folder / f"v4_epoch_{epoch + 1:02}.misoffnet"
        base.export_misoffnet_v2(model, path)
        while len(pending) >= 2:
            pending.pop(0).wait()
        pending.append(subprocess.Popen(["nice", "-n", "15", sys.executable, __file__, "gate",
                                         str(folder), str(path), str(epoch + 1)]))
        print(time.strftime("%F %T"), "epoch", epoch + 1, "trained, gates started", flush=True)
        save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                  scheduler=scheduler.state_dict(), rng=torch.get_rng_state(), epoch=epoch + 1),
             checkpoint)
    for process in pending:
        process.wait()
    # Re-gate any exported epoch whose metrics were lost when the run was interrupted.
    for path in sorted(folder.glob("v4_epoch_*.misoffnet")):
        if path.name not in (folder / "metrics.jsonl").read_text():
            gate(folder, path, int(path.stem.split("_")[-1]))
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    best = max((r for r in rows if r.get("eligible")), key=lambda r: r["merit"], default=None)
    v3_merit = merit(v3)
    if best is None or best["merit"] <= v3_merit + 1.0:
        print("FINISHED: no V4 epoch beat V3 while preserving speech and music. V3 retained.")
        return
    (folder / "candidate.txt").write_text(best["model"] + "\n")
    print("FINISHED: V4 candidate", best["model"], "merit", best["merit"], "vs V3", round(v3_merit, 3))


def gate(folder, path, epoch):
    v3 = json.loads((Path(folder) / "v3.json").read_text())
    m = gates(Path(path).read_bytes())
    m.update(model=Path(path).name, epoch=epoch, eligible=eligible(m, v3), merit=round(merit(m), 3))
    print(time.strftime("%F %T"), m, flush=True)
    with (Path(folder) / "metrics.jsonl").open("a") as log:
        log.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    command = sys.argv[1:]
    if command[:1] == ["gate"]:
        gate(Path(command[1]), Path(command[2]), int(command[3]))
    elif command == ["prepare"]:
        prepare()
    elif command in (["pilot"], ["train"]):
        train(command == ["pilot"])
    else:
        raise SystemExit("Expected prepare, pilot or train")
