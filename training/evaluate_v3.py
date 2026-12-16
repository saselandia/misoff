"""Measure the Rust engine on reserved stems, without opening an audio device."""
import argparse
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ffi = c.CDLL("target/release/libmisoff_ffi.so")
ffi.misoff_create_with_model.argtypes = [c.c_uint32] * 3 + [c.c_char_p, c.c_uint32, c.c_float]
ffi.misoff_create_with_model.restype = c.c_void_p
ffi.misoff_process_interleaved.argtypes = [c.c_void_p, c.c_void_p, c.c_uint32]
ffi.misoff_process_interleaved.restype = c.c_uint32
ffi.misoff_destroy.argtypes = [c.c_void_p]
ffi.misoff_destroy.restype = None
ffi.misoff_set_intensity.argtypes = [c.c_void_p, c.c_float]
ffi.misoff_set_naturalness_floor.argtypes = [c.c_void_p, c.c_float]
# Optional user-facing settings; None keeps the engine defaults.
SETTINGS = {"intensity": None, "floor_db": None}


def process(signal, weights, blend, profile=0):
    channels = 1 if signal.ndim == 1 else signal.shape[1]
    engine = ffi.misoff_create_with_model(48000, channels, profile, weights, len(weights), blend)
    if not engine:
        raise RuntimeError("Engine creation failed")
    try:
        if SETTINGS["intensity"] is not None:
            ffi.misoff_set_intensity(engine, SETTINGS["intensity"])
        if SETTINGS["floor_db"] is not None:
            ffi.misoff_set_naturalness_floor(engine, 10 ** (SETTINGS["floor_db"] / 20))
        audio = np.pad(signal, (0, 256) if channels == 1 else ((0, 256), (0, 0)))
        frames = ffi.misoff_process_interleaved(engine, audio.ctypes.data, len(audio))
        if frames != len(audio) or not np.isfinite(audio).all():
            raise RuntimeError("Invalid engine output")
        return audio[256:]
    finally:
        ffi.misoff_destroy(engine)


def power(x):
    return np.mean(x * x, dtype=np.float64) + 1e-18


def sisdr(clean, signal):
    ref = clean * (np.mean(clean * signal) / power(clean))
    return 10 * np.log10(power(ref) / power(signal - ref))


def measure(stems, weights, blend, profile=0):
    clean, trigger, mix = stems
    if power(mix) < 1e-9:
        return None
    output = process(mix, weights, blend, profile)
    if power(clean) > 1e-9 and power(trigger) > 1e-9:
        return "mixed_SI_SDR_gain", sisdr(clean, output) - sisdr(clean, mix)
    band = slice(1200 * 3, 12500 * 3)
    def hf(x):
        return power(np.abs(np.fft.rfft(x)[band]))
    group = "trigger_HF" if power(trigger) > 1e-9 else "clean_HF"
    return group, 10 * np.log10(hf(mix) / hf(output))


def reference_features(audio):
    """10 ms stereo-linked magnitude spectra, retaining both channels' energy."""
    frames = audio[:len(audio) // 480 * 480].reshape(-1, 480, 2)
    spectrum = np.fft.rfft(frames * np.hanning(480)[None, :, None], axis=1)
    return np.sqrt(np.sum(np.abs(spectrum) ** 2, axis=2))[:, 1:121]


def reference_metrics(before, after):
    """Signal proxies only. The strongest attacks can also be speech or drums."""
    def shape(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def attacks(x):
        return np.linalg.norm(np.maximum(np.diff(x[:, 14:], axis=0), 0), axis=1)

    level = np.linalg.norm(before, axis=1)
    active = level > max(level.max() * 0.001, 1e-10)
    if not active.any():
        return {}
    gain = np.linalg.norm(after[active], axis=1) / level[active]
    cosine = np.sum(shape(before[active]) * shape(after[active]), axis=1)
    scores = dict(shape_cosine=cosine.mean(),
                  gain_spread_p95_p05_pct=100 * np.ptp(np.percentile(gain, [5, 95])))
    a, b = attacks(before), attacks(after)
    if a.std() > 1e-10 and b.std() > 1e-10:
        scores["attack_correlation"] = np.corrcoef(a, b)[0, 1]
    if a.max() > 1e-10:
        strong = a >= np.percentile(a, 99)
        scores["strong_attack_remaining_pct"] = 100 * b[strong].sum() / a[strong].sum()
    return {key: round(float(value), 4) for key, value in scores.items()}


def compare_reference(path, weights, blend):
    """Compare profiles on interleaved stereo f32 at 48 kHz, in 50 ms windows."""
    signal = np.fromfile(path, dtype="<f4").reshape(-1, 2)
    if len(signal) < 2400 or not np.isfinite(signal).all():
        raise ValueError("Expected finite stereo audio of at least 50 ms")

    def energies(audio):
        windows = audio[:len(audio) // 2400 * 2400].reshape(-1, 2400, 2)
        spectrum = np.fft.rfft(windows * np.hanning(2400)[None, :, None], axis=1)
        bins = np.sum(np.abs(spectrum) ** 2, axis=(0, 2))
        return np.array([power(audio), bins[18:45].sum(), bins[45:75].sum(), bins[75:600].sum()])

    original = energies(signal)
    features = reference_features(signal)
    print("Attenuation dB: RMS, 360–900 Hz, 900–1500 Hz, 1500–12000 Hz")
    for profile, name in [(0, "eating"), (6, "asmr")]:
        output = process(signal, weights, blend, profile)
        result = energies(output)
        print(name, reference_metrics(features, reference_features(output)))
        print(name, np.round(10 * np.log10((original + 1e-18) / (result + 1e-18)), 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--blend", type=float, default=0.5)
    parser.add_argument("--profile", choices=["eating", "asmr"], default="eating")
    parser.add_argument("--reference", type=Path, help="Compare profiles on stereo 48 kHz f32le")
    parser.add_argument("--intensity", type=float, help="Relief intensity, 0-1")
    parser.add_argument("--floor-db", type=float, help="Naturalness floor in dB, e.g. -22")
    args = parser.parse_args()
    SETTINGS.update(intensity=args.intensity, floor_db=args.floor_db)
    profile = 6 if args.profile == "asmr" else 0
    weights = args.model.read_bytes()
    if len(weights) != 171664 or not weights.startswith(b"MISOFFN2"):
        raise ValueError("Invalid model")
    if args.reference:
        compare_reference(args.reference, weights, args.blend)
        return
    groups = {}
    paths = sorted(Path("training/data/v3").glob(f"{args.split}-*/stems.f32"))
    if len(paths) != 6:
        raise ValueError("Expected six evaluation shards")
    with ThreadPoolExecutor(8) as pool:
        for path in paths:
            data = np.memmap(path, dtype="f4", mode="r", shape=(64, 3, 144000))
            for result in pool.map(lambda x: measure(x, weights, args.blend, profile), data):
                if result:
                    key, score = result
                    groups.setdefault(key, []).append(score)
    print(args.model, args.split, args.blend, args.profile)
    for group, values in sorted(groups.items()):
        print(group, len(values), "mean dB", round(float(np.mean(values)), 4),
              "median dB", round(float(np.median(values)), 4))


if __name__ == "__main__":
    main()
