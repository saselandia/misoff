"""Generate additional, silent low-impact and voiced/fricative training pairs."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from prepare_v3 import SHARD
from train_misoffnet_v2 import SEQ_SAMPLES, SAMPLE_RATE, SEQ_HOPS

FOLDER = Path("training/data/v3_long/focus")
BLOCKS = 32
TIME = np.arange(SEQ_SAMPLES, dtype=np.float32) / SAMPLE_RATE


def voice(rng):
    # Vary pitch, vibrato, articulation, brightness and the voicing/sibilance overlap.
    f0 = rng.uniform(175, 530)
    pitch = f0 * (1 + rng.uniform(.03, .25) * np.sin(TIME * rng.uniform(4, 25)))
    phase = np.cumsum(pitch, dtype=np.float64) * (2 * np.pi / SAMPLE_RATE)
    tone = sum(np.sin(h * phase) * rng.uniform(.5, 1) / h for h in range(1, 10))
    rhythm = TIME * rng.uniform(3, 18) + rng.uniform(0, 6)
    envelope = np.maximum(0, np.sin(rhythm)) ** rng.uniform(.4, 1.4)
    signal = tone * envelope * rng.uniform(.04, .27)
    for _ in range(rng.integers(2, 9)):
        size = rng.integers(1800, 18000)
        start = rng.integers(0, len(signal) - size)
        noise = rng.standard_normal(size + 1)
        high = noise[1:] - rng.uniform(.25, 1) * noise[:-1]
        signal[start:start+size] += high * np.hanning(size) * rng.uniform(.004, .045)
    return signal.astype(np.float32)


def impacts(rng):
    signal = np.zeros_like(TIME)
    hz = rng.uniform(32, 140)
    start = rng.uniform(0, .35)
    while start < 3:
        pos = int(start * SAMPLE_RATE)
        segment = signal[pos:pos + 18000]
        t = TIME[:len(segment)]
        frequency = hz * rng.uniform(.9, 1.1)
        angle = 2 * np.pi * frequency * t
        tone = np.sin(angle) + rng.uniform(0, .18) * np.sin(2.1 * angle)
        segment += rng.uniform(.08, .65) * tone * np.exp(-t / rng.uniform(.02, .10))
        start += rng.uniform(.25, .92)
    return signal


def crunch(rng):
    signal = np.zeros_like(TIME)
    for _ in range(rng.integers(3, 12)):
        start = rng.integers(0, len(TIME) - 9600)
        noise = rng.standard_normal(9601)
        bursts = rng.random(9600) < rng.uniform(.001, .012)
        decay = np.exp(-TIME[:900] / rng.uniform(.0005, .004))
        env = np.convolve(bursts, decay, mode="full")[:9600]
        signal[start:start+9600] += np.diff(noise) * env * rng.uniform(.02, .14)
    return signal


def generate(index):
    dest = FOLDER / f"extra-{index:03}"
    if dest.exists():
        return
    rng = np.random.default_rng(882000 + index)
    with TemporaryDirectory(dir="/dev/shm") as temp, TemporaryDirectory(dir=FOLDER) as output:
        stems = Path(temp) / "stems.f32"
        with stems.open("wb") as stream:
            for i in range(SHARD):
                kind = i % 8
                clean = voice(rng) if kind in (2, 3, 4, 5, 6) else np.zeros_like(TIME)
                if kind < 3:
                    trigger = impacts(rng)
                elif kind in (5, 6):
                    trigger = crunch(rng)
                else:
                    trigger = np.zeros_like(TIME)
                if kind == 7:
                    # Sustained bass harmonics are counterexamples to structural impacts.
                    phase = 2 * np.pi * rng.uniform(38, 145) * TIME
                    clean = .13 * (np.sin(phase) + .4 * np.sin(2 * phase)) * np.sin(5 * TIME)
                mix = clean + trigger
                scale = .94 / max(.94, float(np.max(np.abs(mix))))
                for signal in (clean, trigger, mix):
                    (signal * scale).astype("<f4").tofile(stream)
        subprocess.run(["target/release/misoff", "extract-features", stems, output,
                        "--samples-per-seq", str(SEQ_SAMPLES)], check=True, stdout=subprocess.DEVNULL)
        for name, width in [("inputs", 44), ("targets", 34)]:
            if (Path(output) / f"{name}.f32").stat().st_size != SHARD * SEQ_HOPS * width * 4:
                raise RuntimeError("Incomplete feature extraction")
        Path(output).rename(dest)


def prepare():
    FOLDER.mkdir(exist_ok=True)
    with ThreadPoolExecutor(10) as pool:
        for i, _ in enumerate(pool.map(generate, range(BLOCKS)), 1):
            print("focus data", i, "/", BLOCKS)


if __name__ == "__main__":
    prepare()
