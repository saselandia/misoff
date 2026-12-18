"""Pack the local listening test as a standalone HTML file."""
import argparse
from array import array
import base64
import io
import json
from pathlib import Path
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "training/data/references/Escucha-V5.1/samples.js"
OUTPUT = ROOT / "Misoff-Escucha.html"


def encode(value):
    wav = base64.b64decode(value, validate=True)
    with wave.open(io.BytesIO(wav)) as audio:
        if audio.getparams()[:4] != (2, 2, 48000, 720000):
            raise ValueError("Expected 15 seconds of stereo PCM at 48 kHz")
        pcm = audio.readframes(720000)
    def run(*args, data):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", "pipe:0",
                                        *args, "pipe:1"], input=data)
    flac = run("-map_metadata", "-1", "-f", "flac", data=wav)
    if run("-f", "s16le", data=flac) != pcm:
        raise ValueError("Non-identical PCM after FLAC conversion")
    # Check intersample peaks using 8x oversampling, without playback.
    peak = run("-ar", "384000", "-f", "f32le", data=flac)
    level = max(map(abs, array("f", peak)))
    if not 0 < level <= 10 ** (-1 / 20):
        raise ValueError(f"Unexpected true peak {level}")
    print(f"Peak {level:.4f}")
    return base64.b64encode(flac).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = json.loads(args.source.read_text(encoding="utf-8").removeprefix("const samples="))
    if len(rows) != 7 or any(len(row) != 3 for row in rows):
        raise ValueError("Expected seven original/V5/V5.1 triples")
    clips = [[encode(v5), encode(v51), encode(original)] for original, v5, v51 in rows]
    template = Path(__file__).with_name("listening_test.html").read_text(encoding="utf-8")
    if template.count("__AUDIO__") != 1:
        raise ValueError("Missing or repeated audio slot")
    args.output.write_text(template.replace("__AUDIO__", json.dumps(clips)), encoding="utf-8")
    print(args.output, args.output.stat().st_size)


if __name__ == "__main__":
    main()
