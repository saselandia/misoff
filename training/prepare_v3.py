"""Build silent, source-separated Misoff training shards from the local audio banks."""
import hashlib
import itertools
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

import train_misoffnet_v2 as base

DATA = Path("training/data")
ROOT = DATA / "v3"
SHARD = 64
COUNTS = {"train": 96, "val": 6, "test": 6}


def partition(key):
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "test" if bucket < 10 else "val" if bucket < 20 else "train"


def decode(item):
    key, trigger, raw = item
    samples = base.decode_bytes_48k_mono(raw)
    if samples is None or len(samples) < 24000:
        raise ValueError(f"Undecodable or short recording: {key}")
    return partition(key), trigger, samples[:480000].copy()


def recordings():
    for path in sorted((DATA / "unpacked").glob("foams*/**/*")):
        if path.suffix.lower() in {".wav", ".flac", ".mp3"}:
            yield "foams/" + path.stem.split("_processed")[0], True, path.read_bytes()
    for filename in ("esc50_0.parquet", "esc50_1.parquet", "librispeech_val.parquet",
                     "zeroth_korean_test.parquet"):
        path = DATA / "raw" / filename
        esc = path.name.startswith("esc50")
        columns = ["audio", "category", "src_file"] if esc else ["audio", "speaker_id"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if esc:
                    category = row["category"]
                    if category not in base.ESC50_CLEAN_CLASSES | base.ESC50_TRIGGER_CLASSES:
                        continue
                    key = "esc/" + str(row["src_file"])
                    trigger = category in base.ESC50_TRIGGER_CLASSES
                else:
                    key = path.stem + "/" + str(row["speaker_id"])
                    trigger = False
                yield key, trigger, row["audio"]["bytes"]


def prepare(root=ROOT, counts=COUNTS, seed_start=30000, exclude_controls=False):
    root.mkdir(exist_ok=True)
    if not any((DATA / "unpacked").glob("foams*/**/*.wav")):
        raise FileNotFoundError("Expected unpacked FOAMS recordings under training/data/unpacked")
    # Reject partial regeneration if the source banks have changed.
    digest = hashlib.sha256()
    for path in sorted((DATA / "unpacked").glob("foams*/**/*")) + sorted((DATA / "raw").glob("*.parquet")):
        if path.is_file():
            digest.update(str(path).encode())
            with path.open("rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
    manifest = root / "sources.sha256"
    if manifest.exists() and manifest.read_text() != digest.hexdigest():
        raise ValueError("Source banks changed. Move the old v3 directory before rebuilding.")
    manifest.write_text(digest.hexdigest())
    pools = {split: ([], []) for split in counts}
    workers = min(12, max(1, len(os.sched_getaffinity(0)) - 6))
    with ThreadPoolExecutor(workers) as executor:
        source = recordings()
        while items := list(itertools.islice(source, 96)):
            if exclude_controls:
                items = [item for item in items if not item[0].lower().startswith("foams/pinknoise")]
            for split, trigger, audio in executor.map(decode, items):
                if split in counts:
                    pools[split][int(trigger)].append(audio)
        for split, (clean, triggers) in pools.items():
            print(split, len(clean), "clean", len(triggers), "triggers")
            if not clean or not triggers:
                raise ValueError("Empty partition")

        def generate(job):
            split, index, seed = job
            dest = root / f"{split}-{index:03}"
            if dest.exists():
                return
            clean, triggers = pools[split]
            with TemporaryDirectory(dir=root) as temp:
                folder = Path(temp)
                stems = folder / "stems.f32"
                base.generate_stems_binary(triggers, clean, SHARD, stems, seed)
                subprocess.run(["target/release/misoff", "extract-features", stems, folder,
                                "--samples-per-seq", str(base.SEQ_SAMPLES)],
                               check=True, stdout=subprocess.DEVNULL)
                for name, width in [("inputs", 44), ("targets", 34)]:
                    if (folder / f"{name}.f32").stat().st_size != SHARD * 1125 * width * 4:
                        raise ValueError(f"Incomplete shard {dest}")
                if split == "train":
                    stems.unlink()
                folder.rename(dest)

        jobs = [(split, i, seed_start + 1000 * group + i)
                for group, (split, count) in enumerate(counts.items()) for i in range(count)]
        for done, _ in enumerate(executor.map(generate, jobs), 1):
            if done % 12 == 0:
                print(done, "of", len(jobs))


if __name__ == "__main__":
    prepare()
