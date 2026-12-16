"""Offline teacher and causal student. Keep the existing MISOFFN2 runtime ABI."""
import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_misoffnet_v2 as base
from prepare_v3 import COUNTS, ROOT, SHARD

GIB = 1024 ** 3


def guard():
    for _ in range(60):
        stats = subprocess.check_output([
            "nvidia-smi", "-i", "0", "--query-gpu=memory.free,temperature.gpu",
            "--format=csv,noheader,nounits"], text=True)
        free, temperature = map(float, stats.strip().split(","))
        ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        if free >= 3584 and temperature < 80 and ram >= 5 * 1024 ** 2:
            return free
        torch.cuda.empty_cache()
        print("Pausing under resource pressure", free, temperature, ram)
        time.sleep(5)
    raise RuntimeError("Resource pressure persisted for five minutes")


def load(split, name, width):
    shape = (SHARD, base.SEQ_HOPS, width)
    data = torch.empty((COUNTS[split] * SHARD, *shape[1:]), device="cuda")
    for index in range(COUNTS[split]):
        path = ROOT / f"{split}-{index:03}" / f"{name}.f32"
        block = np.fromfile(path, dtype=np.float32).reshape(shape)
        data[index * SHARD:(index + 1) * SHARD].copy_(torch.from_numpy(block))
    return data


class Teacher(nn.Module):
    """Bidirectional temporal context is available only in the offline teacher."""
    def __init__(self, width=128):
        super().__init__()
        self.encode = nn.Conv1d(44, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.BatchNorm1d(width), nn.SiLU(),
                          nn.Conv1d(width, width, 3, padding=d, dilation=d),
                          nn.SiLU(), nn.Conv1d(width, width, 1))
            for d in (1, 2, 4, 8, 16, 32, 64, 128)
        )
        self.head = nn.Conv1d(width, 34, 1)

    def forward(self, inputs):
        hidden = self.encode(inputs.transpose(1, 2))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.head(hidden).transpose(1, 2).sigmoid()


def fit(name, model, train, valid, epochs, batch, soft=None, protect=False):
    path = ROOT / f"{name}.pt"
    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015 if soft is None else 0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    mask = base.build_hf_band_mask(torch.device("cuda"))
    best = float("inf")
    x, y = train
    vx, vy = valid
    start = time.monotonic()
    for epoch in range(epochs):
        guard()
        model.train()
        for step, indices in enumerate(torch.randperm(len(x), device="cuda").split(batch)):
            if step and step % 24 == 0:
                guard()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[indices])
            target = y[indices]
            loss = base.asymmetric_misoff_loss(prediction, target, mask)
            if soft is not None:
                # Match the teacher while retaining ground-truth supervision.
                loss = loss + 0.35 * (prediction - soft[indices]).square().mean()
            if protect:
                # Extra cost for strong false detections in clean high-frequency bands.
                excess = (prediction[..., :32] - target[..., :32]).relu()
                clean = (target[..., :32] < 0.05) * (target[..., 32:33] > 0.3)
                loss = loss + 4 * (clean * mask * excess.pow(3)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            score = sum(base.asymmetric_misoff_loss(model(a), b, mask).item() * len(a)
                        for a, b in zip(vx.split(batch), vy.split(batch))) / len(vx)
        if score < best:
            best = score
            torch.save(model.state_dict(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        print(name, epoch + 1, f"val={score:.6f} best={best:.6f}",
              f"peak={torch.cuda.max_memory_reserved()/GIB:.2f} GiB",
              f"{time.monotonic()-start:.1f}s")
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vram-gib", type=float, default=5.5)
    parser.add_argument("--teacher-epochs", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--protect", action="store_true")
    parser.add_argument("--reuse-teacher", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.teacher_epochs < 1:
        parser.error("Epoch counts must be positive")
    torch.manual_seed(20261216)
    torch.set_num_threads(min(12, len(os.sched_getaffinity(0))))
    free = guard()
    cap = min(args.vram_gib, 10, free / 1024 - 4)
    if cap < 5.3:
        raise RuntimeError("Insufficient free GPU memory with 4 GiB desktop reserve")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap * GIB / total)
    torch.backends.cudnn.allow_tf32 = True
    print(f"Allocator limit {cap:.2f} GiB")
    train, valid = [(load(s, "inputs", 44), load(s, "targets", 34)) for s in ("train", "val")]
    if args.reuse_teacher:
        teacher = Teacher().cuda()
        teacher.load_state_dict(torch.load(ROOT / "teacher.pt", weights_only=True))
        teacher.eval()
    else:
        teacher = fit("teacher", Teacher(), train, valid, args.teacher_epochs, 96 if cap >= 8 else 32)
    with torch.no_grad():
        soft = torch.empty_like(train[1], dtype=torch.float16)
        for a, b in zip(train[0].split(32), soft.split(32)):
            b.copy_(teacher(a))
    del teacher
    torch.cuda.empty_cache()
    suffix = "_protect" if args.protect else ""
    student = fit("student" + suffix, base.MisoffNetV2(), train, valid, args.epochs,
                  96, soft, args.protect)
    base.export_misoffnet_v2(student, ROOT / f"misoff_v3{suffix}.misoffnet")


if __name__ == "__main__":
    main()
