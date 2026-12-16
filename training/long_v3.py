"""Extended offline V3 experiment. Run from the repository root."""
from pathlib import Path
import sys

import json
import subprocess
import time

import numpy as np
import torch
from torch import nn

import train_misoffnet_v2 as base
from train_misoffnet_v3 import GIB, Teacher, guard, load
from prepare_v3 import prepare, ROOT

RUN = ROOT.parent / "v3_long"
SHARDS = 384


def generate():
    prepare(RUN, {"train": SHARDS}, seed_start=90000, exclude_controls=True)
    if (RUN / "sources.sha256").read_bytes() != (ROOT / "sources.sha256").read_bytes():
        raise ValueError("Validation and training sources differ")
    (RUN / "ready").touch()


def save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_train(count):
    # Keep compact copies in host RAM to leave the desktop GPU headroom.
    inputs = torch.empty((count * 64, 1125, 44), dtype=torch.float16)
    targets = torch.empty((count * 64, 1125, 34), dtype=torch.float16)
    for i in range(count):
        for name, tensor in (("inputs", inputs), ("targets", targets)):
            path = RUN / f"train-{i:03}" / f"{name}.f32"
            block = np.fromfile(path, dtype=np.float32).reshape(64, 1125, -1)
            tensor[i*64:(i+1)*64].copy_(torch.from_numpy(block))
    return inputs, targets


def fit(folder, name, model, train, valid, epochs, batch, soft=None, protection=0):
    path = folder / f"{name}.pt"
    checkpoint = folder / f"{name}.resume"
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006 if soft is None else 0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00006)
    mask = base.build_hf_band_mask(torch.device("cuda"))
    x, y = train
    vx, vy = valid
    best, start, stale = float("inf"), 0, 0
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        best, start, stale = state["best"], state["epoch"], state["stale"]
    for epoch in range(start, epochs):
        if stale >= 10:
            break
        model.train()
        for step, idx in enumerate(torch.randperm(len(x)).split(batch)):
            if step % 32 == 0:
                guard()
            xb = x[idx].to("cuda", dtype=torch.float32)
            target = y[idx].to("cuda", dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = base.asymmetric_misoff_loss(prediction, target, mask)
            if soft is not None:
                teacher = soft[idx].to("cuda", dtype=torch.float32)
                loss = loss + 0.35 * (prediction - teacher).square().mean()
                excess = (prediction[..., :32] - target[..., :32]).relu()
                clean = (target[..., :32] < 0.05) & (target[..., 32:33] > 0.3)
                loss = loss + protection * (clean * mask * excess.pow(3)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = sum(base.asymmetric_misoff_loss(model(a), b, mask).item() * len(a)
                        for a, b in zip(vx.split(batch), vy.split(batch))) / len(vx)
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        stale += 1
        if score < best:
            best, stale = score, 0
            save(model.state_dict(), path)
        save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                  schedule=schedule.state_dict(), rng=torch.get_rng_state(),
                  best=best, stale=stale, epoch=epoch + 1), checkpoint)
        print(time.strftime("%F %T"), name, epoch + 1, f"val={score:.6f} best={best:.6f}",
              f"peak={torch.cuda.max_memory_reserved()/GIB:.2f} GiB")
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval(), best


def evaluate(folder, model, split):
    report = subprocess.run(["target/release/misoff", "bench", "--model", model,
                             "--model-blend", "0.5", "--json"], capture_output=True, text=True)
    (folder / f"{model.stem}.json").write_text(report.stdout)
    if not json.loads(report.stdout)["all_passed"]:
        print(model, "failed synthetic tests")
        return False
    subprocess.run([sys.executable, "training/evaluate_v3.py", model, "--split", split], check=True)
    return True


def experiment(smoke):
    folder = RUN / "pilot" if smoke else RUN
    folder.mkdir(exist_ok=True)
    torch.manual_seed(3026)
    torch.set_num_threads(8)
    free = guard()
    cap = min(10, free / 1024 - 4)
    if cap < 6:
        raise RuntimeError("Insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap * GIB / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cudnn.allow_tf32 = True
    print("CUDA", torch.cuda.get_device_name(), f"limit={cap:.2f} GiB", folder)
    train = read_train(2 if smoke else SHARDS)
    valid = load("val", "inputs", 44), load("val", "targets", 34)
    if smoke:
        valid = tuple(t[:64] for t in valid)
    teacher, _ = fit(folder, "teacher256", Teacher(256), train, valid,
                     1 if smoke else 48, 96 if cap >= 8 else 48)
    with torch.no_grad():
        soft = torch.empty_like(train[1])
        for step, (a, b) in enumerate(zip(train[0].split(64), soft.split(64))):
            if step % 32 == 0:
                guard()
            b.copy_(teacher(a.to("cuda", dtype=torch.float32)))
    del teacher
    torch.cuda.empty_cache()
    candidates = []
    for weight in ([4] if smoke else [4, 8, 0]):
        name = f"student_{weight}"
        student, score = fit(folder, name, base.MisoffNetV2(), train, valid,
                             1 if smoke else 60, 96, soft, weight)
        model = folder / f"{name}.misoffnet"
        base.export_misoffnet_v2(student, model)
        if not smoke and evaluate(folder, model, "val"):
            candidates.append((score, model))
    if smoke:
        return
    if not candidates:
        raise RuntimeError("No candidate passed the benchmark")
    _, winner = min(candidates)
    print("Selected by validation loss among passing models:", winner)
    for model in [Path("crates/misoff-core/models/misoff_default_v2.misoffnet"),
                  Path("crates/misoff-core/models/misoff_v3_candidate.misoffnet"), winner]:
        if not evaluate(folder, model, "test"):
            raise RuntimeError(f"Benchmark failed: {model}")
    (folder / "completed.txt").write_text(winner.name + "\n")
    print("FINISHED", winner)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        generate()
    elif sys.argv[1:] == ["pilot"]:
        experiment(True)
    elif sys.argv[1:] == ["train"]:
        print("Waiting for training shards", flush=True)
        while not (RUN / "ready").exists():
            time.sleep(10)
            status = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "misoff-v3-prepare"])
            if status.returncode and not (RUN / "ready").exists():
                raise RuntimeError("Preparation stopped before completion")
        experiment(False)
    else:
        raise SystemExit("Expected prepare, pilot or train")
