"""Refine saved causal students and gate candidates with the unchanged Rust engine."""
import json
import subprocess
import time

import numpy as np
import torch

import train_misoffnet_v2 as base
from focus_v3 import BLOCKS, FOLDER, prepare
from long_v3 import RUN, SHARDS, evaluate, read_train, save
from train_misoffnet_v3 import GIB, guard, load

EPOCHS = 32


def bench(path):
    result = subprocess.run(["target/release/misoff", "bench", "--model", path,
                             "--model-blend", "0.5", "--json"], capture_output=True, text=True)
    report = json.loads(result.stdout)
    path.with_suffix(".json").write_text(result.stdout)
    return report


def metrics(report):
    values = {s["name"]: s["hf_attenuation_db"] for s in report["scenarios"]}
    return (values["clean_female_voice"], values["sub_bass_footsteps_thump"],
            values["pure_trigger_chewing_crunch"], values["eating_mouth_mix"])


def extra(name, width):
    parts = [np.fromfile(FOLDER / f"extra-{i:03}" / f"{name}.f32", dtype="f4")
             for i in range(BLOCKS)]
    return torch.from_numpy(np.concatenate(parts).reshape(-1, 1125, width)).cuda()


def refine(parent, train, valid, focus, thresholds):
    name = f"student_{parent}"
    initial = torch.load(RUN / f"{name}.pt", map_location="cpu", weights_only=True)
    anchor = base.MisoffNetV2().cuda()
    anchor.load_state_dict(initial)
    anchor.eval().requires_grad_(False)
    model = base.MisoffNetV2().cuda()
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00018)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.000015)
    checkpoint = FOLDER / f"{name}.resume"
    start, best, stale = 0, float("inf"), 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, best, stale = state["epoch"], state["best"], state["stale"]
    mask = base.build_hf_band_mask(torch.device("cuda"))
    x, y = train
    vx, vy = valid
    fx, fy = focus
    for epoch in range(start, EPOCHS):
        if stale >= 10:
            break
        model.train()
        for step, idx in enumerate(torch.randperm(len(x)).split(96)):
            if step % 32 == 0:
                guard()
            chosen = torch.randint(len(fx), (32,), device="cuda")
            original = x[idx].float().cuda()
            target = torch.cat((y[idx].float().cuda(), fy[chosen]))
            optimizer.zero_grad(set_to_none=True)
            prediction = model(torch.cat((original, fx[chosen])))
            loss = base.asymmetric_misoff_loss(prediction, target, mask)
            # Anchor old decisions, with extra weight on missed high-frequency triggers.
            drift = prediction[:len(idx)] - anchor(original)
            loss += 0.65 * drift.square().mean()
            error = prediction[..., :32] - target[..., :32]
            active = target[..., :32] > .45
            loss += 2.0 * (active * mask * error.neg().relu().square()).mean()
            loss += 1.5 * (active[..., :4] * error[..., :4].neg().relu().square()).mean()
            # Protect sibilants and upper harmonics even in gaps in periodic voicing.
            clean = target[..., 16:32] < .05
            loss += 2.0 * (clean * error[..., 16:].relu().square()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            score = sum(base.asymmetric_misoff_loss(model(a), b, mask).item() * len(a)
                        for a, b in zip(vx.split(64), vy.split(64))) / len(vx)
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        path = FOLDER / f"{name}_epoch_{epoch+1:02}.misoffnet"
        base.export_misoffnet_v2(model, path)
        report = bench(path)
        voice, bass, chew, mix = metrics(report)
        eligible = (report["all_passed"] and voice < thresholds[0]
                    and chew >= thresholds[2] and mix >= thresholds[3])
        print(time.strftime("%F %T"), name, epoch + 1, f"val={score:.6f}",
              f"voice_loss={voice:.3f} bass={bass:.3f} chew={chew:.3f} mix={mix:.3f}",
              f"bench={report['all_passed']} eligible={eligible}")
        stale += 1
        if score < best:
            stale, best = 0, score
        if eligible:
            path.with_suffix(".tmp").write_text(str(score))
            path.with_suffix(".tmp").replace(path.with_suffix(".score"))
        save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                  scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state(), epoch=epoch + 1, best=best,
                  stale=stale, eligible=eligible), checkpoint)



def main():
    prepare()
    torch.set_num_threads(8)
    torch.manual_seed(20261217)
    cap = min(10, guard() / 1024 - 4)
    if cap < 5:
        raise RuntimeError("Insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap * GIB / torch.cuda.get_device_properties(0).total_memory)
    print("Fine-tuning from saved students, CUDA limit", round(cap, 2), "GiB")
    parents = (0, 4, 8)
    prior = [metrics(json.loads((RUN / f"student_{i}.json").read_text())) for i in parents]
    thresholds = (min(v[0] for v in prior), 3.0, max(v[2] for v in prior), max(v[3] for v in prior))
    print("Gates: voice loss below, bass/chew/mix at least", thresholds)
    focus = extra("inputs", 44), extra("targets", 34)
    valid = load("val", "inputs", 44), load("val", "targets", 34)
    train = read_train(SHARDS)
    for parent in parents:
        refine(parent, train, valid, focus, thresholds)
    scores = sorted((float(p.read_text()), p.with_suffix(".misoffnet")) for p in FOLDER.glob("*.score"))
    if not scores:
        print("FINISHED: no model met all preservation gates. Original weights retained.")
        return
    winner = scores[0][1]
    for path in [RUN / "student_0.misoffnet", RUN / "student_4.misoffnet", winner]:
        subprocess.run(["training/.venv/bin/python", "training/evaluate_v3.py", path,
                        "--split", "val"], check=True)
    if evaluate(FOLDER, winner, "test"):
        (FOLDER / "completed.txt").write_text(winner.name + "\n")
        print("FINISHED: candidate for review", winner)


if __name__ == "__main__":
    main()
