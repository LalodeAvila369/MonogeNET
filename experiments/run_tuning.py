"""Hyper-parameter tuning on BreastMNIST (validation set only; the test set is never used).

    python experiments/run_tuning.py run A                  # stage A: lr x epochs for all models
    python experiments/run_tuning.py run B --lr 0.001 --epochs 30
    python experiments/run_tuning.py summary                # rank trials by validation AUC

Selection metric: mean validation AUC over the last 3 epochs (``val_auc_last3``), which is less
optimistic than the best epoch. Each (trial, seed) is one JSON in ``runs/tuning/``; finished
trials are skipped and interrupted ones resume from their per-epoch checkpoint, so re-running
the same command continues where it stopped. ``progress.jsonl`` is an append-only event log.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from monogenet.complexity import count_parameters
from monogenet.data import MedMNISTDataset
from monogenet.models import MonogenicResNet18, PhaseCNN, ResNet18, SmallCNN
from monogenet.train import TrainConfig, fit, set_seed

BUILDERS = {
    "small_cnn": lambda **kw: SmallCNN(1, 2, **kw),
    "resnet18": lambda **kw: ResNet18(1, 2, "imagenet", **kw),
    "mono_resnet18": lambda **kw: MonogenicResNet18(1, 2, **kw),
    "phase_cnn": lambda **kw: PhaseCNN(1, 2, **kw),
}
OUT = Path("runs/tuning")


def trial(model: str, tag: str, lr: float, epochs: int, weight_decay: float = 1e-4, **kwargs: Any) -> dict[str, Any]:
    return {"id": f"{model}__{tag}", "model": model, "kwargs": kwargs, "lr": lr, "epochs": epochs, "weight_decay": weight_decay}


def stage_a(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Shared training hyper-parameters: learning rate x epochs, for every model (default architectures)."""
    return [
        trial(m, f"lr{lr:g}_ep{ep}", lr, ep)
        for m in ("small_cnn", "resnet18", "mono_resnet18", "phase_cnn")
        for lr in (3e-4, 1e-3, 3e-3)
        for ep in (20, 40)
    ]


def stage_b(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Monogenic-specific choices, one factor at a time, at the lr/epochs chosen in stage A."""
    lr, ep = args.lr, args.epochs
    t = lambda m, tag, **kw: trial(m, tag, lr, ep, **kw)  # noqa: E731
    out = [t("mono_resnet18", "default", wavelengths=(4.0, 8.0, 16.0))]
    for wl in ((3.0, 6.0, 12.0), (8.0, 16.0, 32.0), (6.0, 12.0, 24.0), (4.0, 8.0, 16.0, 32.0), (4.0, 16.0)):
        out.append(t("mono_resnet18", "wl" + "-".join(f"{w:g}" for w in wl), wavelengths=wl))
    out += [
        t("mono_resnet18", "concat", wavelengths=(4.0, 8.0, 16.0), mode="concat"),
        t("mono_resnet18", "frozen_bank", wavelengths=(4.0, 8.0, 16.0), learn_f0=False, learn_sigma=False),
        t("mono_resnet18", "frozen_all", wavelengths=(4.0, 8.0, 16.0), learn_f0=False, learn_sigma=False, learn_threshold=False),
        t("mono_resnet18", "sigma0.35", wavelengths=(4.0, 8.0, 16.0), sigma_onf=0.35),
        t("mono_resnet18", "sigma0.75", wavelengths=(4.0, 8.0, 16.0), sigma_onf=0.75),
        t("mono_resnet18", "sharp5", wavelengths=(4.0, 8.0, 16.0), sharpness=5.0),
        t("mono_resnet18", "taper0.1", wavelengths=(4.0, 8.0, 16.0), taper=0.1),
    ]
    out.append(t("phase_cnn", "default"))
    for wl in ((3.0, 6.0, 12.0), (4.0, 8.0, 16.0), (6.0, 9.0, 13.0)):
        out.append(t("phase_cnn", "wl" + "-".join(f"{w:g}" for w in wl), wavelengths=wl))
    out += [
        t("phase_cnn", "first_stage_only", phase_stages=(0,)),
        t("phase_cnn", "last_two_stages", phase_stages=(2, 3)),
        t("phase_cnn", "features_ps_pa_phase_energy", features=("ps", "pa", "phase", "energy")),
        t("phase_cnn", "taper0.1", taper=0.1),
    ]
    return out


STAGES = {"A": stage_a, "B": stage_b}


def last3(history: list[dict[str, Any]], key: str = "val_auc") -> float:
    return st.mean(r[key] for r in history[-3:])


def run(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    def log(**event: object) -> None:
        with open(OUT / "progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **event}) + "\n")

    trials = [t for t in STAGES[args.stage](args) if args.model is None or t["model"] == args.model]
    train = MedMNISTDataset("breastmnist", "train", args.size)
    val_loader = DataLoader(MedMNISTDataset("breastmnist", "val", args.size), batch_size=args.batch_size)
    log(event="start", stage=args.stage, n_trials=len(trials), seeds=args.seeds, device=device, args={k: v for k, v in vars(args).items() if k != "fn"})
    for spec in trials:
        for seed in args.seeds:
            rid = f"{spec['id']}_s{seed}"
            path, ckpt = OUT / f"{rid}.json", OUT / f"{rid}.ckpt.pt"
            if path.exists():
                continue
            cfg = TrainConfig(dataset="breastmnist", size=args.size, model=spec["model"], epochs=spec["epochs"],
                              batch_size=args.batch_size, lr=spec["lr"], weight_decay=spec["weight_decay"], seed=seed, device=device)
            log(event="resume" if ckpt.exists() else "run_start", run=rid)
            set_seed(seed)
            model = BUILDERS[spec["model"]](**spec["kwargs"])
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=gen)
            start = time.time()
            history = fit(model, loader, val_loader, cfg, checkpoint=str(ckpt),
                          on_epoch=lambda rec, rid=rid: log(event="epoch", run=rid, **rec))
            result = {
                "id": spec["id"], "seed": seed, "spec": {k: spec[k] for k in ("model", "lr", "epochs", "weight_decay")},
                "kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in spec["kwargs"].items()},
                "params": count_parameters(model), "train_seconds": time.time() - start, "stage": args.stage,
                "val_auc_last3": last3(history), "val_auc_best": max(r["val_auc"] for r in history),
                "val_acc_last3": last3(history, "val_acc"), "history": history,
            }
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            ckpt.unlink(missing_ok=True)
            log(event="run_done", run=rid, val_auc_last3=result["val_auc_last3"], seconds=result["train_seconds"])
            print(f"{rid:62s} val AUC(last3)={result['val_auc_last3']:.3f}  best={result['val_auc_best']:.3f}  {result['train_seconds']:5.0f}s", flush=True)


def summary(args: argparse.Namespace) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in OUT.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        groups[d["id"]].append(d)
    rows = []
    for tid, runs in groups.items():
        v = [r["val_auc_last3"] for r in runs]
        rows.append((tid, st.mean(v), st.pstdev(v) if len(v) > 1 else float("nan"), len(v),
                     st.mean(r["val_auc_best"] for r in runs), st.mean(r["train_seconds"] for r in runs)))
    model_filter = args.model
    print(f"{'trial':58s} {'val AUC (last 3 ep)':>20s} {'n':>2s} {'best-ep':>8s} {'sec':>5s}")
    for tid, mean, sd, n, best, sec in sorted(rows, key=lambda r: (r[0].split('__')[0], -r[1])):
        if model_filter and not tid.startswith(model_filter):
            continue
        print(f"{tid:58s} {mean:11.3f} ± {sd:5.3f} {n:>2d} {best:8.3f} {sec:5.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("stage", choices=list(STAGES))
    r.add_argument("--size", type=int, default=224)
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--model", default=None, choices=list(BUILDERS), help="only run trials of this model")
    r.add_argument("--lr", type=float, default=1e-3, help="stage B: lr from stage A")
    r.add_argument("--epochs", type=int, default=20, help="stage B: epochs from stage A")
    r.set_defaults(fn=run)
    s = sub.add_parser("summary")
    s.add_argument("--model", default=None)
    s.set_defaults(fn=summary)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
