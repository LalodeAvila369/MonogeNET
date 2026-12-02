"""Final BreastMNIST-224 evaluation of the tuned configurations on the TEST set.

    python experiments/run_final_eval.py run       # train + evaluate (resumable)
    python experiments/run_final_eval.py summary   # markdown table on stdout

Configurations come from the validation-only tuning (docs/results/tuning.md). Seeds 10-14 are
disjoint from the tuning seeds (0-2). Each model is trained on the training split only; the
weights with the best validation AUC are restored, then the test split is scored once.
Crash safety is the same as in run_tuning.py: per-run JSON, per-epoch checkpoint, progress.jsonl.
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

import torch
from torch.utils.data import DataLoader

from monogenet.complexity import count_parameters
from monogenet.data import MedMNISTDataset
from monogenet.train import TrainConfig, evaluate, fit, set_seed
from run_tuning import BUILDERS

OUT = Path("runs/final")
CONFIGS = [  # (id, model, kwargs, lr)
    ("small_cnn", "small_cnn", {}, 1e-3),
    ("resnet18", "resnet18", {}, 3e-4),
    ("mono_resnet18", "mono_resnet18", {}, 3e-4),
    ("phase_cnn_default", "phase_cnn", {}, 3e-3),
    ("phase_cnn_last_two", "phase_cnn", {"phase_stages": (2, 3)}, 3e-3),
    ("phase_cnn_4feat", "phase_cnn", {"features": ("ps", "pa", "phase", "energy")}, 3e-3),
]
EPOCHS, BATCH, SIZE = 40, 16, 224


def run(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    def log(**event: object) -> None:
        with open(OUT / "progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **event}) + "\n")

    train = MedMNISTDataset("breastmnist", "train", SIZE)
    val_loader = DataLoader(MedMNISTDataset("breastmnist", "val", SIZE), batch_size=BATCH)
    test_loader = DataLoader(MedMNISTDataset("breastmnist", "test", SIZE), batch_size=BATCH)
    log(event="start", device=device, seeds=args.seeds)
    for seed in args.seeds:
        for cid, model_name, kwargs, lr in CONFIGS:
            rid = f"{cid}_s{seed}"
            path, ckpt = OUT / f"{rid}.json", OUT / f"{rid}.ckpt.pt"
            if path.exists():
                continue
            cfg = TrainConfig(dataset="breastmnist", size=SIZE, model=model_name, epochs=EPOCHS,
                              batch_size=BATCH, lr=lr, weight_decay=1e-4, seed=seed, device=device)
            log(event="resume" if ckpt.exists() else "run_start", run=rid)
            set_seed(seed)
            model = BUILDERS[model_name](**kwargs)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(train, batch_size=BATCH, shuffle=True, generator=gen)
            start = time.time()
            history = fit(model, loader, val_loader, cfg, checkpoint=str(ckpt),
                          on_epoch=lambda rec, rid=rid: log(event="epoch", run=rid, **rec))
            result = {
                "id": cid, "seed": seed, "config": cfg.__dict__,
                "kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in kwargs.items()},
                "params": count_parameters(model), "train_seconds": time.time() - start,
                "val": evaluate(model, val_loader, device), "test": evaluate(model, test_loader, device),
                "history": history,
            }
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            ckpt.unlink(missing_ok=True)
            log(event="run_done", run=rid, test=result["test"])
            print(f"{rid:32s} test AUC={result['test']['auc']:.3f} acc={result['test']['acc']:.3f} "
                  f"{result['train_seconds']:5.0f}s", flush=True)


def summary(args: argparse.Namespace) -> None:
    groups: dict[str, list[dict]] = defaultdict(list)
    for f in OUT.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        groups[d["id"]].append(d)
    print("| model | params | test AUC | test acc | val AUC | seeds | train s |")
    print("|---|---|---|---|---|---|---|")
    for cid, *_ in CONFIGS:
        r = groups.get(cid)
        if not r:
            continue
        m = lambda k, s: [d[s][k] for d in r]  # noqa: E731
        auc, acc = m("auc", "test"), m("acc", "test")
        print(f"| {cid} | {r[0]['params']:,} | {st.mean(auc):.3f} ± {st.pstdev(auc):.3f} "
              f"[{min(auc):.2f}-{max(auc):.2f}] | {st.mean(acc):.3f} ± {st.pstdev(acc):.3f} | "
              f"{st.mean(m('auc', 'val')):.3f} | {len(r)} | {st.mean(d['train_seconds'] for d in r):.0f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13, 14])
    r.set_defaults(fn=run)
    s = sub.add_parser("summary")
    s.set_defaults(fn=summary)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
