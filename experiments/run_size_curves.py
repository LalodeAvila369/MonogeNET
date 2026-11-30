"""ROADMAP step 32: BreastMNIST training-set-size curves.

Trains each model on stratified fractions of the training set (validation and test
sets stay complete) and writes one JSON per run to ``runs/size_curves/``. Finished
runs are skipped, so the script can be stopped and restarted.

    python experiments/run_size_curves.py --size 224 --epochs 20 --seeds 0 1 --batch-size 16

Order: seed, then fraction, then model, so a complete curve for seed 0 exists first.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from monogenet.complexity import count_parameters
from monogenet.data import MedMNISTDataset, stratified_subset
from monogenet.models import MonogenicResNet18, PhaseCNN, ResNet18, SmallCNN
from monogenet.train import TrainConfig, evaluate, fit, set_seed

MODELS = {
    "small_cnn": lambda: SmallCNN(1, 2),
    "resnet18": lambda: ResNet18(1, 2, "imagenet"),
    "mono_resnet18": lambda: MonogenicResNet18(1, 2, wavelengths=(4.0, 8.0, 16.0)),
    "phase_cnn": lambda: PhaseCNN(1, 2),
}


class PeakMemory:
    """Peak resident memory (MB) of this process while the ``with`` block runs (needs psutil)."""

    def __enter__(self) -> "PeakMemory":
        self.peak_mb: float | None = None
        try:
            import psutil

            self._proc, self._stop = psutil.Process(), threading.Event()
        except ImportError:
            return self
        self.peak_mb = 0.0

        def sample() -> None:
            while not self._stop.is_set():
                self.peak_mb = max(self.peak_mb or 0.0, self._proc.memory_info().rss / 2**20)
                time.sleep(0.2)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.peak_mb is not None:
            self._stop.set()
            self._thread.join()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="breastmnist")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--out", default="runs/size_curves")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_full = MedMNISTDataset(args.dataset, "train", args.size)
    val = MedMNISTDataset(args.dataset, "val", args.size)
    test = MedMNISTDataset(args.dataset, "test", args.size)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)

    for seed in args.seeds:
        for fraction in args.fractions:
            subset = stratified_subset(train_full, fraction, seed=seed)
            for name in args.models:
                path = out / f"{args.dataset}_{args.size}_{name}_f{fraction:g}_s{seed}.json"
                if path.exists():
                    continue
                cfg = TrainConfig(dataset=args.dataset, size=args.size, model=name, epochs=args.epochs,
                                  batch_size=args.batch_size, lr=args.lr, seed=seed)
                set_seed(seed)
                model = MODELS[name]()
                gen = torch.Generator().manual_seed(seed)
                loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, generator=gen)
                start = time.time()
                with PeakMemory() as mem:
                    history = fit(model, loader, val_loader, cfg)
                seconds = time.time() - start
                result = {
                    "config": cfg.__dict__, "fraction": fraction, "n_train": len(subset),
                    "params": count_parameters(model), "train_seconds": seconds,
                    "peak_rss_mb": mem.peak_mb, "val": evaluate(model, val_loader),
                    "test": evaluate(model, test_loader), "history": history,
                }
                path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(f"{name:14s} f={fraction:<5g} seed={seed} n={len(subset):3d} "
                      f"test acc={result['test']['acc']:.3f} auc={result['test']['auc']:.3f} "
                      f"{seconds:6.0f}s peak={mem.peak_mb and round(mem.peak_mb)}MB", flush=True)


if __name__ == "__main__":
    main()
