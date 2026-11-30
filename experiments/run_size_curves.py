"""ROADMAP step 32: BreastMNIST training-set-size curves.

Trains each model on stratified fractions of the training set (validation and test
sets stay complete) and writes one JSON per run to ``runs/size_curves/``. Finished
runs are skipped, so the script can be stopped and restarted.

    python experiments/run_size_curves.py --size 224 --epochs 20 --seeds 0 1 --batch-size 16

Order: seed, then fraction, then model, so a complete curve for seed 0 exists first.

Crash safety (just re-run the same command to continue):
* a finished run is a JSON file and is skipped;
* a run in progress has ``<run>.ckpt.pt``, saved atomically after every epoch, and
  resumes from the last completed epoch (optimizer, scheduler, RNG states included);
* ``progress.jsonl`` is an append-only log with one line per epoch and per event, with
  timestamps, so the history survives restarts.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime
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
    ap.add_argument("--device", default="auto", help="'auto' (cuda if available), 'cuda' or 'cpu'")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(**event: object) -> None:
        """Append one timestamped JSON line to progress.jsonl (and echo it)."""
        event = {"time": datetime.now().isoformat(timespec="seconds"), **event}
        with open(out / "progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    log(event="start", args=vars(args), device=device,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)
    print(f"device: {device}", flush=True)
    train_full = MedMNISTDataset(args.dataset, "train", args.size)
    val = MedMNISTDataset(args.dataset, "val", args.size)
    test = MedMNISTDataset(args.dataset, "test", args.size)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    run_id = lambda name, fraction, seed: f"{args.dataset}_{args.size}_{name}_f{fraction:g}_s{seed}"  # noqa: E731

    for seed in args.seeds:
        for fraction in args.fractions:
            subset = stratified_subset(train_full, fraction, seed=seed)
            for name in args.models:
                rid = run_id(name, fraction, seed)
                path, ckpt = out / f"{rid}.json", out / f"{rid}.ckpt.pt"
                if path.exists():
                    continue
                resumed = ckpt.exists()
                cfg = TrainConfig(dataset=args.dataset, size=args.size, model=name, epochs=args.epochs,
                                  batch_size=args.batch_size, lr=args.lr, seed=seed, device=device)
                log(event="resume" if resumed else "run_start", run=rid)
                set_seed(seed)
                model = MODELS[name]()
                gen = torch.Generator().manual_seed(seed)
                loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, generator=gen)
                start = time.time()
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                with PeakMemory() as mem:
                    history = fit(model, loader, val_loader, cfg, checkpoint=str(ckpt),
                                  on_epoch=lambda rec, rid=rid: log(event="epoch", run=rid, **rec))
                seconds = time.time() - start
                result = {
                    "config": cfg.__dict__, "fraction": fraction, "n_train": len(subset),
                    "params": count_parameters(model), "train_seconds": seconds,
                    "peak_rss_mb": mem.peak_mb, "resumed": resumed,
                    "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
                    "val": evaluate(model, val_loader, device), "test": evaluate(model, test_loader, device),
                    "history": history,
                }
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
                os.replace(tmp, path)  # atomic: a crash never leaves a half-written result
                ckpt.unlink(missing_ok=True)
                log(event="run_done", run=rid, test=result["test"], seconds=seconds)
                print(f"{name:14s} f={fraction:<5g} seed={seed} n={len(subset):3d} "
                      f"test acc={result['test']['acc']:.3f} auc={result['test']['auc']:.3f} "
                      f"{seconds:6.0f}s gpu_peak={result['peak_gpu_mb'] and round(result['peak_gpu_mb'])}MB", flush=True)


if __name__ == "__main__":
    main()
