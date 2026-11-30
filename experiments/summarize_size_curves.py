"""Summarise runs/size_curves/*.json into a markdown table (mean over seeds, [min-max]).

    python experiments/summarize_size_curves.py > docs/results/size_curves.md
"""

from __future__ import annotations

import glob
import json
import statistics as st
import sys
from collections import defaultdict

MODELS = ["small_cnn", "resnet18", "mono_resnet18", "phase_cnn"]
FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def main(pattern: str = "runs/size_curves/*.json") -> None:
    runs = defaultdict(list)
    for path in glob.glob(pattern):
        d = json.load(open(path, encoding="utf-8"))
        runs[(d["config"]["model"], d["fraction"])].append(d)
    first = next(iter(runs.values()))[0]
    cfg = first["config"]
    seeds = sorted({d["config"]["seed"] for v in runs.values() for d in v})
    print(f"# BreastMNIST-{cfg['size']} training-set-size curves\n")
    print(f"Test set (156 images), {cfg['epochs']} epochs, batch size {cfg['batch_size']}, "
          f"lr {cfg['lr']}, seeds {seeds}, device {cfg['device']}. Cells: mean [min-max] over seeds. "
          "The majority class is 73.1% of the test set.\n")
    for metric, title in (("auc", "Test AUC"), ("acc", "Test accuracy")):
        print(f"## {title}\n")
        print("| model | " + " | ".join(f"{int(f * 100)}%" for f in FRACTIONS) + " |")
        print("|---|" + "---|" * len(FRACTIONS))
        for m in MODELS:
            cells = []
            for f in FRACTIONS:
                v = [d["test"][metric] for d in runs[(m, f)]]
                cells.append(f"{st.mean(v):.3f} [{min(v):.2f}-{max(v):.2f}]" if v else "-")
            print(f"| {m} | " + " | ".join(cells) + " |")
        print()
    print("## Cost at 100% of the training data\n")
    print("| model | parameters | peak GPU memory (MB) | train time (s) |")
    print("|---|---|---|---|")
    for m in MODELS:
        v = runs[(m, 1.0)]
        if v:
            gpu = [d["peak_gpu_mb"] for d in v if d["peak_gpu_mb"] is not None]
            print(f"| {m} | {v[0]['params']:,} | {round(max(gpu)) if gpu else '-'} | "
                  f"{round(st.mean(d['train_seconds'] for d in v))} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    main(*sys.argv[1:2])
