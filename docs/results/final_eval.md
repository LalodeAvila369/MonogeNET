# BreastMNIST-224 final test evaluation of the tuned models

Configurations from the validation-only tuning ([tuning.md](tuning.md)); 40 epochs, batch size 16, Adam with cosine
schedule, weight decay 1e-4, training split only, best-validation-AUC weights restored, then the 156-image test
split scored once. 5 seeds (10-14, disjoint from the tuning seeds 0-2). Cells: mean ± sd over seeds [min-max].
The majority class is 73.1% of the test set. Reproduce with `python experiments/run_final_eval.py run` and `summary`.

| model | params | test AUC | test acc | val AUC | train s |
|---|---|---|---|---|---|
| small_cnn | 97,650 | 0.891 ± 0.008 [0.88-0.90] | 0.823 ± 0.029 | 0.934 | 23 |
| resnet18 | 11,171,266 | 0.883 ± 0.011 [0.88-0.90] | 0.831 ± 0.036 | 0.968 | 80 |
| mono_resnet18 | 11,205,795 | 0.880 ± 0.011 [0.87-0.90] | 0.837 ± 0.019 | 0.960 | 105 |
| phase_cnn (all stages, PS+PA) | 66,603 | 0.796 ± 0.031 [0.75-0.83] | 0.783 ± 0.021 | 0.873 | 242 |
| phase_cnn (last two stages) | 67,986 | **0.918 ± 0.011** [0.91-0.94] | 0.832 ± 0.035 | 0.956 | 97 |
| phase_cnn (PS+PA+phase+energy) | 131,211 | 0.843 ± 0.018 [0.81-0.86] | 0.767 ± 0.074 | 0.943 | 322 |

## Reading

* **PhaseBlock in the last two stages is the best model**, 0.027 AUC above SmallCNN (same width and depth, plain
  convolutions) with 30% fewer parameters, and the per-seed ranges do not overlap (0.91-0.94 vs 0.88-0.90).
  It is suggestive, not conclusive: the sd covers seed variation only, not the sampling noise of a 156-image test set,
  and this variant was picked among 8 PhaseCNN variants on validation.
* **MonogenicResNet18 equals ResNet-18** (0.880 vs 0.883). The learnable front end does not help on this dataset.
* **PhaseBlock in every stage hurts** (0.796), and the validation gain of the 4-feature variant (0.900 in tuning)
  did not hold on test (0.843). Validation AUC on 78 images overstated those two.
* Validation AUC is optimistic for every model (about 0.04-0.08 above test), as expected after selecting on it.
* Test accuracies of about 0.83 are modest next to the 0.731 majority rate, so AUC is the more informative column.
* Tuning did not improve the ResNets on test: ResNet-18 scored 0.899 untuned (2 seeds, step 32) and 0.883 tuned.
