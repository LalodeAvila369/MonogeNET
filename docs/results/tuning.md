# BreastMNIST-224 hyper-parameter tuning (validation set only)

Selection metric: mean validation AUC over the last 3 epochs (78 validation images). 3 seeds per trial,
batch size 16, Adam, cosine schedule, weight decay 1e-4. The test set was **not** used. Cells: mean ± sd over seeds.
Reproduce with `python experiments/run_tuning.py run A`, then `run B --model <m> --lr <lr> --epochs <ep>`.

## Caveat: run-to-run noise is larger than the seed spread

`mono_resnet18` at lr 3e-4, 40 epochs, default architecture was run twice with identical configuration and seeds
(once in Stage A, once as the Stage B "default"): **0.962 ± 0.004** vs **0.929 ± 0.012**. The PhaseCNN default
reproduced exactly (0.854 in both). So the monogenic ResNet is not bit-reproducible on the GPU (cause not
investigated), and differences below about 0.03 between its trials should be treated as noise. The 0.962 is
likely optimistic; 0.93-0.96 is the honest range for that setting.

## Stage A: learning rate x epochs (default architectures)

| model | 3e-4, 20 ep | 3e-4, 40 ep | 1e-3, 20 ep | 1e-3, 40 ep | 3e-3, 20 ep | 3e-3, 40 ep |
|---|---|---|---|---|---|---|
| small_cnn | 0.899 ± 0.010 | 0.915 ± 0.007 | 0.906 ± 0.004 | 0.915 ± 0.007 | 0.898 ± 0.005 | 0.911 ± 0.009 |
| resnet18 | 0.940 ± 0.011 | 0.966 ± 0.015 | 0.943 ± 0.011 | 0.947 ± 0.007 | 0.931 ± 0.008 | 0.957 ± 0.011 |
| mono_resnet18 | 0.948 ± 0.016 | 0.962 ± 0.004 | 0.918 ± 0.014 | 0.921 ± 0.005 | 0.917 ± 0.015 | 0.939 ± 0.013 |
| phase_cnn | 0.771 ± 0.031 | 0.804 ± 0.034 | 0.854 ± 0.019 | 0.813 ± 0.012 | 0.845 ± 0.014 | 0.854 ± 0.008 |

Chosen: 40 epochs everywhere (20 is never better); lr 3e-4 for the ResNets, 1e-3 for SmallCNN, 3e-3 for PhaseCNN.
40 epochs was the longest tried, so longer may be better still.

## Stage B: monogenic-specific choices (one factor at a time)

`mono_resnet18` (lr 3e-4, 40 epochs):

| trial | val AUC |
|---|---|
| sigma_onf 0.75 | 0.954 ± 0.006 |
| sigma_onf 0.35 | 0.951 ± 0.006 |
| wavelengths 8-16-32 | 0.950 ± 0.018 |
| sharpness 5 | 0.949 ± 0.023 |
| wavelengths 6-12-24 | 0.948 ± 0.014 |
| frozen bank + threshold | 0.947 ± 0.009 |
| frozen bank (f0, sigma) | 0.947 ± 0.007 |
| wavelengths 4-16 | 0.945 ± 0.016 |
| wavelengths 3-6-12 | 0.938 ± 0.021 |
| wavelengths 4-8-16-32 | 0.936 ± 0.003 |
| default (4-8-16, replace) | 0.929 ± 0.012 (Stage A: 0.962 ± 0.004) |
| concat mode | 0.928 ± 0.006 |
| taper 0.1 | 0.913 ± 0.014 |

Nothing separates from the default beyond the noise described above. In particular, freezing the bank costs nothing
measurable, so learnability is not shown to help here. Only taper 0.1 looks worse.

`phase_cnn` (lr 3e-3, 40 epochs):

| trial | val AUC | train time (s) |
|---|---|---|
| PhaseBlock in last two stages only | 0.918 ± 0.004 | 98 |
| features ps, pa, phase, energy | 0.900 ± 0.005 | 325 |
| wavelengths 3-6-12 | 0.858 ± 0.012 | 227 |
| wavelengths 4-8-16 | 0.857 ± 0.014 | 242 |
| wavelengths 6-9-13 | 0.857 ± 0.021 | 241 |
| PhaseBlock in first stage only | 0.854 ± 0.016 | 45 |
| default (all stages, ps + pa) | 0.854 ± 0.008 | 238 |
| taper 0.1 | 0.832 ± 0.023 | 254 |

For reference, SmallCNN (same width/depth, plain convolutions) scores 0.915. Reading: a PhaseBlock in the first
stage costs about 0.06 AUC; in the deeper stages it is on par with a convolution (0.918 vs 0.915) and cheaper than
all-PhaseBlock. Adding phase and energy to the features recovers most of the gap, which suggests PS/PA alone
discard information the classifier needs.
