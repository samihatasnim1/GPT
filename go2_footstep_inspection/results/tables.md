## Table 1 – Expected static deflection of the void cover under a 100 N footstep

| void size | depth | real concrete (λ=1) | λ=0.01 | mock-up λ=0.001 (main) |
|---|---|---|---|---|
| 10 cm | 2 cm | 0.269 µm | 26.9 µm | 269 µm |
| 10 cm | 4 cm | 0.0336 µm | 3.36 µm | 33.6 µm |
| 10 cm | 6 cm | 0.00996 µm | 0.996 µm | 9.96 µm |
| 20 cm | 2 cm | 1.08 µm | 108 µm | 1.08e+03 µm |
| 20 cm | 4 cm | 0.134 µm | 13.4 µm | 134 µm |
| 20 cm | 6 cm | 0.0398 µm | 3.98 µm | 39.8 µm |
| 30 cm | 2 cm | 2.42 µm | 242 µm | 2.42e+03 µm |
| 30 cm | 4 cm | 0.302 µm | 30.2 µm | 302 µm |
| 30 cm | 6 cm | 0.0896 µm | 8.96 µm | 89.6 µm |

## Table 2 – Main dataset (λ = 0.001)

| split | layouts | trials | footsteps | defective footsteps |
|---|---|---|---|---|
| train | 35 | 314 | 64311 | 6128 (9.5%) |
| val | 5 | 44 | 9047 | 927 (10.2%) |
| test | 10 | 90 | 18339 | 1668 (9.1%) |

## Table 3 – Footstep classification on held-out test layouts (mean ± SD over 3 seeds)

| model | params | accuracy | balanced_accuracy | precision | recall | f1 | auroc | auprc | train time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN | 130241 | 99.6 ± 0.1 | 98.2 ± 0.3 | 97.2 ± 0.6 | 96.6 ± 0.6 | 96.9 ± 0.5 | 99.7 ± 0.0 | 98.6 ± 0.3 | 100 |
| LSTM | 76673 | 96.3 ± 0.9 | 81.3 ± 7.0 | 73.2 ± 5.9 | 64.1 ± 14.0 | 67.8 ± 10.0 | 92.3 ± 4.1 | 73.2 ± 11.8 | 170 |
| Transformer | 112513 | 97.3 ± 0.4 | 86.2 ± 2.6 | 83.0 ± 5.6 | 73.5 ± 5.3 | 77.7 ± 3.2 | 96.0 ± 1.4 | 83.6 ± 3.8 | 185 |
| Feature+GBM (baseline) | – | 97.8 ± 0.1 | 87.1 ± 0.5 | 89.5 ± 1.0 | 74.7 ± 1.0 | 81.4 ± 0.5 | 97.6 ± 0.0 | 88.1 ± 0.2 | 7 |

Threshold per model/seed chosen on validation layouts (max F1). Footsteps within one foot radius of a void boundary are excluded (Table 3b scores them too). Accuracy alone is inflated by class imbalance: always predicting 'sound' scores 93.7% on these test footsteps.

Model used for secondary analyses (highest mean validation AUPRC): **1D-CNN**.

## Table 4 – AUROC of seed-ensembled models, 95% CI from layout-level bootstrap (1000 resamples)

| model | AUROC | 95% CI | Δ vs best model | 95% CI of Δ |
|---|---|---|---|---|
| 1D-CNN | 0.998 | [0.994, 1.000] | +0.000 | [+0.000, +0.000] |
| LSTM | 0.949 | [0.934, 0.966] | -0.049 | [-0.064, -0.032] |
| Transformer | 0.982 | [0.972, 0.992] | -0.016 | [-0.026, -0.005] |
| Feature+GBM (baseline) | 0.977 | [0.970, 0.986] | -0.020 | [-0.027, -0.012] |

## Table 5 – Recall (detection rate of defective footsteps) by void size and depth, per model (seeds averaged, each seed at its own threshold); specificity on sound footsteps in last column

| model | 10cm/2cm | 10cm/4cm | 10cm/6cm | 20cm/2cm | 20cm/4cm | 20cm/6cm | 30cm/2cm | 30cm/4cm | 30cm/6cm | specificity |
|---|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN | 100.0 | 100.0 | 100.0 | 100.0 | 99.7 | 75.9 | 100.0 | 100.0 | 94.9 | 99.8 |
| LSTM | 90.2 | 84.8 | 61.9 | 99.4 | 56.2 | 12.2 | 98.6 | 74.0 | 22.5 | 98.5 |
| Transformer | 86.3 | 93.9 | 95.2 | 100.0 | 75.3 | 37.0 | 100.0 | 93.2 | 24.2 | 98.9 |
| Feature+GBM (baseline) | 100.0 | 100.0 | 90.5 | 100.0 | 79.9 | 42.6 | 99.9 | 89.3 | 28.7 | 99.4 |

n (defective test footsteps per cell): 10cm/2cm: 17, 10cm/4cm: 11, 10cm/6cm: 7, 20cm/2cm: 109, 20cm/4cm: 96, 20cm/6cm: 101, 30cm/2cm: 257, 30cm/4cm: 246, 30cm/6cm: 236

## Table 6 – Classification by walking speed (mean ± SD over seeds)

| model | speed (m/s) | accuracy | balanced acc. | F1 | AUROC |
|---|---|---|---|---|---|
| 1D-CNN | 0.3 | 99.7 ± 0.0 | 98.5 ± 0.3 | 97.6 ± 0.3 | 0.997 ± 0.000 |
| 1D-CNN | 0.5 | 99.6 ± 0.0 | 98.1 ± 0.3 | 96.8 ± 0.4 | 0.998 ± 0.001 |
| 1D-CNN | 0.7 | 99.4 ± 0.1 | 97.7 ± 0.4 | 95.5 ± 1.0 | 0.999 ± 0.000 |
| LSTM | 0.3 | 96.0 ± 0.7 | 81.5 ± 6.7 | 66.7 ± 8.5 | 0.924 ± 0.040 |
| LSTM | 0.5 | 96.6 ± 1.1 | 81.8 ± 7.2 | 70.2 ± 11.5 | 0.929 ± 0.045 |
| LSTM | 0.7 | 96.4 ± 0.9 | 80.0 ± 7.4 | 67.2 ± 11.3 | 0.916 ± 0.039 |
| Transformer | 0.3 | 97.7 ± 0.4 | 87.8 ± 2.8 | 80.6 ± 3.7 | 0.968 ± 0.014 |
| Transformer | 0.5 | 97.1 ± 0.4 | 85.9 ± 2.8 | 76.5 ± 3.1 | 0.957 ± 0.014 |
| Transformer | 0.7 | 96.8 ± 0.4 | 82.9 ± 1.8 | 72.5 ± 2.2 | 0.942 ± 0.013 |
| Feature+GBM (baseline) | 0.3 | 98.0 ± 0.1 | 87.3 ± 0.5 | 82.4 ± 0.7 | 0.981 ± 0.001 |
| Feature+GBM (baseline) | 0.5 | 97.8 ± 0.1 | 87.5 ± 0.9 | 81.8 ± 1.0 | 0.977 ± 0.000 |
| Feature+GBM (baseline) | 0.7 | 97.6 ± 0.2 | 85.9 ± 0.3 | 78.7 ± 1.4 | 0.961 ± 0.000 |

## Table 7 – Defect localisation on test layouts (3 lateral passes fused per speed; mean ± SD over seeds)

| model | speed | coverage (stepped-on defects) | localisation accuracy (CSI) | precision | recall | F1 | median centroid error (cm) | false alarms / 10 m² | cell IoU |
|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN | 0.3 | 95.2 ± 0.0 | 82.1 ± 4.5 | 96.2 ± 0.7 | 84.8 ± 4.4 | 90.1 ± 2.7 | 2.9 ± 0.1 | 0.5 ± 0.1 | 52.0 ± 3.1 |
| 1D-CNN | 0.5 | 90.4 ± 0.0 | 87.1 ± 1.8 | 95.2 ± 1.3 | 91.1 ± 1.3 | 93.1 ± 1.0 | 4.4 ± 0.0 | 0.7 ± 0.2 | 57.5 ± 1.8 |
| 1D-CNN | 0.7 | 77.9 ± 0.0 | 87.3 ± 5.5 | 90.8 ± 6.2 | 95.9 ± 0.6 | 93.1 ± 3.2 | 6.9 ± 0.0 | 1.3 ± 1.0 | 54.0 ± 1.2 |
| LSTM | 0.3 | 95.2 ± 0.0 | 38.3 ± 6.2 | 49.5 ± 4.6 | 63.0 ± 12.0 | 55.1 ± 6.7 | 3.4 ± 0.1 | 9.9 ± 1.7 | 30.6 ± 7.7 |
| LSTM | 0.5 | 90.4 ± 0.0 | 50.8 ± 9.1 | 64.9 ± 6.6 | 69.5 ± 11.8 | 66.9 ± 8.4 | 5.1 ± 0.2 | 5.5 ± 1.0 | 34.9 ± 9.0 |
| LSTM | 0.7 | 77.9 ± 0.0 | 51.7 ± 7.2 | 66.0 ± 4.9 | 70.4 ± 10.6 | 67.8 ± 6.5 | 7.8 ± 0.3 | 4.6 ± 0.9 | 32.7 ± 7.3 |
| Transformer | 0.3 | 95.2 ± 0.0 | 60.8 ± 7.5 | 76.9 ± 7.5 | 75.1 ± 8.9 | 75.4 ± 5.6 | 3.4 ± 0.1 | 3.7 ± 1.8 | 38.9 ± 2.9 |
| Transformer | 0.5 | 90.4 ± 0.0 | 58.4 ± 7.2 | 69.9 ± 7.3 | 78.7 ± 9.4 | 73.5 ± 5.6 | 4.9 ± 0.2 | 5.2 ± 2.1 | 40.9 ± 2.3 |
| Transformer | 0.7 | 77.9 ± 0.0 | 60.0 ± 4.3 | 72.4 ± 9.9 | 79.0 ± 4.4 | 74.9 ± 3.3 | 7.5 ± 0.1 | 4.2 ± 2.0 | 37.1 ± 0.8 |
| Feature+GBM (baseline) | 0.3 | 95.2 ± 0.0 | 71.8 ± 0.9 | 87.8 ± 1.5 | 79.8 ± 0.8 | 83.6 ± 0.6 | 3.2 ± 0.1 | 1.7 ± 0.3 | 36.9 ± 1.6 |
| Feature+GBM (baseline) | 0.5 | 90.4 ± 0.0 | 71.4 ± 2.7 | 83.6 ± 2.9 | 83.0 ± 0.9 | 83.3 ± 1.8 | 4.7 ± 0.2 | 2.4 ± 0.5 | 41.7 ± 1.1 |
| Feature+GBM (baseline) | 0.7 | 77.9 ± 0.0 | 62.6 ± 1.5 | 78.5 ± 3.6 | 75.7 ± 1.2 | 77.0 ± 1.2 | 7.5 ± 0.1 | 2.7 ± 0.6 | 39.3 ± 0.9 |

**Pooled over speeds** (mean over seeds): 1D-CNN CSI 85.5%, F1 92.1%; LSTM CSI 46.9%, F1 63.3%; Transformer CSI 59.7%, F1 74.6%; Feature+GBM (baseline) CSI 68.6%, F1 81.3%

## Table 8 – 1D-CNN: share of stepped-on defects localised, by size × depth (all speeds, seeds pooled)

| size \ depth | 2 cm | 4 cm | 6 cm |
|---|---|---|---|
| 10 cm | 69% (n=93) | 73% (n=63) | 50% (n=42) |
| 20 cm | 100% (n=108) | 99% (n=102) | 89% (n=108) |
| 30 cm | 100% (n=126) | 100% (n=99) | 100% (n=81) |

## Table 9 – Sensor ablation (1D-CNN, seed 0)

| input | channels | balanced acc. | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|
| all signals (reference) | 22 | 98.6 | 97.5 | 0.997 | 0.989 |
| only_torque | | 69.7 | 45.5 | 0.811 | 0.473 |
| only_current | | 69.6 | 48.4 | 0.816 | 0.490 |
| only_joint_kin | | 98.1 | 96.6 | 0.999 | 0.993 |
| only_foot_contact | | 89.1 | 82.4 | 0.980 | 0.889 |
| only_imu | | 91.1 | 82.2 | 0.977 | 0.831 |
| all_baseline_ref | | 94.0 | 90.9 | 0.990 | 0.955 |

## Table 10 – Generalisation to an unseen walking speed (1D-CNN, seed 0)

| held-out speed | balanced acc. | F1 | AUROC | same speed seen in training (Table 6, AUROC) |
|---|---|---|---|---|
| 0.3 m/s | 83.2 | 57.2 | 0.917 | 0.997 |
| 0.7 m/s | 90.0 | 77.4 | 0.974 | 0.999 |

## Table 10b – Training-budget sensitivity (seed 0): 10 epochs (main protocol) vs 30 epochs

| model | AUROC @10 ep | AUROC @30 ep | balanced acc. @10 | balanced acc. @30 | F1 @10 | F1 @30 | epochs run @30 |
|---|---|---|---|---|---|---|---|
| 1D-CNN | 0.997 | 0.999 | 98.6 | 99.4 | 97.5 | 99.0 | 29 |
| Transformer | 0.943 | 0.996 | 82.9 | 96.7 | 75.7 | 95.3 | 30 |
| LSTM | 0.941 | 0.995 | 82.6 | 96.3 | 72.5 | 94.1 | 30 |

## Table 3b – Same models scored on ALL test footsteps, including boundary footsteps (mean ± SD over seeds)

| model | balanced acc. | F1 | AUROC |
|---|---|---|---|
| 1D-CNN | 89.3 ± 0.1 | 86.7 ± 0.2 | 0.896 ± 0.014 |
| LSTM | 73.5 ± 5.5 | 58.4 ± 9.3 | 0.754 ± 0.026 |
| Transformer | 78.5 ± 1.6 | 68.5 ± 2.1 | 0.806 ± 0.010 |
| Feature+GBM (baseline) | 78.0 ± 0.5 | 69.6 ± 0.7 | 0.828 ± 0.001 |

## Table 11 – Effect of cover stiffness (λ = E_eff / 30 GPa; 30 layouts per level, v = 0.5 m/s, mean ± SD over seeds)

| λ | E_eff | plate-theory deflection of softest void (30 cm, 2 cm deep) at 100 N | model | balanced acc. | F1 | AUROC | AUPRC (prevalence) |
|---|---|---|---|---|---|---|---|
| 1.0 | 30000 MPa | 2.42 µm | 1D-CNN | 62.0 ± 0.5 | 18.7 ± 0.8 | 0.669 ± 0.017 | 0.131 (0.073) |
| 1.0 | 30000 MPa | 2.42 µm | Feature+GBM (baseline) | 74.4 ± 0.0 | 57.6 ± 0.0 | 0.917 ± 0.000 | 0.631 (0.073) |
| 0.1 | 3000 MPa | 24.2 µm | 1D-CNN | 60.3 ± 1.7 | 19.2 ± 1.2 | 0.668 ± 0.021 | 0.116 (0.071) |
| 0.1 | 3000 MPa | 24.2 µm | Feature+GBM (baseline) | 71.2 ± 0.0 | 54.1 ± 0.0 | 0.908 ± 0.000 | 0.616 (0.071) |
| 0.01 | 300 MPa | 242 µm | 1D-CNN | 57.8 ± 3.9 | 18.0 ± 4.2 | 0.701 ± 0.012 | 0.130 (0.072) |
| 0.01 | 300 MPa | 242 µm | Feature+GBM (baseline) | 73.8 ± 0.0 | 61.6 ± 0.0 | 0.919 ± 0.000 | 0.696 (0.072) |
| 0.001 | 30 MPa | 2.42e+03 µm | 1D-CNN | 69.3 ± 2.4 | 50.7 ± 2.2 | 0.846 ± 0.017 | 0.551 (0.073) |
| 0.001 | 30 MPa | 2.42e+03 µm | Feature+GBM (baseline) | 84.9 ± 0.0 | 76.7 ± 0.0 | 0.954 ± 0.000 | 0.834 (0.073) |
| 0.0003 | 9 MPa | 8.06e+03 µm | 1D-CNN | 89.2 ± 3.0 | 79.9 ± 4.4 | 0.969 ± 0.006 | 0.878 (0.074) |
| 0.0003 | 9 MPa | 8.06e+03 µm | Feature+GBM (baseline) | 95.4 ± 0.0 | 93.5 ± 0.0 | 0.991 ± 0.000 | 0.965 (0.074) |
| 1 (control: covers stiffer than the cap made rigid) | 30 GPa | ≤ 2.4 µm (treated as 0) | 1D-CNN | 55.3 ± 1.5 | 15.3 ± 0.9 | 0.592 ± 0.019 | 0.093 (0.073) |
| 1 (control: covers stiffer than the cap made rigid) | 30 GPa | ≤ 2.4 µm (treated as 0) | Feature+GBM (baseline) | 59.7 ± 0.0 | 18.1 ± 0.0 | 0.647 ± 0.000 | 0.108 (0.073) |

Stiffness is capped at K_MAX = 2×10⁶ N/m for numerical stability, so at λ ≥ 0.01 many covers are *more* compliant in simulation than plate theory predicts (≈ 50 µm instead of ≤ 2.4 µm at λ = 1); the capped rows are therefore upper bounds. The rigid control row is the physically closer estimate for real concrete.
