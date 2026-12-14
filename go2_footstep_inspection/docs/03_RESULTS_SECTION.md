# Results

> **Read before use.** Every number below comes from the MuJoCo simulation in this repository (`results/tables.md`, `results/summary.json`). None comes from the physical robot.
>
> Voids are modeled as spring-mounted cover plates with stiffness from plate theory. Unless stated otherwise, results are for a **compliant mock-up regime** (E_eff = 30 MPa, i.e. λ = 0.001 × normal concrete). There a void cover deflects 0.01–2.4 mm under a 100 N footstep.
>
> Section 4.8 shows that detection mostly disappears at real-concrete stiffness. The abstract's assumed figures (85.1% accuracy, 81.4% localization) are **not** reproduced here. Replace them with the values below, and add the real-robot values once Stage 2 of the test plan is done.
>
> Figure and table numbers refer to `results/figures/` and `results/tables.md`; renumber them to fit your manuscript.

---

## 4.1 Simulated dataset

**Trials.**
- The simulated Go2 (MuJoCo Menagerie model, 15.2 kg plus a random 0–2 kg payload) trotted along 8 m inspection lanes made of sixteen 0.5 × 0.8 m concrete panels.
- 70% of panels (except the first) contained one square void. Plan size was 10, 20 or 30 cm, and cover depth 2, 4 or 6 cm, at a random position.
- Each of 50 layouts was walked at 0.3, 0.5 and 0.7 m/s, in three lateral passes (−12, 0, +12 cm): 450 trials in total.
- No trial ended in a fall. Two trials (0.4%) were excluded by a pre-defined quality-control rule for physically impossible contact-force readings (> 5000 N, a contact-solver artifact).

**Footsteps.**
- Touchdown detection on the noisy, uncalibrated foot-force signal found 99% of planned footsteps, with a median timing error of 6 ms.
- This produced 91,697 footsteps, of which 9.5% landed on a void.

**Splits and exclusions.**
- Data were split by layout: 35 training, 5 validation and 10 test layouts (18,339 test footsteps, 104 test voids). No panel appears in more than one split.
- Footsteps whose center lay within one foot radius (2.2 cm) of a void boundary (7% of all footsteps) were excluded from training and from footstep-level metrics. In the rigid-patch model, a foot straddling the boundary contacts the step edge of the cover, which produces an unphysical signal (Section 4.7). They were kept for map building.
- The test set for footstep classification therefore holds 17,088 footsteps, 1,080 (6.3%) of them defective. A classifier that always answers "sound" would score 93.7% accuracy, so balanced accuracy, F1, AUROC and AUPRC are the primary metrics.

## 4.2 Footstep signatures of subsurface voids

**Mean signals (Fig. 2).** Compared with sound concrete, footsteps on a large shallow void (30 cm, 2 cm deep) showed:
- a delayed and larger foot-force peak, followed by a deeper unloading dip about 50 ms after touchdown;
- an additional vertical-acceleration transient in the body IMU about 25 ms after touchdown;
- greater knee flexion in the first 20 ms of stance.

Deeper (6 cm) voids produced much smaller differences.

**Two mechanisms.** Effect sizes on interior footsteps point to two separate mechanisms:
1. **Quasi-static compliance** dominated for large shallow voids. For example, mean knee angle 30–160 ms after touchdown had Cohen's d = +0.42 for 30 cm / 2 cm.
2. **High-frequency ringing** of the light cover plate dominated for small voids. For example, high-frequency vertical acceleration had d = +1.48 for 10 cm / 2 cm.

The second mechanism depends on the lumped cover model, whose resonance (about 290 Hz for a 10 cm / 6 cm cover) falls near the 250 Hz Nyquist limit of 500 Hz logging. Real concrete covers resonate in the kHz range with nanometer-scale amplitudes.

## 4.3 Footstep classification: model comparison

**Main result (Table 3, Fig. 3).** With the shared training budget (10 epochs, early stopping on validation AUPRC), the **1D-CNN performed best** on the held-out layouts:
- accuracy 99.6 ± 0.1%;
- balanced accuracy 98.2 ± 0.3%;
- F1 96.9 ± 0.5%;
- AUROC 0.997 ± 0.000;
- AUPRC 0.986 ± 0.003 (mean ± SD over three seeds).

Its confusion matrix (seed 0, Fig. 8) had 24 false alarms among 16,008 sound footsteps (0.15%) and 29 misses among 1,080 defective footsteps (2.7%).

**The other models:**

| model | balanced accuracy | F1 | AUROC |
|---|---|---|---|
| Transformer | 86.2 ± 2.6% | 77.7 ± 3.2% | 0.960 ± 0.014 |
| LSTM | 81.3 ± 7.0% | 67.8 ± 10.0% | 0.923 ± 0.041 |
| feature-based gradient-boosting (GBM) baseline | 87.1 ± 0.5% | 81.4 ± 0.5% | 0.976 |

The LSTM was the least stable across seeds.

**Bootstrap comparison (Table 4).** On seed-ensembled predictions, with a layout-level bootstrap, the 1D-CNN's advantage was significant over every other model:
- over the Transformer: ΔAUROC = −0.016, 95% CI [−0.026, −0.005];
- over the GBM baseline: −0.020 [−0.027, −0.012];
- over the LSTM: −0.049 [−0.064, −0.032].

**The ranking depends on the training budget (Table 10b).** With 30 epochs (seed 0):
- Transformer: AUROC 0.943 → 0.996, balanced accuracy 82.9% → 96.7%;
- LSTM: 0.941 → 0.995, balanced accuracy 82.6% → 96.3%;
- 1D-CNN: 0.997 → 0.999.

So at a fixed small budget the convolutional model learns much faster. Given enough training, all three architectures reach AUROC ≥ 0.995 in this setting. The ordering in the abstract (Transformer best) is therefore **not supported** by this simulation.

## 4.4 Effect of defect size and depth

**Footstep recall (Table 5, Fig. 4)** fell with cover depth and rose with void size, as plate theory predicts (compliance ∝ size² / depth³).

1D-CNN:
- detected essentially all footsteps on 2 and 4 cm-deep voids of 20 and 30 cm (99.7–100%);
- detected 94.9% at 30 cm / 6 cm;
- detected only 75.9% at 20 cm / 6 cm, the stiffest well-sampled condition (about 40 µm deflection at 100 N);
- kept specificity at 99.8%.

The Transformer and LSTM at the 10-epoch budget, and the GBM baseline, lost most of their sensitivity on 6 cm-deep voids (12–43% at 20 cm, 22–29% at 30 cm).

**Small voids.** Recall on 10 cm voids was high but rests on very few interior footsteps (n = 17, 11 and 7 for 2, 4 and 6 cm). Most footsteps on a 10 cm void touch its boundary. It is also partly carried by the cover-ringing mechanism of Section 4.2, so it should not be read as evidence that small, deep voids are detectable.

## 4.5 Effect of walking speed

**Speeds seen in training (Table 6, Fig. 5).** Footstep classification was nearly insensitive to speed when that speed was in the training set. 1D-CNN balanced accuracy was 98.5%, 98.1% and 97.7% at 0.3, 0.5 and 0.7 m/s (AUROC 0.997–0.999). The weaker models degraded more at 0.7 m/s (Transformer balanced accuracy 87.8% → 82.9%).

**Unseen speeds (Table 10).** Generalization to a speed absent from training was clearly worse:
- training without 0.3 m/s data and testing at 0.3 m/s: AUROC 0.917, balanced accuracy 83.2%, F1 57.2%;
- holding out 0.7 m/s: AUROC 0.974, balanced accuracy 90.0%.

Walking speed changes the footstep signal more than a shallow void does, so a deployed system should either be trained at its operating speeds or condition on speed explicitly.

## 4.6 Defect localization

**Map building.** Per-footstep probabilities were fused with the robot's estimated foot positions into 2.5 cm-resolution maps. The pose estimate had about 2 cm bias plus 1.5 cm slowly varying error, emulating LiDAR-inertial odometry. Each map fused the three lateral passes at one speed (Fig. 6).

**Definitions.**
- A void counts as *observable* if at least one footstep landed on it.
- *Localization accuracy* is the critical success index: CSI = TP / (TP + FN + FP), counted over observable voids. A void is a true positive when a predicted region overlaps its footprint dilated by 5 cm.

**Results for the 1D-CNN (Table 7).** Pooled over speeds:
- localization accuracy (CSI) 85.5%;
- defect-level F1 92.1%;
- precision 90.8–96.2% and recall 84.8–95.9%, depending on speed;
- median centroid error 2.9 cm (0.3 m/s), 4.4 cm (0.5 m/s) and 6.9 cm (0.7 m/s);
- 0.5–1.3 false alarms per 10 m².

The pooled CSI of the other models was 68.6% (GBM), 59.7% (Transformer) and 46.9% (LSTM). Their lower footstep precision turns into many more false-alarm regions (3.7–9.9 per 10 m² for the LSTM and Transformer).

**Coverage limits what can be found.** Footsteps only sample four narrow tracks, so even three lateral passes stepped on just 95.2%, 90.4% and 77.9% of the 104 test voids at 0.3, 0.5 and 0.7 m/s. Faster walking means longer strides. Over *all* voids, including those never stepped on, the 1D-CNN found 80.8%, 82.4% and 74.7%.

**By size and depth (Table 8).** Among stepped-on voids, the 1D-CNN localized:
- 100% of 30 cm voids at every depth;
- 89–100% of 20 cm voids;
- 50–73% of 10 cm voids.

## 4.7 Which onboard signals carry the information

**Ablation (Table 9, 1D-CNN, seed 0).** Trained on one sensor group at a time:
- **Joint kinematics alone** (joint angles and velocities) matched the full model: AUROC 0.999, balanced accuracy 98.1%.
- Foot-contact force alone: AUROC 0.980.
- IMU alone: AUROC 0.977.
- Estimated joint torque alone: AUROC 0.811.
- Motor current alone: AUROC 0.816.

Torque and current carry nearly the same information. On the real Go2 they are the same measurement, because `tau_est` is computed from motor current and no per-motor current is published.

**Baseline referencing.** Subtracting a causal running baseline (the mean of the previous 20 footsteps of the same leg) slightly reduced performance in simulation (AUROC 0.990 vs 0.997). The simulation has no slow sensor drift for it to remove. Its value can only be judged on real data.

**Boundary footsteps (Table 3b).** Scored on *all* test footsteps, including those within one foot radius of a void boundary, the 1D-CNN reached balanced accuracy 89.3% and AUROC 0.896, and the other models 73.5–78.5% and 0.75–0.83. Footsteps that only partly overlap a void remain the main source of footstep-level errors. On a real robot their labels are also uncertain, given the centimeter-level pose error.

## 4.8 Effect of cover stiffness: from mock-up to real concrete

**Setup.** To test whether the method can carry over to real concrete, the full pipeline was repeated at five cover stiffnesses: λ = E_eff / 30 GPa from 0.0003 to 1, with 30 layouts each at 0.5 m/s (Table 11, Fig. 7).

**Softest covers.** Detection was strong only at the two softest levels:
- λ = 0.0003: 1D-CNN AUROC 0.969, GBM 0.991;
- λ = 0.001: 0.846 and 0.954.

These sweep values are lower than in the main experiment at the same stiffness (Section 4.3), because each sweep level has about six times less training data. With this smaller dataset the feature-based GBM outperformed the 1D-CNN at every level.

**Stiffer covers and the stiffness cap.**
- For λ ≥ 0.01 the 1D-CNN fell to AUROC 0.67–0.70.
- The GBM stayed on a plateau of about 0.91–0.92. That plateau is an artifact of the stiffness cap (2 × 10⁶ N/m) needed for numerical stability. It lets capped covers deflect about 50 µm and ring at a few hundred Hz, far more than plate theory allows.

**Rigid control.** In the control, covers stiffer than the cap at λ = 1 were made rigid, which is the physically closer limit for real concrete (≤ 2.4 µm deflection):
- AUROC fell to 0.592 ± 0.019 (1D-CNN) and 0.647 (GBM);
- AUPRC was 0.093 and 0.108, barely above the 0.073 prevalence of void footsteps;
- balanced accuracy was 55–60%.

Part of the remaining above-chance AUROC comes from layout regularities, not from the voids themselves. For example, 17.7% of sound footsteps but no void footsteps fall near panel joints, where small level steps exist.

**Conclusion.** In this simulation, normal walking signals separate voided from sound panels only when the cover over the void is compliant enough to deflect by tens of micrometers or more. That is reached in soft mock-up specimens, or with very shallow and wide delaminations in degraded concrete. It is **not** reached for typical voids under sound normal-strength concrete.

## 4.9 Summary of findings

1. **Compliant-defect regime (E_eff = 30 MPa).**
   - Proprioceptive footstep signals from normal trotting identified defective footsteps with up to 98.2% balanced accuracy and AUROC 0.997 (1D-CNN).
   - They localized stepped-on voids with 85.5% localization accuracy (CSI), 92.1% F1 and a 3–7 cm median centroid error.
2. **Sensitivity** increased with void size and decreased with cover depth. The method was robust across trained walking speeds, but degraded at speeds it had not seen.
3. **Architecture.** With a fixed small training budget, the 1D-CNN clearly outperformed the LSTM and Transformer. With three times the budget, all three reached AUROC ≥ 0.995.
4. **Coverage.** Feet sample only part of the floor. 4.8–22.1% of voids were never stepped on, even with three lateral passes.
5. **Real concrete.** At real-concrete stiffness, detection fell to near chance (rigid control: AUROC 0.59–0.65, AUPRC ≈ prevalence). The approach is therefore expected to need compliant defects (delaminations, debonded or rocking slabs, mock-ups) or additional excitation and sensing. Physical tests are required to confirm this.

---

## Suggested revision of the abstract (replace the assumed numbers)

> … The method is evaluated in a physics simulation of the Unitree Go2 trotting over concrete panels with artificial voids of different sizes (10–30 cm) and cover depths (2–6 cm), modeled as compliant cover plates. Estimated joint torque, motor current, joint kinematics, foot-contact force and inertial signals are recorded at 500 Hz, segmented into individual footsteps, and classified by 1D-CNN, LSTM and Transformer models. Predictions are fused with the robot's pose estimate into defect maps. On held-out layouts of compliant specimens, the 1D-CNN achieves 98.2% balanced accuracy (AUROC 0.997) and localizes 85.5% of stepped-on voids (F1 92.1%, median error 3–7 cm). With a longer training budget, the LSTM and Transformer reach similar AUROC. Performance decreases with cover depth and at walking speeds not seen in training. A stiffness study shows that detection requires the cover over a void to deflect by tens of micrometers or more under a footstep, which holds for compliant or delaminated covers but not for voids beneath sound normal-strength concrete. A real-robot study on mock-up and cast specimens is outlined …

(If your Stage-1 and Stage-2 real-robot tests are done before submission, report those numbers in the abstract and keep the simulation as supporting evidence.)
