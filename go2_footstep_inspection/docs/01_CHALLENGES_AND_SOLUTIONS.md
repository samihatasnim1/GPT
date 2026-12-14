# Challenges of footstep-based subsurface defect detection with the Unitree Go2, and how this work addresses them

Each challenge has a status:
- **ADDRESSED**: solved and tested in this work's simulation and code.
- **PARTLY**: mitigated, with limits stated.
- **OPEN**: a known limitation to state in the paper.

The sources of the numbers are given in brackets, pointing to `results/tables.md` and `docs/03_RESULTS_SECTION.md`.

---

## C1. Physical detectability: will concrete over a void "feel" different to a 15 kg robot? (most important) — PARTLY

**Problem.** The Go2 sees a void only through extra local compliance (deflection) or vibration of the concrete cover under a footstep. Real concrete is very stiff (E ≈ 30 GPa). Treat the cover over a void as a clamped plate. A 100 N footstep (typical Go2 trot peak) then deflects it by only:

| void (plan) | cover depth | deflection, real concrete |
|---|---|---|
| 30 cm | 2 cm | ≈ 2.4 µm |
| 30 cm | 6 cm | ≈ 0.09 µm |
| 10 cm | 2 cm | ≈ 0.27 µm |

Those deflections are far below what joint encoders, `tau_est` (estimated joint torque) or foot-force sensors can resolve. Hammer sounding and chain drag work for a different reason: they excite cover-plate resonances at roughly 1–10 kHz. The Go2 publishes `rt/lowstate` at about 500 Hz, so its Nyquist limit is 250 Hz, far below those resonances.

**What this work does.**
1. **Physics-based defect model.** Each defect is modeled as a spring-mounted cover plate. The stiffness comes from plate theory, with a stiffness scale λ = E_eff / 30 GPa (`sim/world.py`).
2. **Stiffness sweep.** I ran the full pipeline from real concrete (λ = 1) down to a soft mock-up (λ = 0.0003). This shows where detection starts to work (Table 11, Fig. 7).
3. **A "go / no-go" Stage-1 test before collecting a big dataset.** It uses the `signal_check` node and `analysis/signal_check_report.py` (see `02_REAL_WORLD_TEST_PLAN.md`).

**What the simulation found** (Table 11, Fig. 7):
- With soft mock-up covers (λ ≤ 0.001), detection is strong: AUROC 0.85–0.99.
- With rigid covers at real-concrete stiffness, it collapses to near chance: AUROC 0.59–0.65, AUPRC ≈ prevalence.

**Two simulation artifacts found and handled:**
1. **Void boundary.** A foot straddling the boundary of a rigid "patch" catches the step edge. Footsteps within 2.2 cm of a boundary are therefore excluded from training and metrics (`ml/train.py::boundary_mask`).
2. **Stiffness cap.** The cap needed for numerical stability inflates detection at λ ≥ 0.01. A rigid control quantifies this.

Check for both kinds of artifact in any simulation you report.

**What you must do in the paper.** State clearly that the main simulated results come from **compliant (mock-up) specimens**, not normal-strength concrete. Report the stiffness sweep alongside them. A 2-µm effect will not show up on real slabs just because the classifier is a Transformer.

**Ways to improve physical sensitivity on the real robot** (options to test in Stage 1):
- **Choose defects that are physically detectable:**
  - shallow delaminations (cover ≤ 2 cm);
  - debonded overlays and toppings;
  - loose or rocking slabs and pavers over voids or wash-outs;
  - hollow-sounding tiles.

  These are real inspection targets. They respond with rigid-body rocking or large compliance, not plate bending.
- **Raise the excitation.** Walk faster, or use a gait with a higher swing height or a harder touchdown (Go2 sport-mode gait options). With an EDU robot and low-level control, you could add a deliberate "tap" step.
- **Record at the highest rate available.** Check whether your firmware publishes `rt/lowstate` at 500 Hz or more. Never use the low-rate `lf/` topics.

---

## C2. Which signals actually exist on the Go2 — ADDRESSED (with a wording change)

**Problem.** The abstract lists "joint torque, motor current, foot-contact estimates and inertial signals". On the Go2:

| abstract term | Go2 field (`unitree_go/msg/LowState`) | note |
|---|---|---|
| joint torque | `motor_state[i].tau_est` | estimated from motor current inside the motor driver |
| motor current | — | **no per-motor current field.** `power_a` is only the total battery current |
| foot contact | `foot_force[4]` (raw int16), `foot_force_est[4]` | uncalibrated, with a different offset and gain per foot |
| inertial | `imu_state.accelerometer / gyroscope / quaternion` | body IMU |
| joint kinematics | `motor_state[i].q / dq` | |

**Solution.**
- Treat "torque" and "current" as **one** signal on the real robot: `cur = tau_est / Kt` in `bag_to_npz.py`.
- Reword the abstract to say *"estimated joint torque (derived from motor current)"*.
- The ablation (Table 9) shows how much each signal group contributes, so you can justify the choice.
- Calibrate each foot-force sensor: log 10 s standing on four feet, then standing with a known extra payload. Fit a gain and offset per foot.

---

## C3. Splitting walking into individual footsteps — ADDRESSED

**Problem.** Foot-force readings are noisy raw counts with per-foot offsets. Touchdowns must be found reliably so the time windows line up across footsteps.

**Solution** (`ml/footsteps.py::detect_touchdowns`, also used online):
- hysteresis thresholds calibrated per trial (5th and 90th percentile levels);
- minimum stance time 80 ms and minimum swing time 50 ms;
- a fixed window from 40 ms before to 160 ms after touchdown (100 samples at 500 Hz).

**Result in simulation:** 99% of planned footsteps were found, with a median touchdown timing error of 3 samples (6 ms).

---

## C4. Knowing *where* each footstep landed — ADDRESSED in sim, PARTLY on the real robot

**Problem.** A 10 cm void needs foot positions accurate to a few centimeters. Leg odometry drifts, and the L1 LiDAR's point cloud is sparse.

**Solution.**
- Foot position = pose estimate ⊕ forward kinematics (`foot_position_body` from `/sportmodestate`).
- Pose estimate from LiDAR-inertial odometry (FAST-LIO2 or Point-LIO on `/utlidar/cloud` + `/utlidar/imu`). Re-zero it at a taped start mark on every trial.
- The defect map fuses footsteps with a Gaussian footprint (σ = 3 cm) on a 2.5 cm grid, so single noisy footsteps are smoothed.
- The simulation injects a realistic pose error: a 2 cm per-run bias plus a 1.5 cm slowly varying error.
- For ground truth on the real robot, measure void positions with a tape measure in the lane frame. Leave out footsteps within about 3 cm of a void edge when scoring, because their labels are ambiguous.

---

## C5. Coverage: the feet only touch four narrow tracks — ADDRESSED

**Problem.** Only the ground under a foot is inspected. A 10 cm void between the foot tracks is never stepped on, so it cannot be found.

**Solution.**
- Make **three lateral passes** per lane (offsets −12, 0 and +12 cm) and fuse them into one map.
- Report **coverage** (the share of defects stepped on at least once) separately from detection.
- Report localization recall over *all* defects as well as over *stepped-on* defects (Table 7).

---

## C6. Confounders that look like defects — ADDRESSED in sim, must be controlled on the real robot

**Problem.** Many things besides a void change footstep signals:
- surface friction and texture;
- slab joints and small level steps;
- payload;
- battery voltage;
- motor temperature (which changes `tau_est`);
- walking speed;
- the robot's own controller adapting to the ground.

**Solution.**
- The simulation randomizes friction (μ 0.5–0.9 per panel), level steps (±1.5 mm per panel), payload (0–2 kg), gait period (±3%), and foot-force sensor gain and offset.
- Walking speed is given to the models as an input. Even so, the unseen-speed test (Table 10) shows a clear drop: AUROC 0.917 at an unseen 0.3 m/s, against 0.997 when that speed was in training. **Collect real data at every speed you will use.**
- A causal **per-run baseline referencing** option subtracts the mean of the previous 20 footsteps of the same leg (`ml/train.py::baseline_reference`; result in Table 9).
- On the real robot:
  - randomize trial order;
  - alternate sound and void specimens;
  - include sound specimens with several surface finishes;
  - log motor temperature and battery voltage, and stop above about 60 °C;
  - balance runs across battery levels.

---

## C7. Honest evaluation: no data leakage — ADDRESSED

**Problem.** Splitting at random by footstep puts nearly identical footsteps from the same panel and pass in both the training and test sets. That inflates accuracy.

**Solution.**
- Split by **layout** (one physical set of panels): 35 train, 5 validation and 10 test layouts.
- Pick the decision threshold on the validation layouts only.
- Report balanced accuracy, F1, AUROC and AUPRC alongside accuracy. Only about 10% of footsteps are defective, so always answering "sound" already scores about 90% accuracy.
- On the real robot, use **leave-one-specimen-out** cross-validation.

---

## C8. Ground-truth specimens — OPEN (planning item)

**Problem.** Concrete specimens with known voids take time to make. Concrete needs about 28 days to cure, and a 60 × 60 × 10 cm slab weighs about 86 kg. Field sites need an independent reference method.

**Solution options.** See `02_REAL_WORLD_TEST_PLAN.md` §3:
- quick mock-up specimens for pipeline validation, buildable within a week;
- cast slabs with XPS foam inserts at known depths;
- or a field deck whose delaminations were mapped by chain drag or hammer sounding (ASTM D4580), GPR or impact-echo.

---

## C9. Sim-to-real gap — OPEN

Models trained in this simulation cannot be deployed on the real Go2 directly:
- this simulator uses its own trot controller, not Unitree's;
- its contact model differs from the real rubber foot;
- its sensor noise models are approximations.

Use the simulation to design the experiment and validate the pipeline. Then **train and evaluate on real data**. Optionally, pre-train on simulation and fine-tune on real data.

---

## C10. Safety — must be handled

- Lane edges and specimen height steps must be flush (≤ 3 mm) or ramped.
- Keep the Unitree remote in hand: its emergency damping overrides everything.
- `trial_runner` aborts if roll or pitch exceeds 20°, on a timeout, or on a message to `/footstep/estop`.
- Never test on a real elevated deck without the owner's permission and fall protection.
