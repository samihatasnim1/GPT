# Real-world preliminary test plan: Unitree Go2 (LiDAR + IMU + ROS 2)

The goal is to answer, with real data and in about 4–6 weeks: *do the Go2's own walking signals change measurably over a subsurface void? If they do, how well can the pipeline from the simulation detect and map those voids?*

The plan has five stages, and each one has a stop/go gate. Do not skip **Stage 1**. It costs one afternoon and tells you whether the rest is worth doing (see Challenge C1).

```
Stage 0  Setup and signal access ............... 2–4 days
Stage 1  Feasibility "signal check" (go/no-go) . 1 day      <- most important
Stage 2  Specimen lane + data collection ........ 1–2 weeks (+28 days curing if casting concrete)
Stage 3  Processing, training, mapping .......... 3–5 days (code in this repo)
Stage 4  Reporting .............................. update the abstract and results with REAL numbers
```

---

## 1. What you need

### Hardware
| item | why | notes |
|---|---|---|
| Unitree Go2 (EDU strongly preferred) | the platform | `unitree_sdk2` and ROS 2 access to `rt/lowstate` are officially supported on **EDU**. On Air/Pro, check that your firmware publishes `/lowstate` before anything else (Stage 0) |
| 2+ batteries and the charger | about 1–1.5 h of walking per battery | log battery voltage, since it affects torque |
| Unitree remote | emergency stop | keep it in hand during every trial |
| Laptop with Ubuntu 22.04 and ROS 2 Humble | logging and processing | wired Ethernet to the Go2 (robot 192.168.123.161; laptop static IP, e.g. 192.168.123.99) |
| SSD, ≥ 500 GB | rosbags | about 5–15 MB/s with the LiDAR recorded |
| Tape measure, chalk line, masking tape, a 5 m straightedge | lane layout and ground truth | ±5 mm on every void position |
| Phone or GoPro on a tripod | video of every trial | for audits and finding slips or stumbles |
| Optional: a reference method (rubber hammer, chain, or a borrowed GPR / impact-echo unit) | independent defect confirmation | needed for field slabs |
| Optional: an IR thermometer | check motor temperature | `tau_est` drifts with temperature |

### Software (already in this repo unless marked)
| item | where |
|---|---|
| `unitree_ros2` + CycloneDDS 0.10.x (`unitree_go`, `unitree_api` messages) | Unitree GitHub (install) |
| FAST-LIO2 or Point-LIO configured for the L1 LiDAR (`/utlidar/cloud`, `/utlidar/imu`) → publishes `/odom_lio` | community package (install). Optional: without it, `/sportmodestate` odometry is used, which drifts more |
| `go2_footstep_logger` ROS 2 package | `ros2_ws/src/go2_footstep_logger` |
| `trial_runner`: straight constant-speed walk with lateral offset and safety aborts | package |
| `record_trial.launch.py`: rosbag (mcap) + runner | package |
| `signal_check` and `analysis/signal_check_report.py`: Stage-1 go/no-go | package and analysis |
| `bag_to_npz`: converts a bag to the same format as the simulation | package |
| `ml/footsteps.py`, `ml/train.py`, `analysis/mapping.py`: identical pipeline to the simulation | repo |
| `online_detector`: live footstep probability and defect map in RViz | package |

Build:
```bash
cd ros2_ws && source /opt/ros/humble/setup.bash && source ~/unitree_ros2/setup.sh
colcon build --packages-select go2_footstep_logger && source install/setup.bash
```

---

## 2. Stage 0: setup and signal access (gate: all signals present at the right rate)

1. Connect over Ethernet and source `unitree_ros2`. Run `ros2 topic list`. You need `/lowstate`, `/sportmodestate`, `/utlidar/cloud` and `/utlidar/imu`.
2. Run `ros2 topic hz /lowstate`. **Expect about 500 Hz.** If you only get `/lf/lowstate` (low frequency), stop: footstep analysis needs the high-rate topic.
3. Run `ros2 interface show unitree_go/msg/LowState`. Confirm the field names used in `go2_defs.py` and `bag_to_npz.py`.
4. **Leg order.** Lift each leg by hand in damping mode and watch which `motor_state` indices change. Confirm the Unitree order FR, FL, RR, RL. The code re-orders to FL, FR, RL, RR in `go2_defs.py`.
5. **Foot-force calibration.** Log 20 s of standing. Then log 20 s with a known 2 kg payload on the back. Fit a gain and offset per foot. Record the values.
6. **Trial-runner dry run.** On a plain floor, run `ros2 run go2_footstep_logger trial_runner --ros-args -p speed:=0.3 -p distance:=3.0`. Check that the robot walks straight (lateral drift < 5 cm over 3 m) and stops on its own.
7. **LIO check.** Walk 8 m. Compare the end position from `/odom_lio` (or `/sportmodestate.position`) with a tape measurement. **Target: error < 3 cm over 8 m.** If it is worse, re-zero at mid-lane marks, or shorten the lanes.

---

## 3. Specimens: three options, from fastest to most realistic

The physics (Challenge C1) says that **sound and voided normal-strength concrete will feel almost identical to the robot.** So run the experiment as a ladder, from the most detectable specimens to real concrete.

### Option A: compliant mock-up deck (about 1 week, cheap). Validates the whole pipeline.
- Build a 0.8 m × 6 m walkway from **6 mm plywood** on a 2×4 timber grid laid flat on the floor.
- "Voids" are bays where a support is missing and the plywood spans the full gap. Sizes are 10, 20 and 30 cm. Under "sound" areas, place a support every ≤ 5 cm, or put the plywood straight on the floor.
- "Depth" is varied with plywood thickness: 6, 9 and 12 mm.
- Expected deflection under a 100 N footstep (clamped plate, E ≈ 8 GPa):

| void | 6 mm plywood | 9 mm | 12 mm |
|---|---|---|---|
| 30 cm | ≈ 0.33 mm | ≈ 0.10 mm | ≈ 0.04 mm |
| 20 cm | ≈ 0.15 mm | ≈ 0.04 mm | ≈ 0.02 mm |
| 10 cm | ≈ 0.04 mm | ≈ 0.01 mm | ≈ 0.005 mm |

  This range is closest to the λ = 0.01 level of the simulation's stiffness sweep (Table 11), where the softest void deflects about 0.24 mm, so the simulation tells you roughly what to expect. For a softer, more detectable mock-up like the main simulation (up to about 2.4 mm), use 4 mm plywood or hardboard.
- Cover the whole deck with one continuous **4 mm rubber mat** so the surface is identical everywhere. You must not be able to see where the voids are.
- **Honest label in the paper:** "compliant mock-up specimens".

### Option B: loose-laid concrete pavers over voids (about 1 week). A real mechanism: loss of support.
- Lay **600 × 600 × 50 mm precast concrete pavers** on a 30 mm compacted sand bed.
- Make "voids" by removing sand under part of a paver, or by placing a 20/40 mm-thick EPS block that you later dissolve or crush. Void sizes 20 and 30 cm, at a corner or at mid-edge.
- The signal comes from **rocking and settlement** of a poorly supported slab, not plate bending. That is a genuine inspection problem (loss of support under pavements and floor slabs).

### Option C: cast concrete slabs with artificial voids (5–6 weeks including curing). The real test of the hypothesis.
- Cast **600 × 600 × 100 mm C25/30 slabs**, about 86 kg each. Use a pallet jack or two people with lifting straps.
- Put **XPS foam inserts** (10/20/30 cm square, 2 cm thick) at a top cover of 2, 4 and 6 cm. Tie them to the formwork so they don't float. Note that XPS-filled voids are slightly stiffer than air voids.
- A full factorial needs 9 void slabs plus at least 6 sound slabs from the **same batch**. Cut that down if needed: 30 cm at 2/4/6 cm depth and 10/20 cm at 2 cm depth, plus 4 sound slabs.
- Cure for 28 days. Make sure joints between slabs are flush (grind them, or use 3 mm shims and a continuous rubber mat).
- Confirm each void with hammer sounding or impact-echo, and photograph the specimen before casting.
- **Expectation from physics:** near-chance detection except possibly 30 cm / 2 cm. **A null result here is a valid, publishable finding** if Options A/B show the pipeline itself works.

### Field option (if you have access)
A parking deck or bridge deck with delaminations mapped by chain drag or hammer sounding (ASTM D4580) and marked with chalk. Get the owner's permission and use fall protection. Map the robot lanes onto the chalk grid.

---

## 4. Stage 1: feasibility signal check (gate: effect size)

Run this on whichever specimen option you build first, before collecting a big dataset.

1. Set the lateral offset so the **left feet** walk straight over the center of a 30 cm void. Use `-p y_offset:=...`. The feet are about ±14 cm from the body centerline.
2. In one terminal: `ros2 run go2_footstep_logger signal_check --ros-args -p condition:=void -p out:=void.csv`
3. In another: walk the void lane 20 times at 0.3 m/s with `trial_runner`. Then do 20 passes on an identical sound lane with `condition:=sound` and `out:=sound.csv`.
4. Run `python analysis/signal_check_report.py sound.csv void.csv`.

**Decision.**

| result for the legs that stepped on the void | action |
|---|---|
| any feature with \|Cohen's d\| ≥ 0.5 | **GO**: collect the Stage-2 dataset |
| 0.2 ≤ \|d\| < 0.5 | marginal: try a faster speed (0.7 m/s), a different gait, or a shallower or larger void; repeat |
| \|d\| < 0.2 everywhere | **NO-GO** for this specimen type: report it as a negative result and move to a more compliant specimen (Option A/B) |

---

## 5. Stage 2: data-collection protocol (mirrors the simulation design)

**Lane.** Specimens in a row, 6–8 m long, 0.8 m wide, with flush joints and a continuous mat. Put at least 1 m of sound approach at the start.

**Design per lane layout** (re-arrange the specimens to make new layouts, which also prevents the model from learning position):

| factor | levels |
|---|---|
| speed | 0.3, 0.5, 0.7 m/s |
| lateral offset | −0.12, 0, +0.12 m |
| repeats | 3 |
| layouts | ≥ 4 (re-shuffle the specimen order between layouts) |

That gives 3 × 3 × 3 × 4 = **108 trials**. Each takes about 30 s of walking plus about 60 s to reset, so roughly 3 hours of robot time spread over 2–3 sessions. Randomize the order of speed × offset × repeat inside each layout.

**Per-trial procedure.**
1. Place the robot at the taped start mark, aligned with the lane using the chalk line.
2. Run `ros2 launch go2_footstep_logger record_trial.launch.py speed:=0.5 y_offset:=0.12 trial:=L2_v0.5_y+0.12_r1`.
3. The robot walks to the end and stops, and recording stops automatically.
4. Fill in the trial log sheet: trial id, time, battery voltage, maximum motor temperature, slips or stumbles, video file, comments.
5. Every 10 trials, check the motor temperature. Pause if any motor is above about 60 °C.

**Ground truth.** Make one `lane_layout.yaml` per layout (template: `config/lane_layout_example.yaml`). It holds the start mark and every void's center, size and depth in the lane frame, measured to ±5 mm.

**Also record:**
- 2 minutes of standing (sensor offsets);
- one trial per session on a reference sound lane (session drift);
- room temperature and the floor type under the specimens.

---

## 6. Stage 3: processing (same code as the simulation)

```bash
# 1. bag -> npz (one per trial, same array names as the simulation)
ros2 run go2_footstep_logger bag_to_npz bags/L2_v0.5_y+0.12_r1 data/raw/real/L2_v0.5_y+0.12_r1.npz \
    --lane config/lane_layout_L2.yaml --speed 0.5 --y-offset 0.12
# 2. footstep dataset
python ml/footsteps.py real
# 3. train/evaluate: use LEAVE-ONE-LAYOUT-OUT (or leave-one-specimen-out) on real data
#    (edit SPLITS in ml/train.py or loop over held-out layouts)
python ml/train.py main      # after pointing load() at "real"
# 4. maps and tables
python analysis/make_results.py
```

Real-data specifics:
- Labels come from the *estimated* foot position, so leave out footsteps within 3 cm of a void edge when you report metrics.
- With about 100 trials you will have roughly 15–20 k footsteps, of which only a few hundred are on voids. Use the GBM baseline and the 1D-CNN as sanity checks. A Transformer may overfit small real datasets.
- Optionally, pre-train on the simulation and fine-tune on real data. Report it only as an ablation.

---

## 7. Stage 4: what to report

1. The Stage-1 effect sizes, per specimen type.
2. The real-data classification and localization tables, in the same format as the simulation tables.
3. The simulation results, explicitly labelled as simulation with compliant voids, plus the stiffness sweep.
4. Limitations: the physics (C1), coverage (C5), the sim-to-real gap (C9) and specimen realism.

Replace the assumed numbers in the abstract (85.1% / 81.4%) with the measured ones, and say which setting they come from.

---

## 8. Safety checklist (every session)
- [ ] Clear the area; no people within 2 m of the lane; spotter present
- [ ] Remote in hand, emergency damping tested at session start
- [ ] Joints and edges flush (≤ 3 mm); no loose mats
- [ ] Battery > 30%; motor temperature < 60 °C
- [ ] `trial_runner` tilt abort tested (lift the robot's rear slightly while it stands: it must refuse to start or must stop)
- [ ] Specimens stable and not rocking dangerously (Option B: rocking limited to a few mm)
