"""Footstep segmentation + per-footstep sample extraction.

The same functions are used for simulated trials and for real Go2 logs
(see ros2_ws/.../bag_to_npz.py, which writes the same array names), so the
analysis pipeline is identical in sim and on the robot.

Required arrays in a trial file (all sampled at 500 Hz, N samples):
    t (N,)  tau (N,12)  cur (N,12)  q (N,12)  dq (N,12)  ff (N,4)
    acc (N,3)  gyro (N,3)  base_xyz (N,3)  est_xy (N,2)
Simulation-only (ground truth): foot_xyz (N,4,3)
Real robot: est_foot_xy (N,4,2) may be given instead (pose estimate + forward kinematics).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

PRE, POST = 20, 80          # samples before / after touchdown (40 ms / 160 ms at 500 Hz)
WIN = PRE + POST
LEGS = ["FL", "FR", "RL", "RR"]
CHANNEL_NAMES = (["tau_hip", "tau_thigh", "tau_calf", "cur_hip", "cur_thigh", "cur_calf",
                  "dq_hip", "dq_thigh", "dq_calf", "q_hip", "q_thigh", "q_calf", "foot_force"]
                 + ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
                 + ["ff_other1", "ff_other2", "ff_other3"])
CHANNEL_GROUPS = {
    "torque": [0, 1, 2],
    "current": [3, 4, 5],
    "joint_kin": [6, 7, 8, 9, 10, 11],
    "foot_contact": [12, 19, 20, 21],
    "imu": [13, 14, 15, 16, 17, 18],
}


def detect_touchdowns(ff: np.ndarray, hz: float = 500.0, min_stance=0.08, min_swing=0.05):
    """Hysteresis contact detection on raw foot-force counts, calibrated per trial.

    Returns list (per leg) of (touchdown_idx, liftoff_idx) tuples.
    """
    out = []
    for leg in range(ff.shape[1]):
        x = ff[:, leg].astype(np.float64)
        lo_lvl, hi_lvl = np.percentile(x, 5), np.percentile(x, 90)
        th_on = lo_lvl + 0.35 * (hi_lvl - lo_lvl)
        th_off = lo_lvl + 0.20 * (hi_lvl - lo_lvl)
        state, start, last_off = False, 0, -10 ** 9
        steps = []
        for i, v in enumerate(x):
            if not state and v > th_on and (i - last_off) >= min_swing * hz:
                state, start = True, i
            elif state and v < th_off:
                state = False
                if (i - start) >= min_stance * hz:
                    steps.append((start, i))
                last_off = i
        out.append(steps)
    return out


def leg_channels(z, leg):
    j = slice(3 * leg, 3 * leg + 3)
    others = [k for k in range(4) if k != leg]
    return np.concatenate([z["tau"][:, j], z["cur"][:, j], z["dq"][:, j], z["q"][:, j],
                           z["ff"][:, leg:leg + 1], z["acc"], z["gyro"], z["ff"][:, others]], axis=1)


def extract_trial(path: str):
    z = dict(np.load(path, allow_pickle=False))
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    defects = meta.get("layout", {}).get("defects", [])
    speed = float(meta.get("speed", 0.5))
    n = len(z["t"])
    tds = detect_touchdowns(z["ff"])
    X, S, rows = [], [], []
    if "foot_xyz" in z:
        est_err = z["est_xy"] - z["base_xyz"][:, :2]        # pose-estimate error at each sample
    for leg in range(4):
        ch = leg_channels(z, leg)
        for (i0, i1) in tds[leg]:
            if i0 - PRE < 0 or i0 + POST > n:
                continue
            w = ch[i0 - PRE: i0 + POST]
            k = min(i0 + 10, n - 1)                              # foot settled 20 ms after touchdown
            if "foot_xyz" in z:
                fx, fy = z["foot_xyz"][k, leg, 0], z["foot_xyz"][k, leg, 1]
                ex, ey = fx + est_err[k, 0], fy + est_err[k, 1]
            else:
                # real robot: no ground truth foot position -> label from the estimated position
                # (keep pose error small: LIO + start mark; drop footsteps near void edges in analysis)
                ex, ey = z["est_foot_xy"][k, leg]
                fx, fy = ex, ey
            lab, dsz, ddp, dk, dedge, did = 0, 0.0, 0.0, 0.0, np.nan, -1
            for di, d in enumerate(defects):
                h = d["size"] / 2
                if abs(fx - d["cx"]) <= h and abs(fy - d["cy"]) <= h:
                    lab, dsz, ddp, dk, did = 1, d["size"], d["depth"], d["k_raw"], di
                    dedge = h - max(abs(fx - d["cx"]), abs(fy - d["cy"]))
            X.append(w)
            onehot = np.zeros(4)
            onehot[leg] = 1
            S.append(np.concatenate([onehot, [speed]]))
            rows.append(dict(leg=leg, td_idx=i0, stance_len=(i1 - i0) / 500.0, true_x=fx, true_y=fy,
                             est_x=ex, est_y=ey, label=lab, def_size=dsz, def_depth=ddp, def_k=dk,
                             def_edge=dedge, def_id=did))
    return np.asarray(X, np.float32), np.asarray(S, np.float32), rows, meta


def build_dataset(regime: str, root: str):
    files = sorted(glob.glob(os.path.join(root, "data", "raw", regime, "*.npz")))
    Xs, Ss, cols = [], [], {}
    for f in files:
        X, S, rows, meta = extract_trial(f)
        if meta.get("fell"):
            print("QC: skipping fallen trial", f)
            continue
        # QC: physically impossible readings (sim contact-solver artefact / real sensor glitch)
        if len(X) and (not np.isfinite(X).all() or np.abs(X[:, :, 12]).max() > 5000):
            print("QC: skipping trial with impossible foot-force readings", f)
            n_qc = cols.setdefault("_qc", [])
            n_qc.append(os.path.basename(f))
            continue
        if len(X) == 0:
            continue
        Xs.append(X)
        Ss.append(S)
        extra = dict(layout=meta["layout_seed"], speed=meta["speed"], y_offset=meta["y_offset"], lam=meta["lam"])
        for r in rows:
            r.update(extra)
            for k, v in r.items():
                cols.setdefault(k, []).append(v)
    X = np.concatenate(Xs)
    S = np.concatenate(Ss)
    qc = cols.pop("_qc", [])
    cols = {k: np.asarray(v) for k, v in cols.items()}
    out = os.path.join(root, "data", f"footsteps_{regime}.npz")
    np.savez_compressed(out, X=X.astype(np.float16), S=S, qc_excluded=np.array(qc), **cols)
    print(f"{regime}: {len(files)} trials ({len(qc)} excluded by QC) -> {len(X)} footsteps, "
          f"defect fraction {cols['label'].mean():.3f} -> {out}")
    return out


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for reg in sys.argv[1:]:
        build_dataset(reg, root)
