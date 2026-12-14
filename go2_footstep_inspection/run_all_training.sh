#!/bin/bash
# Reproduces every trained model / metric used in the results section (after run_all_sims.sh + ml/footsteps.py).
# Boundary footsteps (centre within one foot radius of a void edge) are excluded from training and
# footstep metrics; see ml/train.py::boundary_mask.
set -e
cd "$(dirname "$0")"
python3 ml/train.py main --models gbm cnn transformer lstm --seeds 0 1 2
python3 ml/train.py unseen_speed            # uses the model with best validation AUPRC
python3 ml/train.py ablation
python3 ml/train.py sweep --models best gbm --seeds 0 1 2
python3 ml/train.py long_budget --seeds 0   # training-budget sensitivity (30 epochs)
python3 ml/train.py sweep --models best gbm --seeds 0 1 2   # second call adds the rigid control
