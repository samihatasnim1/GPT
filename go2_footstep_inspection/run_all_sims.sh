#!/bin/bash
# Reproduces every simulated dataset used in the results section.
set -e
cd "$(dirname "$0")"
# Main experiment: compliant mock-up regime (E_eff = 0.001 x 30 GPa), 50 layouts x 3 speeds x 3 lateral passes
python3 sim/run_sim.py --regime main --lam 0.001 --layouts 0-49 --speeds 0.3 0.5 0.7 --offsets -0.12 0 0.12
# Stiffness sweep: 30 layouts x 1 speed x 3 passes per stiffness level (lam = 1 is real concrete)
for lam in 1.0 0.1 0.01 0.001 0.0003; do
  python3 sim/run_sim.py --regime sweep_lam$lam --lam $lam --layouts 100-129 --speeds 0.5 --offsets -0.12 0 0.12
done
python3 sim/run_sim.py --regime sweep_lam1.0_rigid --lam 1.0 --clip rigid --layouts 100-129 --speeds 0.5 --offsets -0.12 0 0.12
