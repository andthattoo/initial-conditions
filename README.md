# Initial Conditions

How much of a learned computation can we put into the starting state of a fixed system?

## Latest study · A fixed local rule for MNIST

We trained only the initial state of a 14 × 14 lattice. Each site applies the same rule to itself and its eight neighbors. After 11 ticks, reading ten values at the center classified **97.10%** of the official MNIST test digits correctly.

Timing mattered. The same readout scored 8.83% one tick early and 12.42% one tick late.

[Read the study](studies/homogeneous-lattice/README.md) · [Inspect the rule](studies/homogeneous-lattice/src/lattice.py) · [Reproduce the result](studies/homogeneous-lattice/README.md#run-locally)

## Earlier studies

- [**One Machine, Three Programs**](studies/oscillator-programs/README.md) · We encoded three classifiers as oscillator states. The shared machine reproduced all 30,000 original test decisions. [Derivation](studies/oscillator-programs/reports/EXPERIMENT_27.md) · [Compression](studies/oscillator-programs/reports/EXPERIMENT_26.md)
- [**Spin recovery**](studies/spin-recovery/README.md) · We recovered three hidden spins and their interactions from a synthetic trajectory, then measured how noise affected the recovery. [NumPy example](studies/spin-recovery/spin_recovery.py)

## Run locally

Use Python 3.12. The repository includes about 301 MiB of saved results. The checks below run without downloading datasets.

```sh
git clone --depth 1 https://github.com/andthattoo/initial-conditions.git
cd initial-conditions
python -m venv .venv
```

Activate the environment with `./.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python studies/spin-recovery/spin_recovery.py
python studies/oscillator-programs/src/demo.py
python -m unittest discover -s studies/homogeneous-lattice/src
```

For the full evaluations, follow the instructions for [MNIST with a fixed local rule](studies/homogeneous-lattice/README.md#run-locally) or [the three oscillator programs](studies/oscillator-programs/README.md#reproducing-the-experiments). The [spin study](studies/spin-recovery/README.md#reproduction) can also run with NumPy alone.
