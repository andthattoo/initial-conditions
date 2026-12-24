# Initial Conditions

*Research into computation through fixed rules and learned initial states.*

How much of a learned computation can we put into the starting state of a fixed system? We start with small examples that we can check algebraically, then test what carries over to trained networks and real data.

## One Machine, Three Programs

**Can the same machine recognize handwritten digits, clothing and Japanese characters if we change only its starting state?**

We trained three classifiers that share the same fixed image-processing circuit. Each task contributes 960 numbers. We then converted those numbers into the starting positions and quadrature coordinates of 480 oscillators. Each image takes ten ticks. The program keeps moving between images.

| Test set | Learned gains | Oscillator state | Decisions changed |
|---|---:|---:|---:|
| MNIST | 99.14% | 99.14% | 0 / 10,000 |
| Fashion-MNIST | 86.16% | 86.16% | 0 / 10,000 |
| KMNIST | 87.16% | 87.16% | 0 / 10,000 |

The conversion is reversible in exact arithmetic. Both representations use **3,840 bytes per task** in FP32, excluding the shared machine. Floating-point scores differ slightly. A separate compression experiment stored all three programs in **3,404 bytes total**. It kept the three accuracy scores at or above their baselines while changing 317 individual predictions.

[Read the study](studies/oscillator-programs/README.md) · [See the derivation](studies/oscillator-programs/reports/EXPERIMENT_27.md) · [Inspect the compression results](studies/oscillator-programs/reports/EXPERIMENT_26.md) · [Run the demo](studies/oscillator-programs/src/demo.py)

## Research index

| Study | Question | Where to start |
|---|---|---|
| [Oscillator programs](studies/oscillator-programs/README.md) | How much of a learned computation can we recover, compress and move into the initial state? | [Exact extraction](studies/oscillator-programs/reports/EXPERIMENT_21.md) and [three shared programs](studies/oscillator-programs/reports/EXPERIMENT_25.md) |
| [Spin recovery](studies/spin-recovery/README.md) | Can a single trajectory reveal hidden sites, their connections and a memory law? | [Worked derivation](studies/spin-recovery/README.md#extracting-the-lattice) and [NumPy experiment](studies/spin-recovery/spin_recovery.py) |

Each study keeps its own methods, evidence and limitations together. Experiment numbers stay stable so the reports, programs and saved results can refer to each other.

## Run locally

Use Python 3.12. The repository includes saved observations, classifiers and evaluation records. The oscillator results alone occupy about 301 MiB. No dataset download is needed for either example below.

```sh
git clone --depth 1 https://github.com/andthattoo/initial-conditions.git
cd initial-conditions
python -m venv .venv
```

Activate the environment with `./.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python studies/spin-recovery/spin_recovery.py
cd studies/oscillator-programs
python src/demo.py
python -m unittest discover -s src -p "test_*.py"
```

The demo compares two ways of running the same three programs on two synthetic images. For the official datasets and the complete evaluation procedure, see [Reproducing the experiments](studies/oscillator-programs/README.md#reproducing-the-experiments). The [spin study](studies/spin-recovery/README.md#reproduction) can also run with NumPy alone.
