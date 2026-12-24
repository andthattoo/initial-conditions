"""Compare the published gains and oscillator states on two synthetic images."""
from pathlib import Path

import torch

import phase_lattice
import switch_g


@torch.no_grad()
def main():
    # A rectangular outline followed by a vertical stroke. No dataset is needed.
    x = torch.zeros(2, 28, 28, dtype=torch.uint8)
    x[0, 4:24, 8:20] = 255
    x[0, 7:21, 11:17] = 0
    x[1, 4:24, 13:16] = 255

    programs = switch_g.DEFAULT.read_bytes()
    states = Path(__file__).resolve().parents[1] / "results" / "phase_27"
    print("Predicted class indices for an outline and a stroke")
    for task in switch_g.TASKS:
        baseline = switch_g.predict(x, programs, task)
        payload = (states / f"{task}.state").read_bytes()
        machine = phase_lattice.Machine(phase_lattice.initial_state(payload))
        # Two separate frames exercise both clock signs with no reset.
        scores = torch.cat([machine.read(frame) for frame in x.split(1)])
        old, new = baseline.argmax(1).tolist(), scores.argmax(1).tolist()
        print(f"{task:8}  gains {old}  oscillators {new}  state {len(payload):,} bytes")
        if old != new:
            raise RuntimeError(f"Different predictions for {task}")
    print("All six decisions agree. These synthetic images have no ground-truth labels.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
