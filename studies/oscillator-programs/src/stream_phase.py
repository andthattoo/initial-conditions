"""Run a single evolving state through a sequence of images without resets."""
import torch

from phase_lattice import Machine, center, field, fixed_law, validate


@torch.no_grad()
def continuous(pixels, state):
    """One image per 10 ticks. CPU uses a plain loop. CUDA replays the same loop body."""
    validate(pixels, state)
    if state.device.type != "cuda":
        machine = Machine(state)
        return torch.cat([machine.read(frame) for frame in pixels.split(1)]), machine.state
    # Graph inputs are mutated in place. No per-image initialization is captured.
    work = state.clone()
    polarity = torch.ones((), dtype=state.dtype, device=state.device)
    fixed = fixed_law(work)
    image = pixels[:1].clone()
    outputs = torch.empty((len(pixels), 10), dtype=state.dtype, device=state.device)

    def update():
        x = center(image[:, None].to(work.dtype)/256.)
        result, next_state = field(x, work, fixed, polarity)
        work.copy_(next_state)
        polarity.neg_()
        return result

    # Initialize the device kernels before launching the measured sequence.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = update()
    work.copy_(state)
    polarity.fill_(1)
    for i in range(len(pixels)):
        image.copy_(pixels[i:i+1])
        graph.replay()
        outputs[i:i+1].copy_(out)
    if polarity.item() != (-1)**len(pixels):
        raise RuntimeError("Reference clock mismatch")
    return outputs, work
