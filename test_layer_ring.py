"""CPU checks for the streaming layer replacement. No teacher checkpoint needed."""
from io import BytesIO
from types import SimpleNamespace
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from layer_ring import D, FEATURES, LAYER, N, PREFIX, W, SharedRing, install
    from phase_memory import Law, stream
    from phase_rules import PhaseRule


@unittest.skipIf(torch is None, "PyTorch is optional for the NumPy-only tests")
class LayerRingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        rng = np.random.default_rng(6259)
        self.alphabet = np.arange(N) * 3 + 11
        self.x = np.stack([rng.permutation(N)[:48] for _ in range(2)])
        self.x[:, 15:17] = self.x[:, 3:5]
        self.x[:, 35:37] = self.x[:, 12:14]
        self.ids = torch.from_numpy(self.alphabet[self.x])
        self.ring = SharedRing(self.alphabet).readout(
            rng.normal(0, .1, (FEATURES, 8)), rng.normal(0, .1, (8, D)))

    def test_prefix_and_continuation(self):
        y, full, _ = self.ring.run(self.ids)
        self.assertEqual(y.shape, (2, 48, D))
        state, parts = None, []
        for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 16), (16, 17), (17, 48)]:
            out, state, _ = self.ring.run(self.ids[:, lo:hi], state)
            self.assertEqual(state.count, hi)
            parts.append(out)
        torch.testing.assert_close(torch.cat(parts, 1), y, atol=1e-6, rtol=1e-5)
        for key in ("field", "first", "prev", "older"):
            torch.testing.assert_close(getattr(state, key), getattr(full, key))
        # A suffix edit must leave every earlier output unchanged.
        other = self.ids.clone()
        other[:, 17:] = other[:, 17:].flip(1)
        changed, _, _ = self.ring.run(other)
        torch.testing.assert_close(changed[:, :17], y[:, :17], atol=0, rtol=0)
        self.assertFalse(torch.equal(changed[:, 17:], y[:, 17:]))

    def test_numpy_reference_and_actual_cue_recall(self):
        f, _, (word, _, match) = self.ring.scan(self.ids)
        self.assertEqual(f.shape, (2, 48, FEATURES))
        obs = f[:, :, 4*N:4*N+6*W].numpy().reshape(2, 48, 3, W, 2)
        obs = obs[..., 0] + 1j*obs[..., 1]
        r = self.ring
        law = Law(W, r.omega, r.coupling, r.decay)
        code = PhaseRule("poly31")
        cue = code.banks(W)[1]
        for t in (1, 2, 3, 5, 17, 34, 37, 48):
            local = stream(self.x[:, :t], code, law)
            np.testing.assert_allclose(obs[:, t-1, 1], local[:, 0], atol=2e-6)
            if t > 1:
                unbound = local[:, 1] * cue[self.x[:, t-2]].conj()
                np.testing.assert_allclose(obs[:, t-1, 2], unbound, atol=2e-6)
        for t, src in ((16, 5), (36, 14)):
            self.assertTrue(match[:, t].all())
            np.testing.assert_array_equal(word[:, t].numpy(), self.x[:, src])
            self.assertTrue(f[:, t, PREFIX].all())

    def test_onset_bind_and_stop_at_any_chunk_boundary(self):
        x=self.ids[:,:32].clone()
        x[:,20:23]=x[:,5:8]
        self.ring.policy="onset"
        y,_,(tokens,_,match)=self.ring.run(x)
        self.assertTrue(match[:,20:22].all())
        self.assertFalse(match[:,22].any())
        torch.testing.assert_close(self.ring.alphabet[tokens[:,20:22]],x[:,6:8])
        a,state,_=self.ring.run(x[:,:22])
        b,_,(_,_,continued)=self.ring.run(x[:,22:],state)
        self.assertFalse(continued[:,0].any())
        torch.testing.assert_close(y,torch.cat([a,b],dim=1),rtol=1e-5,atol=1e-6)
        buf=BytesIO()
        self.ring.save(buf)
        buf.seek(0)
        self.assertEqual(SharedRing.load(buf).policy,"onset")

    def test_file_roundtrip_and_validation(self):
        buf = BytesIO()
        self.ring.save(buf)
        buf.seek(0)
        restored = SharedRing.load(buf)
        torch.testing.assert_close(restored.run(self.ids)[0], self.ring.run(self.ids)[0])
        bad = BytesIO()
        np.savez(bad, version=9, layer=LAYER)
        bad.seek(0)
        with self.assertRaises(ValueError):
            SharedRing.load(bad)
        with self.assertRaises(ValueError):
            self.ring.readout(torch.zeros(FEATURES, 7))
        with self.assertRaises(ValueError):
            self.ring.readout(torch.full((FEATURES, 3), float("nan")), torch.zeros(3, D))

    def test_invalid_ids_and_limits(self):
        with self.assertRaises(ValueError):
            SharedRing(np.zeros(N, dtype=np.int64))
        # Include insertion points inside the alphabet and beyond its upper edge.
        for bad in (self.ids[0], self.ids[:0], self.ids[:, :0], self.ids + 1,
                    torch.tensor([[10]]), torch.tensor([[int(self.alphabet[-1])+1]])):
            with self.assertRaises(ValueError):
                self.ring.scan(bad)
        _, state, _ = self.ring.scan(self.ids[:, :1])
        with self.assertRaises(ValueError):
            self.ring.scan(self.ids[:1], state)
        _, end, _ = self.ring.scan(self.ids[:, :1].expand(2, 127), state)
        with self.assertRaises(ValueError):
            self.ring.scan(self.ids[:, :1], end)

    def test_entire_attention_module_replaced_and_cache_continues(self):
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(LAYER+1))
                self.layers[LAYER].self_attn = torch.nn.Linear(8, 8)

            def forward(self, input_ids, past_key_values=None, attention_mask=None):
                dummy = torch.full((*input_ids.shape, D), float("nan"))
                return self.layers[LAYER].self_attn(dummy, past_key_values=past_key_values)[0]

        net = SimpleNamespace(model=Backbone())
        install(net, self.ring)
        self.assertIs(net.model.layers[LAYER].self_attn, self.ring)
        self.assertEqual(sum(p.numel() for p in net.model.parameters()), 0)
        cache = SimpleNamespace()
        a = net.model(self.ids[:, :16], past_key_values=cache)
        b = net.model(input_ids=self.ids[:, 16:], past_key_values=cache)
        self.assertEqual(self.ring.tokens, self.ids.numel())
        self.assertEqual(self.ring.calls, 2)
        torch.testing.assert_close(torch.cat([a, b], 1), self.ring.run(self.ids)[0])
        with self.assertRaises(RuntimeError):
            install(net, self.ring)
        with self.assertRaises(ValueError):
            net.model(self.ids, attention_mask=torch.zeros_like(self.ids))


if __name__ == "__main__":
    unittest.main()
