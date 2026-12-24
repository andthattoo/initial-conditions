"""Protocol and switch tests on synthetic inputs without downloads."""
import gzip
from hashlib import md5
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

import evaluate_shared_g as runner
import fixed_basis
import shared_data as data
import spatial_g
import switch_g
import train_shared_g as train


class SharedTests(unittest.TestCase):
    def test_strict_idx_headers_and_labels(self):
        blob = struct.pack(">IIII", 2051, 2, 28, 28) + bytes(2*784)
        self.assertEqual(data.parse(gzip.compress(blob), 2, True).shape, (2, 28, 28))
        labels = struct.pack(">II", 2049, 2) + bytes([1, 9])
        self.assertEqual(data.parse(gzip.compress(labels), 2, False).tolist(), [1, 9])
        for bad in [blob[:-1], blob+b"x", blob[1:], labels, bytes(len(blob))]:
            with self.assertRaises(ValueError):
                data.parse(gzip.compress(bad), 2, True)
        with self.assertRaises(ValueError):
            data.parse(gzip.compress(labels[:-1]+bytes([10])), 2, False)

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d, patch.object(data, "CACHE", Path(d)):
            path = Path(d)/"fashion"/data.FILES[0]
            with self.assertRaises(FileNotFoundError):
                data.archive("fashion", 0)
            path.parent.mkdir()
            path.write_bytes(b"synthetic")
            with self.assertRaises(ValueError):
                data.archive("fashion", 0)
            with patch.dict(data.CHECKS, fashion=(md5(b"synthetic").hexdigest(),)):
                self.assertEqual(data.archive("fashion", 0), b"synthetic")

    def test_training_split_never_reads_test(self):
        # Expanded views keep the synthetic input compact.
        x = torch.zeros(60000, 1, 1, dtype=torch.uint8)
        x[50000:] = 128
        y = torch.arange(60000) % 10
        with patch.object(data, "load", return_value=(x, y, {})) as load:
            (tx, ty, vx, vy), _ = data.training_split("kmnist", "cpu")
            load.assert_called_once_with("kmnist", test=False, device="cpu")
        self.assertEqual([len(t) for t in (tx, ty, vx, vy)], [50000, 50000, 10000, 10000])
        self.assertEqual(float(tx.max()), 0.)
        self.assertEqual(float(vx.min()), .5)

    def test_protocol_rejects_changes_to_recipe_and_selection(self):
        h = [dict(step=0, correct=8, loss=.5), dict(step=1750, correct=8, loss=.4)]
        run = dict(train.RECIPE, seed=24014, name=train.name(24014), history=h,
                   selected_step=1750, validation_correct=8)
        train.check_run(run, 24014)
        for k, v in (("seed", 7), ("arch", "shift"), ("rank", 80), ("trained", 800),
                     ("kind", "random"), ("basis_hash", "bad"), ("init", "warm"),
                     ("selected_step", 0), ("warp", .25), ("lr", .002)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                train.check_run(dict(run, **{k: v}), 24014)

    def test_tensor_and_bundle_contract(self):
        programs = [train.initialize(seed) for seed in train.SEEDS]
        self.assertEqual(len(set(programs)), 3)
        self.assertEqual(train.initialize(24014), programs[0])
        packed = b"".join(programs)
        self.assertEqual(len(packed), 11520)
        for task, payload in zip(switch_g.TASKS, programs):
            self.assertEqual(switch_g.gains(packed, task), payload)
            self.assertEqual(len(switch_g.LABELS[task]), 10)
        with self.assertRaises(ValueError):
            switch_g.gains(packed[:-1], "kmnist")
        with self.assertRaises(ValueError):
            switch_g.gains(packed, "unknown")

    def test_switch_does_not_change_substrate(self):
        gen = torch.Generator().manual_seed(25)
        pixels = torch.randint(0, 256, (6, 28, 28), generator=gen, dtype=torch.uint8)
        images = spatial_g.prepare(pixels[:, None].float()/256., "deskew_smooth_shift")
        packed = b"".join(train.initialize(seed) for seed in train.SEEDS)
        model = runner.Lattice("cpu")
        u, v = model.u, model.v
        scores = []
        for task in (*switch_g.TASKS, "mnist"):
            payload = switch_g.gains(packed, task)
            direct = model.score(images, payload)
            standalone = switch_g.predict(pixels, packed, task)
            torch.testing.assert_close(direct, standalone, atol=1e-4, rtol=1e-4)
            self.assertIs(u, model.u)
            self.assertIs(v, model.v)
            scores.append(direct)
        self.assertTrue(torch.equal(scores[0], scores[-1]))
        self.assertFalse(torch.equal(scores[0], scores[1]))
        self.assertEqual(fixed_basis.digest(u.numpy(), v.numpy()), train.UV)

    def test_validation_manifest_checks_payload_and_dataset(self):
        seed = train.SEEDS[0]
        task = "fashion"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/train.name(seed)
            path.mkdir()
            h = [dict(step=1750, correct=8100, loss=.55)]
            run = dict(train.RECIPE, seed=seed, name=path.name, history=h,
                       selected_step=1750, validation_correct=8100)
            (path/"run.json").write_text(json.dumps(run))
            raw = train.initialize(25001)
            (path/"g.bin").write_bytes(raw)
            hashes = {"train": "a"}
            meta = dict(train_archives=hashes, train_curve_sha256=train.digest((path/"run.json").read_bytes()),
                        seed=seed, task=task, initial_sha256=train.digest(train.initialize(seed)),
                        reference=path.name, gains_sha256=train.digest(raw))
            (path/"protocol.json").write_text(json.dumps(meta))
            self.assertTrue(runner.validate_protocol(path, task, seed, hashes)["primary"])
            with self.assertRaises(ValueError):
                runner.validate_protocol(path, task, seed, {"train": "b"})
            (path/"g.bin").write_bytes(train.initialize(25002))
            with self.assertRaises(ValueError):
                runner.validate_protocol(path, task, seed, hashes)


if __name__ == "__main__":
    unittest.main()
