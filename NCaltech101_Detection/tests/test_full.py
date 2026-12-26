"""Lightweight checks for the Full encoder and fixed-seed summary."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run


class FullTest(unittest.TestCase):
    def test_encoder_cache(self):
        rng = np.random.default_rng(2024)
        bins = rng.poisson(.5, (10, 2, 16, 20)).astype(np.float32)
        encoded = run.encode(bins, .875, .293)
        self.assertEqual(encoded.shape, (3, 16, 20))
        self.assertEqual(encoded.dtype, np.uint8)
        run.encode(bins * 2, .875, .293)
        np.testing.assert_array_equal(encoded, run.encode(bins, .875, .293))
        self.assertEqual(run.CWT_SCALES, (1, 2, 3))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            event = root / "image_0001.bin"
            np.array([[10,10,0,0,1],[11,10,128,0,2],[10,10,0,0,3]], np.uint8).tofile(event)
            args = SimpleNamespace(height=16, width=20, steps=10, alpha_f=.875, alpha_e=.293)
            rec = {"event": str(event)}
            first = run.get_encoded(rec, args, root/"cache")
            np.testing.assert_array_equal(first, run.get_encoded(rec, args, root/"cache"))
            self.assertEqual(len(list((root/"cache").rglob("*.npy"))), 1)

    def test_seed_statistics(self):
        self.assertEqual(run.SINGLE_SEEDS, (2024,))
        self.assertEqual(run.MULTI_SEEDS, (2024, 2025, 2026, 2027, 2028))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i, seed in enumerate(run.MULTI_SEEDS):
                p = root/f"seed_{seed}"/"full"/"test_metrics.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"variant":"full","seed":seed,
                    "best_epoch":3,"map":.5+i*.01,"ap50":.8,"ap75":.6,"ar100":.65,
                    "ms_per_sample":20+i,"test_samples":871}))
                run.write_full_summary(root, run.MULTI_SEEDS)
                r = json.loads((root/"mean_std_percent.json").read_text())[0]
                self.assertEqual(r["complete"], i==4)
                if i<4:
                    self.assertIsNone(r["map_mean_pct"])
            self.assertAlmostEqual(r["map_mean_pct"], 52)
            self.assertAlmostEqual(r["map_std_pct"], np.std([50,51,52,53,54],ddof=1))
            run.write_full_summary(root, run.SINGLE_SEEDS)
            r = json.loads((root/"mean_std_percent.json").read_text())[0]
            self.assertEqual(r["map_mean_pct"], 50)
            self.assertIsNone(r["map_std_pct"])


if __name__ == "__main__":
    unittest.main()
