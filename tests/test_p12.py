"""P12 helpers (scripts/run_p12.py) on synthetic data: no project data file is read."""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_p12", ROOT / "scripts" / "run_p12.py")
p12 = importlib.util.module_from_spec(spec)
sys.modules["run_p12"] = p12
spec.loader.exec_module(p12)
CLASSES = p12.CLASSES


def synthetic(n=60, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"I{i:03d}" for i in range(n)])
    y = np.arange(n) % 7
    folds = np.arange(n) % 5
    lesion = np.array([f"L{i // 2}" for i in range(n)])
    return rng, ids, y, folds, lesion


def frame_from(p, ids, y, folds):
    rows = []
    for s in range(3):
        for k in range(5):
            m = folds == k
            df = pd.DataFrame({"seed": s, "fold": k, "image_id": ids[m], "y_true": np.array(CLASSES)[y[m]]})
            rows.append(pd.concat([df, pd.DataFrame(p[s, m], columns=[f"p_{c}" for c in CLASSES])], axis=1))
    return pd.concat(rows, ignore_index=True)


class TestLateFusion(unittest.TestCase):
    def test_mix_and_control_pairing(self):
        rng = np.random.default_rng(0)
        f5, eff = rng.dirichlet(np.ones(7), (3, 10)), rng.dirichlet(np.ones(7), (3, 10))
        mix, control = p12.late_fusion(f5, eff)
        for s in range(3):
            np.testing.assert_allclose(mix[s], (f5[s] + eff[s]) / 2)
            np.testing.assert_allclose(control[s], (f5[s] + f5[(s + 1) % 3]) / 2)  # shares f5[s] with the mix
        np.testing.assert_allclose(mix.sum(-1), 1.0)


class TestStoredArrays(unittest.TestCase):
    def test_alignment_and_checks(self):
        rng, ids, y, folds, _ = synthetic()
        p = rng.dirichlet(np.ones(7), (3, len(ids)))
        frame = frame_from(p, ids, y, folds).sample(frac=1.0, random_state=1)  # stored order differs from dev order
        got, order = p12.stored_arrays(frame, ids, folds, y, "x")
        np.testing.assert_allclose(got, p)
        self.assertEqual(len(order), 15)
        bad = frame.copy()
        bad.loc[bad.index[0], "fold"] = (bad.loc[bad.index[0], "fold"] + 1) % 5
        with self.assertRaisesRegex(ValueError, "folds differ"):
            p12.stored_arrays(bad, ids, folds, y, "x")
        bad = frame.copy()
        bad.loc[bad.index[0], "y_true"] = "mel" if bad.loc[bad.index[0], "y_true"] != "mel" else "nv"
        with self.assertRaisesRegex(ValueError, "labels differ"):
            p12.stored_arrays(bad, ids, folds, y, "x")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            p12.stored_arrays(frame.iloc[1:], ids, folds, y, "x")
        extra = pd.concat([frame, frame[frame.seed == 0].assign(seed=3)], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "seeds are not exactly 0-2"):
            p12.stored_arrays(extra, ids, folds, y, "x")
        for (s, k), o in order.items():  # image order per (seed, fold) is the file's order
            self.assertEqual(o, frame[(frame.seed == s) & (frame.fold == k)]["image_id"].tolist())


class TestG2(unittest.TestCase):
    def test_record_checks_and_order(self):
        rng, ids, y, folds, _ = synthetic()
        frame = frame_from(rng.dirichlet(np.ones(7), (3, len(ids))), ids, y, folds)
        env = {"cv_folds_sha256": "h"}
        good = {"environment": {"git_commit": p12.P3B_COMMIT + "abc", "git_dirty": False, "cv_folds_sha256": "h"},
                "seeds": [0, 1, 2], "runs": [{}] * 15}
        ok, values, same, err, eff_p, f5_p = p12.g2_checks(good, env, frame, frame.copy(), ids, folds, y)
        self.assertTrue(all(ok.values()) and same and err is None)
        self.assertEqual(values["n_runs"], 15)
        for key, bad in (("commit", {"git_commit": "deadbee"}), ("commit", {"git_commit": None}),
                         ("clean", {"git_dirty": True}), ("clean", {"git_dirty": None}), ("folds", {"cv_folds_sha256": "x"})):
            rec = {**good, "environment": {**good["environment"], **bad}}
            self.assertFalse(p12.g2_checks(rec, env, frame, frame, ids, folds, y)[0][key], (key, bad))
        self.assertFalse(p12.g2_checks({**good, "seeds": [0, 1]}, env, frame, frame, ids, folds, y)[0]["seeds"])
        self.assertFalse(p12.g2_checks({**good, "runs": [{}] * 14}, env, frame, frame, ids, folds, y)[0]["runs"])
        block = frame[(frame.seed == 0) & (frame.fold == 0)]  # reverse one (seed, fold) block in the EfficientNet file only
        reordered = pd.concat([frame.drop(block.index), block.iloc[::-1]], ignore_index=True)
        self.assertFalse(p12.g2_checks(good, env, reordered, frame, ids, folds, y)[2])
        broken = frame[frame.seed != 2]
        ok, _, same, err, _, _ = p12.g2_checks(good, env, broken, frame, ids, folds, y)
        self.assertFalse(same)
        self.assertIn("seeds are not exactly 0-2", err)


class TestRecordsAndSecondaries(unittest.TestCase):
    def test_e2_records_compare_and_secondaries(self):
        from src.training.fusion_experiments import compare_families
        rng, ids, y, folds, lesion = synthetic(n=140)
        f5, eff = rng.dirichlet(np.ones(7), (3, len(ids))), rng.dirichlet(np.ones(7), (3, len(ids)))
        mix, control = p12.late_fusion(f5, eff)
        template = {"runs": [{"seed": s, "fold": k, "inner_fold": (k + 1) % 5, "n_train": 84, "n_inner": 28, "n_outer": 28}
                             for s in range(3) for k in range(5)]}
        env = {"git_commit": "x", "cv_folds_sha256": "y"}
        recs = {n: {**p12.pseudo_record(n, y, lesion, p, folds, template, env), "experiment": n}
                for n, p in (("mix", mix), ("control", control), ("a", f5), ("b", eff))}
        comp = compare_families(recs, primary=[("a", "b"), ("mix", "control")], secondary=[])
        self.assertEqual(set(comp["decisions"]), {"a - b", "mix - control"})
        masks = {"under_30": np.arange(len(ids)) < 40, "vidir_molemax": np.arange(len(ids)) >= 100}
        same = p12.pooled_secondaries(y, f5, f5, masks)
        self.assertTrue(all(v == 0.0 for k, v in same.items() if k != "n_melanoma_images"))
        self.assertEqual(sorted(k for k in same if k.startswith("recall_")), sorted(f"recall_{c}" for c in CLASSES))
        self.assertEqual(same["n_melanoma_images"]["all"], int((y == p12.MEL).sum()))
        self.assertIn("macro_auroc", same)


class TestGuard(unittest.TestCase):
    def test_p12_allow_list_in_a_child_process(self):
        child = (
            "import sys, pathlib, importlib.util\n"
            "spec = importlib.util.spec_from_file_location('run_p12', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['run_p12'] = m; spec.loader.exec_module(m)\n"
            "root = pathlib.Path(sys.argv[2]).resolve(); m.install_guard(root)\n"
            "cases = {'train': root / m.H / 'train.csv', 'test': root / m.H / 'test.csv',\n"
            "         'f5_pred': root / m.F5_PRED, 'other_run': root / 'runs' / 'p3_fusion' / 'concat' / 'predictions.csv',\n"
            "         'output': root / m.OUT_REL / 'x.txt'}\n"
            "for name, path in cases.items():\n"
            "    try:\n"
            "        open(path, 'a' if name == 'output' else 'r').close(); print(name, 'allowed')\n"
            "    except PermissionError:\n"
            "        print(name, 'refused')\n"
        )
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for rel in (f"{p12.H}/train.csv", f"{p12.H}/test.csv", p12.F5_PRED, "runs/p3_fusion/concat/predictions.csv"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text("x\n")
            (root / p12.OUT_REL).mkdir(parents=True)
            r = subprocess.run([sys.executable, "-c", child, str(ROOT / "scripts" / "run_p12.py"), t],
                               capture_output=True, text=True, timeout=300)
        got = dict(line.split() for line in r.stdout.split("\n") if line.strip())
        self.assertEqual(got, {"train": "allowed", "test": "refused", "f5_pred": "allowed", "other_run": "refused",
                               "output": "allowed"}, r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
