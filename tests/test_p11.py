"""P11 helpers (scripts/run_p11.py) on synthetic data: no project data file is read."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_p11", ROOT / "scripts" / "run_p11.py")
p11 = importlib.util.module_from_spec(spec)
sys.modules["run_p11"] = p11
spec.loader.exec_module(p11)
MEL, NV = p11.MEL, p11.NV


class TestMetrics(unittest.TestCase):
    def test_absent_class_and_melanoma_metrics(self):
        y = np.array([NV, NV, MEL, MEL, 0, 0])
        pred = np.array([NV, MEL, MEL, NV, 0, NV])
        m = p11.metrics_from_cm(p11.confusion_counts(y, pred), listed=[0, MEL, NV, 1])  # class 1 is listed but absent
        self.assertAlmostEqual(m["melanoma_recall"], 0.5)
        self.assertAlmostEqual(m["false_melanoma_rate"], 1 / 4)        # 1 of the 4 non-melanomas called mel
        self.assertAlmostEqual(m["melanoma_specificity"], 3 / 4)
        self.assertAlmostEqual(m["ba_listed"], (0.5 + 0.5 + 0.5) / 3)  # the absent listed class is dropped
        self.assertTrue(m["listed_class_absent"])
        self.assertTrue(np.isnan(p11.metrics_from_cm(p11.confusion_counts(y[:2], pred[:2]), [NV])["melanoma_recall"]))

    def test_weighted_counts_equal_repeated_images(self):
        y, pred = np.array([0, 1, 2]), np.array([0, 2, 2])
        w = np.array([[2, 0, 1]], dtype=np.float32)
        expected = p11.confusion_counts(np.array([0, 0, 2]), np.array([0, 0, 2]))
        np.testing.assert_array_equal(p11.confusion_counts(y, pred, w)[0], expected)

    def test_lesion_bootstrap_resamples_whole_lesions(self):
        lesions = np.array(["a", "a", "b", "c", "c", "c"])  # lesion a's two images resampled together
        w = p11.lesion_weights(lesions, np.random.default_rng(0), 500)
        self.assertEqual(w.shape, (500, 6))
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, 3], w[:, 5])
        np.testing.assert_array_equal(w[:, [0, 2, 3]].sum(1), 3)  # 3 lesions drawn per replicate

    def test_ba_over_true_counts_other_predictions_as_errors(self):
        self.assertAlmostEqual(p11.ba_over_true(np.array([1, 1, 2, 2]), np.array([1, 3, 2, 2])), (0.5 + 1.0) / 2)

    def test_delta80_gives_80_percent_power(self):
        for alpha in (0.05, 0.05 / 3):
            d = p11.delta80(alpha)
            tc = stats.t.ppf(1 - alpha / 2, 4)
            self.assertAlmostEqual(stats.nct.sf(tc, 4, d) + stats.nct.cdf(-tc, 4, d), 0.8, places=6)

    def test_classwise_ece_is_zero_when_calibrated(self):
        proba = np.tile([0.5, 0.5, 0, 0, 0, 0, 0], (4, 1))
        ece, rows = p11.classwise_ece(np.array([0, 1, 0, 1]), proba, 0)
        self.assertAlmostEqual(ece, 0.0)
        self.assertEqual(rows[0]["n"], 4)


    def test_bootstrap_counts_replicates_with_an_absent_listed_class(self):
        lesions = np.array(["a", "a", "b", "c"])
        y, pred = np.array([NV, MEL, NV, 1]), np.array([NV, NV, NV, 1])
        w = p11.lesion_weights(lesions, np.random.default_rng(0), 500)
        m = p11.metrics_from_cm(p11.confusion_counts(y, pred, w), listed=[NV, MEL, 1])
        # mel lives only in lesion a (image 1), class 1 only in lesion c (image 3)
        self.assertEqual(int(m["listed_class_absent"].sum()), int(((w[:, 1] == 0) | (w[:, 3] == 0)).sum()))
        recalls = p11.metrics_from_cm(p11.confusion_counts(y, pred, w), listed=[NV, MEL, 1])["recall"][:, [NV, MEL, 1]]
        with np.errstate(all="ignore"):
            np.testing.assert_allclose(m["ba_listed"], np.nanmean(recalls, 1))


class TestSyntheticEndToEnd(unittest.TestCase):
    """B1, B2, B3 and the figures on synthetic stand-ins (no project file is read)."""

    def test_analyses_run_and_label_their_outputs(self):
        import tempfile
        from types import SimpleNamespace
        import pandas as pd
        rng = np.random.default_rng(1)
        n = 300
        y = rng.integers(0, 7, n)
        lesion = np.array([f"L{i // 2}" for i in range(n)])
        meta = pd.DataFrame({"age": rng.choice([0, 25, 35, 45, 55, 65, 75, np.nan], n),
                             "sex": rng.choice(["female", "male", "unknown"], n),
                             "localization": rng.choice(["back", "face", "unknown"], n),
                             "dataset": rng.choice(["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"], n),
                             "dx_type": rng.choice(["histo", "follow_up"], n)})
        P = {a: rng.dirichlet(np.ones(7), size=(3, n)) for a in p11.ARMS}
        logs = []
        old = p11.N_BOOT
        p11.N_BOOT = 50
        try:
            r1, sub, pairs = p11.b1(meta, y, lesion, P, logs.append)
        finally:
            p11.N_BOOT = old
        self.assertTrue((sub["label"] != "").all() and (pairs["label"] != "").all())
        self.assertIn("non-standard", sub.loc[sub.metric == "ba_listed", "note"].iloc[0])
        self.assertTrue(set(sub.loc[sub.arm.str.contains("F5_R4"), "label"]) == {p11.LABELS["F5_R4"]})
        self.assertIn("f5_r4_note", r1)
        dev = SimpleNamespace(x_img=rng.normal(size=(n, 8)).astype(np.float32), image_id=np.array([f"I{i}" for i in range(n)]),
                              lesion_id=lesion, y=y)
        folds = np.arange(n) % 5
        import src.data.p9_features as p9f
        real = p9f.load_feature_matrix
        p9f.load_feature_matrix = lambda name, ids: (rng.normal(size=(len(ids), 6)).astype(np.float32), {})
        try:
            r2, molemax = p11.b2(dev, folds, meta["dataset"].to_numpy(), P, logs.append)
        finally:
            p9f.load_feature_matrix = real
        self.assertEqual(len(molemax), int(((meta["dataset"] == "vidir_molemax").to_numpy() & (y == MEL)).sum()))
        r3, cal = p11.b3(y, P, logs.append)
        self.assertEqual(len(cal), 4 * 4)
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            (out / "figures").mkdir()
            names = p11.figures(out, sub, r3, r2, logs.append)
            self.assertEqual(sorted(p.name for p in (out / "figures").iterdir()), sorted(names))


class TestGuard(unittest.TestCase):
    def test_allow_list(self):
        self.assertTrue(p11.allowed("data/processed/HAM10000/train.csv"))
        self.assertTrue(p11.allowed("DATA/processed/HAM10000/Train.csv"))  # Windows paths are case-insensitive
        self.assertTrue(p11.allowed("runs/p3b_backbones/resnet50/fusion_image/results.json"))
        self.assertTrue(p11.allowed("runs/p5_test/attempt_1/results.json"))
        for refused in ("data/processed/HAM10000/test.csv", "data/processed/HAM10000/splits.csv",
                        "data/processed/HAM10000/image_features/dinov2_test_embeddings.npy",
                        "runs/p5_test/attempt_1/lock/dinov2__attention.npz", "runs/p10_test/attempt_1/results.json",
                        "data/raw/HAM10000/HAM10000_metadata.csv", "runs/p9_improvement/F5_R4/concat/predictions.npz",
                        "runs/p3_fusion/attention/extra/results.json"):  # one path segment per '*'
            self.assertFalse(p11.allowed(refused), refused)

    def test_installed_hook_refuses_and_allows_on_a_synthetic_tree(self):
        """The real audit hook, in a child process (hooks cannot be removed), with ROOT pointed at a temporary tree."""
        import subprocess
        import tempfile
        child = (
            "import sys, os, pathlib, importlib.util\n"
            "spec = importlib.util.spec_from_file_location('run_p11', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['run_p11'] = m; spec.loader.exec_module(m)\n"
            "root = pathlib.Path(sys.argv[2]).resolve(); m.ROOT = root; m.install_guard()\n"
            "h = root / 'data' / 'processed' / 'HAM10000'\n"
            "cases = {'train': h / 'train.csv', 'test': h / 'test.csv',\n"
            "         'test_extended': pathlib.Path('\\\\\\\\?\\\\' + str(h / 'test.csv')),\n"
            "         'output': root / 'runs' / 'p11_dev_analyses' / 'x.txt'}\n"
            "for name, path in cases.items():\n"
            "    try:\n"
            "        open(path, 'a' if name == 'output' else 'r').close(); print(name, 'allowed')\n"
            "    except PermissionError:\n"
            "        print(name, 'refused')\n"
        )
        with tempfile.TemporaryDirectory() as t:
            h = Path(t) / "data" / "processed" / "HAM10000"
            h.mkdir(parents=True)
            (Path(t) / "runs" / "p11_dev_analyses").mkdir(parents=True)
            for f in ("train.csv", "test.csv"):
                (h / f).write_text("x\n")
            r = subprocess.run([sys.executable, "-c", child, str(ROOT / "scripts" / "run_p11.py"), t],
                               capture_output=True, text=True, timeout=300)
        got = dict(line.split() for line in r.stdout.split("\n") if line.strip())
        self.assertEqual(got, {"train": "allowed", "test": "refused", "test_extended": "refused", "output": "allowed"},
                         r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
