"""P10 (docs/p10_test_protocol.md): label-free test image list, single-partition extraction, scoring and guards.
Synthetic data only: no test file is read."""
import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from src.feature_extraction.dinov2_multiview import DIM, extract_view, output_paths

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


ex = load_script("extract_p10_test_features")
p10 = load_script("run_p10_test")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stub(images):
    out = [np.resize(np.concatenate([np.asarray(im, np.float32).mean((0, 1)), [1.0]]), DIM) + 1.0 for im in images]
    return np.stack(out).astype(np.float32)


class TestTestImageList(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        # an index with label columns, rows out of order: the list must not read dx, dx_type or lesion_id
        self.index = t / "index.csv"
        pd.DataFrame({"row_index": [2, 0, 1], "image_id": ["C", "A", "B"], "dx": ["mel", "nv", "bkl"],
                      "lesion_id": ["L2", "L0", "L1"], "split": "test", "sha256": ["hc", "ha", "hb"]}).to_csv(self.index, index=False)
        self.emb = t / "emb.npy"
        np.save(self.emb, np.arange(3 * 768, dtype=np.float32).reshape(3, 768))

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_only_permitted_columns_in_row_order(self):
        src = ex.Source("test", self.index, sha(self.index), self.emb, sha(self.emb))
        with mock.patch.object(ex.pd, "read_csv", wraps=pd.read_csv) as spy:
            rows, ref = ex.image_list(src)
        for call in spy.call_args_list:
            self.assertEqual(sorted(call.kwargs["usecols"]), sorted(ex.INDEX_COLUMNS))
        self.assertNotIn("dx", rows.columns)
        self.assertNotIn("lesion_id", rows.columns)
        self.assertEqual(rows["image_id"].tolist(), ["A", "B", "C"])  # row_index order
        self.assertEqual(rows["image_file"].tolist(), ["A.jpg", "B.jpg", "C.jpg"])
        self.assertEqual(rows["image_sha256"].tolist(), ["ha", "hb", "hc"])
        np.testing.assert_array_equal(ref[1], np.arange(768, 2 * 768, dtype=np.float32))  # row 1 = B
        rows2, ref2 = ex.image_list(ex.Source("test", self.index, sha(self.index), self.emb, sha(self.emb), limit=2))
        self.assertEqual(rows2["image_id"].tolist(), ["A", "B"])
        self.assertEqual(ref2.shape, (2, 768))

    def test_refuses_changed_files(self):
        with self.assertRaises(ValueError):
            ex.image_list(ex.Source("test", self.index, "0" * 64, self.emb, sha(self.emb)))
        with self.assertRaises(ValueError):
            ex.image_list(ex.Source("test", self.index, sha(self.index), self.emb, "0" * 64))


class TestSinglePartitionExtraction(unittest.TestCase):
    def test_test_partition_only_with_gate(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp / "img").mkdir()
            for i in range(3):
                Image.fromarray(np.full((6, 8, 3), 40 * i, np.uint8)).save(tmp / "img" / f"T{i}.png")
            rows = pd.DataFrame({"image_id": [f"T{i}" for i in range(3)], "image_file": [f"T{i}.png" for i in range(3)],
                                 "partition": "test"})
            ref = stub([Image.open(tmp / "img" / f"T{i}.png").convert("RGB") for i in range(3)])[:, :DIM // 2]
            res = extract_view("s256c224", "orig", rows, tmp / "img", tmp / "out", tmp / "prog", stub, {"s": 1},
                               batch_size=2, gate_reference={"test": (ref, rows["image_id"].tolist())},
                               git_commit="c", partitions=("test",))
            self.assertEqual(list(res), ["test"])
            self.assertEqual(res["test"]["gate"]["max_abs_diff_cls"], 0.0)
            self.assertFalse(output_paths(tmp / "out", "s256c224", "orig", "train")["manifest"].exists())
            with self.assertRaises(RuntimeError):  # a CLS that does not reproduce the reference stops the run
                extract_view("s256c224", "orig", rows, tmp / "img", tmp / "out2", tmp / "prog2", stub, {"s": 1},
                             batch_size=2, gate_reference={"test": (ref + 1.0, rows["image_id"].tolist())},
                             partitions=("test",))


def synthetic(n=280, seed=0):
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.arange(7), rng.integers(0, 7, n - 7)])
    groups = np.array([f"L{i // 2}" for i in range(n)])

    def proba(shift):
        logits = rng.normal(size=(n, 7))
        logits[np.arange(n), y] += shift
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def members(shift):
        m = {f"member/clean/f{k}_s{s}": proba(shift) for k, s in p10.MEMBER_KEYS}
        m["ensemble/clean"] = p10.ensemble_mean({key: m[f"member/clean/f{key[0]}_s{key[1]}"] for key in p10.MEMBER_KEYS})
        return m

    p9 = members(2.0)
    p9["ensemble/recoded"] = proba(2.0)
    p5_locked = {"M_P5": members(1.0), "M_P5m": members(1.2)}
    weights = p10.bootstrap_weights(groups)
    per_arm = {}
    for name, arm in p10.P5_RESULT_ARMS.items():
        s = p10.arm_scores(p5_locked[name]["ensemble/clean"], y, weights)
        per_arm[arm] = {"clean": {m: {"estimate": float(s["point"][m]),
                                      "ci95": np.percentile(s["boot"][m], [2.5, 97.5]).tolist()} for m in p10.METRICS}}
    p5_results = {"n_images": n, "n_lesions": len(set(groups)), "per_arm": per_arm}
    files = {"M_P9.npz": p9, "M_P5_recoded.npz": {"ensemble/recoded": proba(1.0)}}
    return y, groups, files, p5_locked, p5_results


class TestScoring(unittest.TestCase):
    def test_r1_decomposition_and_rule(self):
        y, groups, files, p5_locked, p5_results = synthetic()
        r = p10.score(y, groups, files, p5_locked, p5_results, n_unknown=0)
        self.assertTrue(r["R1"]["passed"])
        self.assertLess(r["decomposition"]["max_abs_identity_error"], 1e-12)
        self.assertEqual(r["default_rule_D2"]["outcome"], "revert to M_P5" if r["primary"]["decision"] == "worse" else "keep M_P9")
        self.assertIn(r["primary"]["decision"], ("improvement", "worse", "equivalent", "inconclusive"))
        for m in p10.METRICS:
            self.assertEqual(r["primary"][m]["p_holm"], r["primary"][m]["p_value"])
            self.assertEqual(len(r["primary"]["member_level"][m]["fold_level_member_differences"]), 5)

    def test_r1_failure_stops_before_p9_metrics(self):
        y, groups, files, p5_locked, p5_results = synthetic()
        p5_results["per_arm"]["dinov2/attention"]["clean"]["macro_f1"]["estimate"] += 1e-9
        with self.assertRaises(p10.GateFailure):
            p10.score(y, groups, files, p5_locked, p5_results, n_unknown=0)


class TestG4(unittest.TestCase):
    """G4 on synthetic P10 features written by extract_view: passes for the extraction's own commit and code, and
    fails for any other (e.g. a fix tag's commit), so the provenance must come from FEATURE_TAG, not APPROVED_TAG."""

    def test_provenance_and_cls_gate(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp / "img").mkdir()
            ids = [f"T{i}" for i in range(4)]
            for i, name in enumerate(ids):
                Image.fromarray(np.full((6, 8, 3), 30 * i + 5, np.uint8)).save(tmp / "img" / f"{name}.png")
            rows = pd.DataFrame({"image_id": ids, "image_file": [f"{n}.png" for n in ids], "partition": "test"})
            feat_dir = tmp / "data" / "image_features"
            feat_dir.mkdir(parents=True)
            pd.DataFrame({"row_index": range(4), "image_id": ids, "dx": "nv"}).to_csv(feat_dir / "dinov2_test_index.csv", index=False)
            cls = stub([Image.open(tmp / "img" / f"{n}.png").convert("RGB") for n in ids])[:, :DIM // 2]
            settings = {"code_sha256": {"x.py": "abc"}}
            for unit in (p10.GATE_UNIT, p10.P9_UNIT):
                extract_view(unit, "orig", rows, tmp / "img", feat_dir / "p10_test", tmp / "prog", stub, settings,
                             gate_reference={"test": (cls, ids)} if unit == p10.GATE_UNIT else None,
                             git_commit="EXTRACTED", partitions=("test",))
            cfg = p10.Config("dry-run", tmp / "data", tmp / "out", tmp / "p5", {}, None, None, False)
            order = ids[::-1]  # the metadata order differs from the index order: rows are aligned by image_id
            x518, record = p10.gate_g4(cfg, order, cls[::-1], ["EXTRACTED"], {"x.py": "abc"})
            self.assertEqual(x518.shape, (4, DIM))
            self.assertEqual(record["cls_gate_recomputed_max_abs_diff"], 0.0)
            with self.assertRaises(p10.GateFailure):  # a fix tag's commit is not the extraction commit
                p10.gate_g4(cfg, order, cls[::-1], ["FIX_COMMIT"], {"x.py": "abc"})
            with self.assertRaises(p10.GateFailure):  # different extractor code
                p10.gate_g4(cfg, order, cls[::-1], ["EXTRACTED"], {"x.py": "def"})
            with self.assertRaises(p10.GateFailure):  # a CLS that does not reproduce the committed embeddings
                p10.gate_g4(cfg, order, cls[::-1] + 1.0, ["EXTRACTED"], {"x.py": "abc"})

    def test_blob_hash_is_the_committed_bytes(self):
        # raw bytes from `git show`, not the text-mode helper (CRLF files would hash differently)
        self.assertEqual(p10.blob_sha256("HEAD", "scripts/run_test.py"), sha(ROOT / "scripts" / "run_test.py"))

    def test_environment_pin_matches_p5_and_both_artifacts(self):
        import json
        for f in (ROOT / "artifacts" / "attention_ensemble" / "manifest.json",
                  ROOT / "artifacts" / "attention_maskaug_ensemble_p9" / "manifest.json"):
            env = json.loads(f.read_text(encoding="utf-8"))["environment"]
            self.assertEqual({k: env[k] for k in p10.EXPECTED_ENV}, p10.EXPECTED_ENV)


class TestGuards(unittest.TestCase):
    def test_no_third_use(self):
        with tempfile.TemporaryDirectory() as t:
            p10.refuse_if_complete(Path(t))  # nothing yet
            (Path(t) / "attempt_1").mkdir()
            p10.refuse_if_complete(Path(t))  # a crashed attempt does not block a retry
            (Path(t) / "attempt_1" / "COMPLETE").write_text("ok\n")
            with self.assertRaises(SystemExit):
                p10.refuse_if_complete(Path(t))

    def test_dry_run_paths_must_be_outside_the_repository(self):
        cfg = p10.Config("dry-run", ROOT / "data", Path(tempfile.gettempdir()) / "x", Path(tempfile.gettempdir()) / "y",
                         {}, None, None, False)
        with self.assertRaises(SystemExit):
            p10.check_dry_run_isolation(cfg)
        ok = p10.Config("dry-run", Path(tempfile.gettempdir()) / "d", Path(tempfile.gettempdir()) / "x",
                        Path(tempfile.gettempdir()) / "y", {}, None, None, False)
        p10.check_dry_run_isolation(ok)
        real = p10.Config("dry-run", Path(tempfile.gettempdir()) / "d", Path(tempfile.gettempdir()) / "x",
                          Path(tempfile.gettempdir()) / "y", {"test.csv": p10.REAL_EXPECTED["test.csv"]}, None, None, False)
        with self.assertRaises(SystemExit):  # a dry run may not expect a real test file
            p10.check_dry_run_isolation(real)

    def test_secondary_p_values_are_uncorrected(self):
        y, groups, files, p5_locked, p5_results = synthetic(seed=1)
        r = p10.score(y, groups, files, p5_locked, p5_results, n_unknown=0)
        for m in p10.METRICS:
            self.assertIsNone(r["secondary"]["C2"][m]["p_holm"])
            self.assertIsNone(r["secondary"]["recoded"]["M_P9_minus_M_P5"][m]["p_holm"])
        self.assertEqual(sorted(r["secondary"]["recoded"]["M_P9"]), sorted(p10.METRICS))  # closed list: BA, F1 only
        self.assertIn("values", r["R1"])


if __name__ == "__main__":
    unittest.main()
