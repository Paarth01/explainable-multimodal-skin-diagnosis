import importlib.util
import unittest
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("run_fusion", Path(__file__).resolve().parents[1] / "scripts" / "run_fusion.py")
run_fusion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_fusion)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NOISE = [0.004, -0.003, 0.002, -0.004, 0.001]


def fake(name, bal, f1):
    runs = [{"seed": s, "fold": k, "n_train": 4803, "n_outer": 1601,
             "metrics": {"balanced_accuracy": bal + NOISE[k] * (s + 1), "macro_f1": f1 + NOISE[k] * (s + 1),
                         "macro_auroc": 0.93}} for s in range(3) for k in range(5)]
    return {"experiment": name, "environment": {"git_commit": "x"}, "runs": runs,
            "summary": {"per_class_mean": {c: {"recall": bal} for c in CLASSES}}}


class TestDecisionRule(unittest.TestCase):
    def report(self, attention, concat, image):
        return run_fusion.comparisons({"attention": fake("attention", *attention),
                                       "concat": fake("concat", *concat),
                                       "fusion_image": fake("fusion_image", *image)})

    def test_clear_gain_on_both_metrics_is_an_improvement(self):
        d = self.report((0.70, 0.66), (0.62, 0.60), (0.62, 0.60))["decisions"]
        self.assertEqual(d["attention - fusion_image"], "improvement")
        self.assertEqual(d["attention - concat"], "improvement")
        self.assertEqual(d["concat - fusion_image"], "equivalent")  # tiny CI around 0

    def test_gain_on_one_metric_only_is_not_an_improvement(self):
        d = self.report((0.70, 0.60), (0.62, 0.60), (0.62, 0.60))["decisions"]
        self.assertEqual(d["attention - fusion_image"], "inconclusive")

    def test_auroc_is_descriptive_and_never_holm_adjusted(self):
        rows = self.report((0.70, 0.66), (0.62, 0.60), (0.62, 0.60))["comparisons"]
        auroc = [r for r in rows if r["metric"] == "macro_auroc"]
        self.assertTrue(auroc and all(r["p_holm"] is None and r["family"] == "primary_descriptive" for r in auroc))

    def test_incomplete_primary_family_gets_no_holm_or_decision(self):
        r = run_fusion.comparisons({"attention": fake("attention", 0.7, 0.66), "fusion_image": fake("fusion_image", 0.6, 0.6)})
        self.assertFalse(r["primary_family_complete"])
        self.assertEqual(r["decisions"], {})
        self.assertTrue(all(c["p_holm"] is None for c in r["comparisons"]))


if __name__ == "__main__":
    unittest.main()
