import unittest
import numpy as np
from src.baselines.image_baseline import CLASSES, encode_labels, metrics

class TestImageBaseline(unittest.TestCase):
    def test_seven_fixed_classes(self): self.assertEqual(len(CLASSES),7)
    def test_label_mapping(self): self.assertEqual(encode_labels(["nv","akiec","vasc"]).tolist(),[5,0,6])
    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError): encode_labels(["unknown"])
    def test_metrics_include_macro_f1_and_balanced_accuracy(self):
        m=metrics(np.array([0,0,1,1,2,2]),np.array([0,0,1,2,2,2]))
        self.assertIn("macro_f1",m); self.assertIn("balanced_accuracy",m)
        self.assertEqual(len(m["confusion_matrix"]),7)
    def test_perfect_predictions(self):
        y=np.arange(7); m=metrics(y,y)
        self.assertEqual(m["accuracy"],1.0); self.assertEqual(m["macro_f1"],1.0)

if __name__=="__main__": unittest.main()
