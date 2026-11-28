import unittest

from src.feature_extraction.dinov2_extractor import EXPECTED_HIDDEN_SIZE


class TestDinoV2Contract(unittest.TestCase):
    def test_vit_base_embedding_dimension(self):
        self.assertEqual(EXPECTED_HIDDEN_SIZE, 768)


if __name__ == "__main__":
    unittest.main()
