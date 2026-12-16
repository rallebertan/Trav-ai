"""Unit tests for ATG result status classification."""
import unittest

from trav_ai.storage import classify_result_status


class ResultStatusTests(unittest.TestCase):
    def test_out_flag_is_scratch(self):
        self.assertEqual(classify_result_status(True, False, False, None, None), "struken")

    def test_zero_place_with_finish_order_is_unplaced(self):
        self.assertEqual(classify_result_status(False, False, False, 0, 2), "opplacerad")
        self.assertEqual(classify_result_status(False, False, False, 0, 15), "opplacerad")

    def test_positive_place_is_placed(self):
        self.assertEqual(classify_result_status(False, False, False, 2, 2), "placerad")

    def test_gallop_and_disqualification_take_precedence(self):
        self.assertEqual(classify_result_status(False, False, True, 0, 6), "galopp")
        self.assertEqual(classify_result_status(False, True, False, None, None), "diskvalificerad")

    def test_missing_result_remains_unknown(self):
        self.assertEqual(classify_result_status(False, False, False, None, None), "okänd")


if __name__ == "__main__":
    unittest.main()
