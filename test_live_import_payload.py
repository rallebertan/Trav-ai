"""Regression tests for the ATG live start-list payload shape."""
import unittest
from pathlib import Path

from trav_ai.storage import connect, save_race


class AtgLivePayloadTests(unittest.TestCase):
    def test_start_number_and_scratchings_are_read_from_result(self):
        conn = connect(Path(":memory:"))
        payload = {
            "id": "2026-12-26_1_5",
            "starts": [
                {
                    "horse": {"id": 123, "name": "Testhäst"},
                    "driver": {"firstName": "Test", "lastName": "Kusk"},
                    "trainer": {"firstName": "Test", "lastName": "Tränare"},
                    "result": {
                        "startNumber": 7,
                        "finalOdds": 4.2,
                        "scratched": False,
                    },
                },
                {
                    "horse": {"id": 124, "name": "Struken"},
                    "result": {"startNumber": 8, "scratched": True},
                },
            ],
        }
        save_race(conn, payload["id"], None, payload, 5)
        rows = conn.execute(
            "SELECT horse_name, start_number, post_position, odds, scratched, result_status "
            "FROM horses ORDER BY start_number"
        ).fetchall()
        self.assertEqual(len(rows), 2)
        by_number = {row["start_number"]: row for row in rows}
        self.assertEqual(by_number["7"]["horse_name"], "Testhäst")
        self.assertEqual(by_number["7"]["post_position"], "7")
        self.assertEqual(by_number["7"]["odds"], "4.2")
        self.assertEqual(by_number["8"]["scratched"], "True")
        self.assertEqual(by_number["8"]["result_status"], "struken")
        conn.close()


if __name__ == "__main__":
    unittest.main()
