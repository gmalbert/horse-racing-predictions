import csv
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from scripts import export_best_bets as feed


class PastRowsAuditTests(unittest.TestCase):
    def test_past_rows_are_withheld_and_counted_in_feed_notes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "us_predictions_2026-10-28.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "horse", "win_probability", "course", "race_time", "date", "market_odds"
                ])
                writer.writeheader()
                writer.writerow({
                    "horse": "Past Runner",
                    "win_probability": "0.4",
                    "course": "Track",
                    "race_time": "1:10p",
                    "date": "2026-10-27",
                    "market_odds": "5",
                })
            with patch.object(feed, "DATA_PROC", root), patch.object(feed, "DATA_FILES", root):
                feed.export(date(2026, 10, 28))
            payload = json.loads((root / "best_bets_today.json").read_text())

        self.assertEqual(payload["bets"], [])
        self.assertIn("1 past-event rows withheld", payload["meta"]["notes"])


if __name__ == "__main__":
    unittest.main()
