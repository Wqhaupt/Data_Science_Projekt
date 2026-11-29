"""Kleine Regressionstests für die zeitbezogene Rabattklassifikation."""

import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from steam_discount.dataset import (
    CalendarEvent, ReferenceOverride, Split, calendar_features, history_features,
    label_window, load_reference_overrides, peer_features, rows_as_of,
)
from steam_discount.history import Game, load_histories, parse_timestamp, reconstruct


FIRST = date(2023, 1, 1)
DAY = timedelta(days=1)


def on(offset):
    return FIRST + offset * DAY


def timeline(changes, last=150):
    return reconstruct({on(i): price for i, price in changes.items()}, FIRST, on(last))


class PriceTests(unittest.TestCase):
    def test_source_formats(self):
        self.assertEqual(parse_timestamp("2023-11-20 18:17:00")[0], parse_timestamp("20.11.2023 18:17")[0])

    def test_target_horizon(self):
        for offset, expected in [(21, 1), (50, 1), (51, 0)]:
            with self.subTest(offset=offset):
                series = timeline({0: 2000, offset: 1000, offset + 4: 2000})
                self.assertEqual(label_window(series, on(20))[0], expected)

    def test_sale_already_active(self):
        series = timeline({0: 2000, 19: 1000, 23: 800, 26: 2000})
        self.assertEqual(len(series.episodes), 1)
        self.assertEqual(label_window(series, on(20))[0], 0)
        self.assertEqual(history_features(series, on(20))["starts_30d"], 0)
        self.assertEqual(history_features(series, on(26))["starts_30d"], 1)

    def test_permanent_lower_price(self):
        series = timeline({0: 2000, 25: 1500})
        self.assertEqual(series.episodes[0].status, "permanent")
        self.assertEqual(label_window(series, on(20))[0], 0)
        self.assertEqual(series.state(on(60)).reference, 1500)

    def test_uncertain_followup(self):
        series = timeline({0: 2000, 50: 1000}, last=66)
        self.assertEqual(label_window(series, on(20))[2], "incomplete_followup")
        series = timeline({0: 2000, 50: 1000})
        self.assertEqual(label_window(series, on(20))[2], "unresolved_price_drop")

    def test_future_prices_cannot_change_earlier_features(self):
        prefix = timeline({0: 2000, 17: 1000}, last=22)
        extended = timeline({0: 2000, 17: 1000, 25: 2000})
        self.assertEqual(history_features(prefix, on(22)), history_features(extended, on(22)))

    def test_ambiguous_price_censors_a_window(self):
        series = timeline({0: 2000, 35: None, 36: 2000})
        self.assertEqual(label_window(series, on(20))[2], "uncertain_price_state")

    def test_latest_observation_extends_forecast_only(self):
        game = Game(1, "Beispiel", on(0), (), ())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "1.csv").write_text(
                "DateTime;Final price;Historical Low\n"
                "2023-01-01 12:00:00;20,00;20,00\n"
                "2023-01-25 15:00:00;10,00;10,00\n"
                "2023-01-25 15:00:00;;10,00\n",
                encoding="utf-8",
            )
            strict, _ = load_histories(root, {1: game}, "UTC")
            latest, _ = load_histories(root, {1: game}, "UTC", include_last_observed_day=True)
        self.assertIsNone(strict[1].state(on(24)))
        self.assertEqual(latest[1].end, on(24))
        self.assertEqual(latest[1].state(on(24)).price, 1000)
        self.assertIsNone(latest[1].state(on(25)))
        self.assertEqual(latest[1].states[:-1], strict[1].states)

    def test_dated_override_uses_observed_price_and_leaves_labels_untouched(self):
        game = Game(1, "Beispiel", on(0), (), ())
        series = timeline({0: 2336}, last=2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "overrides.csv"
            path.write_text(
                "app_id,regular_price_eur,valid_on,verified_on,source_url\n"
                "1,24.50,2023-01-03,2023-01-04,https://example.org/price\n",
                encoding="utf-8",
            )
            overrides = load_reference_overrides(path)
        self.assertNotIn((1, on(1)), overrides)
        self.assertNotIn((1, on(3)), overrides)
        override = overrides[1, on(2)]
        no_override, unavailable = rows_as_of({1: game}, {1: series}, (), on(2))
        self.assertFalse(no_override)
        self.assertEqual(unavailable[1]["status"], "missing_price_reference")
        ready, _ = rows_as_of({1: game}, {1: series}, (), on(2), reference_overrides={1: override})
        self.assertEqual(ready[1]["regular_price_eur"], 24.50)
        self.assertAlmostEqual(ready[1]["current_discount_pct"], 100 * (2450 - 2336) / 2450)
        self.assertEqual(series.state(on(2)).price, 2336)
        with self.assertRaises(ValueError):
            rows_as_of({1: game}, {1: series}, (), on(2), with_labels=True, reference_overrides={1: override})

    def test_inferred_reference_has_priority_over_manual_reference(self):
        series = timeline({0: 2500})
        override = ReferenceOverride(2450, on(99), "https://example.org/price")
        self.assertEqual(history_features(series, on(100), override), history_features(series, on(100)))


class CalendarTests(unittest.TestCase):
    def test_only_announced_events_count(self):
        spring = CalendarEvent("spring", "spring", on(18), on(25), on(12), "https://example.org")
        self.assertEqual(calendar_features([spring], on(11))[0]["season_days"], 0)
        self.assertEqual(calendar_features([spring], on(12))[0]["season_days"], 8)
        self.assertEqual(calendar_features([spring], on(25))[0]["season_days"], 0)

    def test_scenario_uses_later_horizon_and_keeps_announcement_cutoff(self):
        origin = date(2026, 11, 29)
        later = date(2027, 1, 4)
        events = [
            CalendarEvent("winter", "winter", date(2026, 12, 17), later, origin, "https://example.org"),
            CalendarEvent(
                "spring", "spring", date(2027, 3, 18), date(2027, 3, 25), origin, "https://example.org",
            ),
            CalendarEvent(
                "late", "publisher", date(2027, 1, 20), date(2027, 1, 24),
                date(2026, 12, 1), "https://example.org", "publisher",
            ),
        ]
        baseline, _ = calendar_features(events, origin)
        scenario, known_publisher_events = calendar_features(events, later, known_through=origin)
        self.assertGreater(baseline["winter_days"], 0)
        self.assertEqual(scenario["season_days"], 0)
        self.assertEqual(scenario["days_until_known_season"], (date(2027, 3, 18) - later).days)
        self.assertNotEqual(scenario["year_cos"], baseline["year_cos"])
        self.assertEqual(known_publisher_events, [])

    def test_date_based_split_and_label_purge(self):
        split = Split.from_histories({1: timeline({0: 1000}, last=99)})
        self.assertEqual(split.validation, on(70))
        self.assertEqual(split.test, on(85))
        self.assertTrue(split.label_in_block("train", on(69)))
        self.assertFalse(split.label_in_block("train", on(70)))
        self.assertFalse(split.label_in_block("validation", on(85)))

    def test_publisher_history_uses_other_titles(self):
        rows = {
            1: {"publishers": ("publisher",), "starts_30d": 1, "starts_90d": 3},
            2: {"publishers": ("publisher",), "starts_30d": 0, "starts_90d": 0},
        }
        peer_features(rows)
        self.assertEqual(rows[1]["publisher_peer_count"], 1)
        self.assertEqual(rows[1]["publisher_peer_starts_90d"], 0)
        self.assertEqual(rows[2]["publisher_peer_starts_90d"], 3)


if __name__ == "__main__":
    unittest.main()
