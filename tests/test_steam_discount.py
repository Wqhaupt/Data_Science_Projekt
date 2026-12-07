"""Kleine Regressionstests für zeitbezogene Rabattlabels und Rabatttiefen."""

import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from steam_discount.dataset import (
    DEPTH_TARGET, CalendarEvent, ReferenceOverride, Split, annual_features, history_features,
    known_season_days, label_window, load_calendar, load_reference_overrides, rows_as_of, training_rows,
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

    def test_depth_counts_only_new_sales_and_price_levels_inside_the_window(self):
        series = timeline({0: 2000, 19: 200, 22: 2000, 25: 1400, 30: 2000, 48: 1000, 51: 800, 55: 2000})
        rows, _ = rows_as_of({1: Game(1, "Beispiel", on(0))}, {1: series}, on(20), with_labels=True)
        self.assertEqual(rows[1]["label"], 1)
        self.assertEqual(rows[1][DEPTH_TARGET], 50.0)
        self.assertEqual(series.episodes[-1].depth, 60.0)

    def test_depth_uses_the_reference_price_at_the_start_of_each_sale(self):
        series = timeline({0: 2000, 21: 1950, 40: 975, 44: 1950})
        rows, _ = rows_as_of({1: Game(1, "Beispiel", on(0))}, {1: series}, on(20), with_labels=True)
        self.assertEqual(rows[1]["label"], 1)
        self.assertEqual(rows[1][DEPTH_TARGET], 50.0)

    def test_depth_is_missing_for_negative_uncertain_and_purged_windows(self):
        games = {1: Game(1, "Beispiel", on(0))}
        for series, expected in (
            (timeline({0: 2000, 19: 1000, 22: 2000}), 0),
            (timeline({0: 2000, 25: 1000, 29: 2000, 49: 800, 52: None, 53: 2000}), None),
        ):
            with self.subTest(label=expected):
                rows, _ = rows_as_of(games, {1: series}, on(20), with_labels=True)
                self.assertEqual(rows[1]["label"], expected)
                self.assertIsNone(rows[1][DEPTH_TARGET])

        split = Split(on(0), on(65), on(115), on(150))
        series = timeline({0: 2000, 25: 1000, 29: 2000})
        row = next(row for _, row in training_rows(games, {1: series}, (), split) if row["as_of_date"] == on(22))
        self.assertEqual(row["label_status"], "crosses_split_boundary")
        self.assertIsNone(row["label"])
        self.assertIsNone(row[DEPTH_TARGET])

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
        game = Game(1, "Beispiel", on(0))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "1.csv").write_text(
                '"DateTime"           ; "Final price"; "Historical Low"\n'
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
        game = Game(1, "Beispiel", on(0))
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
        no_override, unavailable = rows_as_of({1: game}, {1: series}, on(2))
        self.assertFalse(no_override)
        self.assertEqual(unavailable[1]["status"], "missing_price_reference")
        ready, _ = rows_as_of({1: game}, {1: series}, on(2), reference_overrides={1: override})
        self.assertEqual(ready[1]["regular_price_eur"], 24.50)
        self.assertAlmostEqual(ready[1]["current_discount_pct"], 100 * (2450 - 2336) / 2450)
        self.assertEqual(series.state(on(2)).price, 2336)
        with self.assertRaises(ValueError):
            rows_as_of({1: game}, {1: series}, on(2), with_labels=True, reference_overrides={1: override})

    def test_inferred_reference_has_priority_over_manual_reference(self):
        series = timeline({0: 2500})
        override = ReferenceOverride(2450, on(99), "https://example.org/price")
        self.assertEqual(history_features(series, on(100), override), history_features(series, on(100)))


class CalendarTests(unittest.TestCase):
    def test_only_announced_events_count(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "steam_events.csv"
            path.write_text(
                "event_id , event_type , starts_at , ends_at , known_at , source_url , publisher_key , app_ids\n"
                f"spring  , spring     , {on(18)} , {on(25)} , {on(12)} , https://example.org , ,\n"
                f"studio  , publisher  , {on(15)} , {on(20)} , {on(10)} , https://example.org , studio ,\n",
                encoding="utf-8",
            )
            events = load_calendar(path)
        self.assertEqual(known_season_days(events, on(11)), 0)
        self.assertEqual(known_season_days(events, on(12)), 8)
        self.assertEqual(known_season_days(events, on(25)), 0)

    def test_scenario_uses_later_horizon_and_keeps_announcement_cutoff(self):
        origin = date(2026, 11, 29)
        later = date(2027, 1, 4)
        events = [
            CalendarEvent("winter", "winter", date(2026, 12, 17), later, origin, "https://example.org"),
            CalendarEvent(
                "winter", "winter", date(2026, 12, 17), date(2027, 1, 6),
                date(2026, 12, 1), "https://example.org",
            ),
        ]
        self.assertEqual(known_season_days(events, origin), 13)
        self.assertEqual(known_season_days(events, later, known_through=origin), 0)
        self.assertEqual(known_season_days(events, later), 2)
        self.assertNotEqual(annual_features(later)["year_cos"], annual_features(origin)["year_cos"])

    def test_date_based_split_and_label_purge(self):
        split = Split.from_histories({1: timeline({0: 1000}, last=99)})
        self.assertEqual(split.validation, on(70))
        self.assertEqual(split.test, on(85))
        self.assertTrue(split.label_in_block("train", on(69)))
        self.assertFalse(split.label_in_block("train", on(70)))
        self.assertFalse(split.label_in_block("validation", on(85)))


if __name__ == "__main__":
    unittest.main()
