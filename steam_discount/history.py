"""SteamDB-Import und zeitbezogene Rekonstruktion von Preisregimen."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo


DAY = timedelta(days=1)
BERLIN = ZoneInfo("Europe/Berlin")
TIMESTAMP_FORMATS = ("%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M")
MINIMUM_DISCOUNT_PCT = 5


@dataclass(frozen=True, slots=True)
class Game:
    app_id: int
    name: str
    release: date
    publishers: tuple[str, ...]
    genres: tuple[str, ...]


def publisher_key(value):
    return " ".join(value.casefold().split())


def load_games(path):
    games, seen = {}, set()
    columns = {"app_id", "name", "release_date", "publisher", "genres", "type", "currency", "is_free"}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True, strict=False)
        if not columns <= {name.strip() for name in reader.fieldnames or []}:
            raise ValueError(f"Fehlende Pflichtspalten in {path}")
        for line, raw in enumerate(reader, 2):
            if None in raw or None in raw.values():
                raise ValueError(f"Ungültige CSV-Zeile {path}:{line}")
            data = {key.strip(): value.strip() for key, value in raw.items()}
            app_id = int(data["app_id"])
            if app_id <= 0 or app_id in seen:
                raise ValueError(f"Ungültige oder doppelte App-ID {app_id}")
            seen.add(app_id)
            if data["is_free"] not in {"true", "false"}:
                raise ValueError(f"Ungültiges Bool-Feld für {app_id}")
            if data["is_free"] == "true" or data["type"] != "game" or data["currency"] != "EUR":
                continue
            genres = json.loads(data["genres"] or "[]")
            if not isinstance(genres, list) or not all(isinstance(genre, str) for genre in genres):
                raise ValueError(f"Ungültige Genre-Liste für {app_id}")
            publishers = (publisher_key(name) for name in data["publisher"].split("|"))
            games[app_id] = Game(
                app_id, data["name"], date.fromisoformat(data["release_date"]),
                tuple(dict.fromkeys(name for name in publishers if name)),
                tuple(sorted(set(genres))),
            )
    return games


def parse_timestamp(text):
    for pattern in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(text.strip(), pattern), pattern
        except ValueError:
            continue
    raise ValueError(f"Unbekanntes Zeitstempelformat: {text!r}")


def load_price_days(path, source_timezone, date_shift=0):
    zone = ZoneInfo(source_timezone)
    counts = Counter()
    prices = defaultdict(set)
    last_row_time = None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";", skipinitialspace=True)
        if not {"DateTime", "Final price", "Historical Low"} <= set(reader.fieldnames or []):
            raise ValueError(f"Unbekannte Spalten in {path}")
        for row in reader:
            counts["raw_rows"] += 1
            stamp, pattern = parse_timestamp(row["DateTime"])
            stamp = stamp.replace(tzinfo=zone).astimezone(BERLIN) + timedelta(days=date_shift)
            counts[f"format:{pattern}"] += 1
            if last_row_time is not None and stamp < last_row_time:
                counts["out_of_order"] += 1
            last_row_time = stamp
            value = (row["Final price"] or "").strip()
            if not value:
                counts["empty_price"] += 1
                continue
            try:
                amount = Decimal(value.replace(",", ".")) * 100
                if not amount.is_finite() or amount < 0 or amount != amount.to_integral_value():
                    raise ValueError(value)
            except (InvalidOperation, ValueError) as error:
                raise ValueError(f"Ungültiger Preis {value!r} in {path} am {stamp}") from error
            cents = int(amount)
            if cents in prices[stamp]:
                counts["duplicate_price_at_timestamp"] += 1
            if cents == 0:
                counts["zero_price"] += 1
            prices[stamp].add(cents)

    # A conflict or zero makes the complete calendar day ambiguous, even if a later
    # state on that day is known. This avoids assuming that an intraday sale occurred.
    daily = {}
    ambiguous = set()
    for stamp, alternatives in sorted(prices.items()):
        day = stamp.date()
        if len(alternatives) > 1:
            counts["conflicting_timestamp"] += 1
        price = next(iter(alternatives)) if len(alternatives) == 1 else None
        if not price:
            ambiguous.add(day)
        daily[day] = price
    for day in ambiguous:
        daily[day] = None
    reliable_days = [day for day, price in daily.items() if price is not None]
    counts["ambiguous_days"] = len(ambiguous)
    return daily, counts, min(reliable_days, default=None), max(reliable_days, default=None)


@dataclass(frozen=True, slots=True)
class State:
    price: int | None
    reference: int | None
    last_regime_change: date | None
    active_candidate: bool


@dataclass(frozen=True, slots=True)
class Episode:
    start: date
    end: date | None
    known: date | None
    status: str
    reference: int
    deepest_price: int

    @property
    def depth(self):
        return 100 * (self.reference - self.deepest_price) / self.reference


@dataclass(frozen=True, slots=True)
class Timeline:
    start: date
    end: date
    states: tuple[State, ...]
    episodes: tuple[Episode, ...]

    def state(self, day):
        offset = (day - self.start).days
        return self.states[offset] if 0 <= offset < len(self.states) else None


def reconstruct(daily, first_day, last_day, stable_days=14, regime_days=30, minimum_pct=MINIMUM_DISCOUNT_PCT):
    """Track the list-price anchor online; a return to that anchor confirms a sale."""
    reference = regime_change = current = same_since = drop_start = deepest = None
    states, episodes = [], []
    for offset in range((last_day - first_day).days + 1):
        day = first_day + offset * DAY
        observed = daily.get(day, current)
        if observed != current or same_since is None:
            current, same_since = observed, day
        stable_for = (day - same_since).days + 1
        if current is None:
            if drop_start is not None:
                episodes.append(Episode(drop_start, day, day, "unknown", reference, deepest))
                drop_start = None
            reference = regime_change = None
        elif reference is None:
            if stable_for >= stable_days:
                reference, regime_change = current, same_since
        elif drop_start is not None:
            if abs(current - reference) <= 1:
                episodes.append(Episode(drop_start, day, day, "sale", reference, deepest))
                drop_start = None
            elif current > reference + 1:
                episodes.append(Episode(drop_start, day, day, "unknown", reference, deepest))
                reference = regime_change = drop_start = None
            else:
                deepest = min(deepest, current)
                if stable_for >= regime_days:
                    status = "permanent" if same_since == drop_start else "unknown"
                    episodes.append(Episode(drop_start, day, day, status, reference, deepest))
                    reference, regime_change, drop_start = current, same_since, None
        elif (reference - current) * 100 >= minimum_pct * reference:
            drop_start = day
            deepest = current
        elif abs(reference - current) > 1 and stable_for >= stable_days:
            reference, regime_change = current, same_since

        states.append(State(current, reference, regime_change, drop_start is not None))
    if drop_start is not None:
        episodes.append(Episode(drop_start, None, None, "unresolved", reference, deepest))
    return Timeline(first_day, last_day, tuple(states), tuple(episodes))


def load_histories(root, games, source_timezone, date_shift=0, *, include_last_observed_day=False):
    files = {int(path.stem): path for path in root.glob("*.csv")}
    histories, details = {}, []
    for app_id in sorted(games.keys() & files.keys()):
        prices, report, first, last = load_price_days(files[app_id], source_timezone, date_shift)
        if first is not None and last is not None:
            # Training and backtests require complete days. A live forecast can
            # instead use the final snapshot for its own observed calendar day.
            end = last if include_last_observed_day else last - DAY
            if first <= end:
                histories[app_id] = reconstruct(prices, first, end)
        details.append({"app_id": app_id, "first_observed_day": first, "last_observed_day": last, **report})
    return histories, {
        "eligible_games": len(games),
        "history_files": len(files),
        "matched_ids": len(games.keys() & files.keys()),
        "missing_history": sorted(games.keys() - files.keys()),
        "history_without_eligible_game": sorted(files.keys() - games.keys()),
        "source_timezone_assumption": source_timezone,
        "date_shift_days": date_shift,
        "files": details,
    }
