"""Stichtagsmerkmale, bekanntgegebene Aktionen und 30-Tage-Labels."""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from statistics import median

from steam_discount.history import DAY, MINIMUM_DISCOUNT_PCT, publisher_key


HORIZON = 30
CONFIRMATION = 21
SEASONS = ("spring", "summer", "autumn", "winter")
HISTORY_FEATURES = [
    "observation_days", "regular_price_eur", "current_discount_pct", "active_candidate",
    "days_since_regime_change", "days_since_last_start", "days_since_last_end",
    "starts_30d", "starts_90d", "starts_365d", "last_depth_pct", "median_depth_pct",
]
SEASONAL_FEATURES = ["year_sin", "year_cos", "year_sin2", "year_cos2"]
CALENDAR_FEATURES = ["season_days", "days_until_known_season", "known_season_schedule"] + [
    f"{season}_days" for season in SEASONS
]
PEER_FEATURES = ["publisher_peer_count", "publisher_peer_sale_share_30d", "publisher_peer_starts_90d"]
PUBLISHER_CALENDAR_FEATURES = ["publisher_sale_days", "publisher_sale_active", "explicit_participation_days"]


@dataclass(frozen=True, slots=True)
class CalendarEvent:
    event_id: str
    event_type: str
    start: date
    end: date
    known: date
    source: str
    publisher: str = ""
    app_ids: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class ReferenceOverride:
    cents: int
    verified_on: date
    source: str


def load_reference_overrides(path):
    if not path.exists():
        return {}
    overrides = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["app_id"]), date.fromisoformat(row["valid_on"]))
            cents = Decimal(row["regular_price_eur"]) * 100
            source = row["source_url"].strip()
            if (
                key in overrides or key[0] <= 0 or not cents.is_finite()
                or cents <= 0 or cents != cents.to_integral_value() or not source.startswith("https://")
            ):
                raise ValueError(f"Ungültiger Referenzpreis für {key}")
            overrides[key] = ReferenceOverride(int(cents), date.fromisoformat(row["verified_on"]), source)
    return overrides


def load_calendar(path):
    events, versions = [], set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            event = CalendarEvent(
                row["event_id"], row["event_type"], date.fromisoformat(row["starts_at"]),
                date.fromisoformat(row["ends_at"]), date.fromisoformat(row["known_at"]),
                row["source_url"], publisher_key(row.get("publisher_key", "")),
                frozenset(int(value) for value in row.get("app_ids", "").split("|") if value),
            )
            version = (event.event_id, event.known)
            if version in versions or event.start > event.end or not event.source.startswith("https://"):
                raise ValueError(f"Ungültiger Kalendereintrag: {version}")
            if event.event_type not in (*SEASONS, "publisher"):
                raise ValueError(f"Unbekannter Kalendertyp: {event.event_type}")
            if event.event_type == "publisher" and not (event.publisher or event.app_ids):
                raise ValueError(f"Publisher oder App-IDs fehlen für {version}")
            versions.add(version)
            events.append(event)
    return tuple(sorted(events, key=lambda item: item.known))


def event_days(event, day):
    start = max(event.start, day + DAY)
    end = min(event.end, day + HORIZON * DAY)
    return {start + i * DAY for i in range((end - start).days + 1)}


def calendar_features(events, day, *, known_through=None):
    # A revision only replaces the earlier announcement after publication.
    cutoff = known_through if known_through is not None else day
    known = {}
    for event in events:
        if event.known > cutoff:
            break
        known[event.event_id] = event
    seasonal = [event for event in known.values() if event.event_type in SEASONS]
    overlaps = {season: set() for season in SEASONS}
    next_starts = []
    for event in seasonal:
        overlaps[event.event_type].update(event_days(event, day))
        if event.start > day:
            next_starts.append((event.start - day).days)
    annual_position = 2 * math.pi * (day.timetuple().tm_yday - 1) / 365.2425
    return {
        **{f"{season}_days": len(days) for season, days in overlaps.items()},
        "season_days": len(set().union(*overlaps.values())),
        "known_season_schedule": int(any(event.end >= day for event in seasonal)),
        "days_until_known_season": min(next_starts, default=366),
        "year_sin": math.sin(annual_position), "year_cos": math.cos(annual_position),
        "year_sin2": math.sin(2 * annual_position), "year_cos2": math.cos(2 * annual_position),
    }, [event for event in known.values() if event.event_type == "publisher"]


def publisher_calendar_features(events, day, game):
    publisher_days, app_days = set(), set()
    active = False
    for event in events:
        if event.publisher in game.publishers or game.app_id in event.app_ids:
            days = event_days(event, day)
            publisher_days.update(days)
            active |= event.start <= day <= event.end
            if game.app_id in event.app_ids:
                app_days.update(days)
    return {
        "publisher_sale_days": len(publisher_days),
        "publisher_sale_active": int(active),
        "explicit_participation_days": len(app_days),
    }


def history_features(timeline, day, reference_override=None):
    state = timeline.state(day)
    if state is None or state.price is None:
        return None
    reference = state.reference
    regime_change = state.last_regime_change
    is_candidate = state.active_candidate
    if reference is None:
        if reference_override is None:
            return None
        reference = reference_override.cents
        regime_change = day  # The override establishes the price only for this date.
        is_candidate = (reference - state.price) * 100 >= MINIMUM_DISCOUNT_PCT * reference

    past = [episode for episode in timeline.episodes if episode.status == "sale" and episode.known <= day]
    last = past[-1] if past else None
    return {
        "observation_days": (day - timeline.start).days,
        "regular_price_eur": reference / 100,
        "current_discount_pct": max(0.0, 100 * (reference - state.price) / reference),
        "active_candidate": int(is_candidate),
        "days_since_regime_change": (day - regime_change).days,
        "days_since_last_start": min((day - last.start).days, 730) if last else 730,
        "days_since_last_end": min((day - last.end).days, 730) if last else 730,
        **{
            f"starts_{span}d": sum(day - span * DAY < episode.start <= day for episode in past)
            for span in (30, 90, 365)
        },
        "last_depth_pct": last.depth if last else -1.0,
        "median_depth_pct": median(episode.depth for episode in past[-10:]) if past else -1.0,
    }


def label_window(timeline, day):
    horizon_end = day + HORIZON * DAY
    deadline = horizon_end + CONFIRMATION * DAY
    if deadline > timeline.end:
        return None, deadline, "incomplete_followup"
    start_offset = (day - timeline.start).days + 1
    window = timeline.states[start_offset:start_offset + HORIZON]
    if len(window) != HORIZON or any(state.price is None or state.reference is None for state in window):
        return None, deadline, "uncertain_price_state"
    starters = [episode for episode in timeline.episodes if day < episode.start <= horizon_end]
    if any(
        episode.status not in {"sale", "permanent"} or episode.known > deadline
        for episode in starters
    ):
        return None, deadline, "unresolved_price_drop"
    return int(any(episode.status == "sale" for episode in starters)), deadline, "ok"


def peer_features(rows):
    # Use only the as-of feature rows, before dropping any uncertain target labels.
    publisher_games = defaultdict(set)
    for app_id, row in rows.items():
        for publisher in row["publishers"]:
            publisher_games[publisher].add(app_id)
    recently_discounted = {app_id: row["starts_30d"] > 0 for app_id, row in rows.items()}
    activity = {app_id: row["starts_90d"] for app_id, row in rows.items()}
    global_recent = sum(recently_discounted.values())
    global_activity = sum(activity.values())
    prior_weight = 5
    for app_id, row in rows.items():
        peers = set().union(*(publisher_games[publisher] for publisher in row["publishers"]))
        peers.discard(app_id)
        all_others = max(len(rows) - 1, 1)
        prior_recent = (global_recent - recently_discounted[app_id]) / all_others
        prior_activity = (global_activity - activity[app_id]) / all_others
        denominator = len(peers) + prior_weight
        row["publisher_peer_count"] = len(peers)
        row["publisher_peer_sale_share_30d"] = (
            sum(recently_discounted[peer] for peer in peers) + prior_weight * prior_recent
        ) / denominator
        row["publisher_peer_starts_90d"] = (
            sum(activity[peer] for peer in peers) + prior_weight * prior_activity
        ) / denominator


def rows_as_of(games, histories, events, day, with_labels=False, *, reference_overrides=None):
    overrides = reference_overrides or {}
    if with_labels and overrides:
        raise ValueError("Manuelle Referenzpreise sind nur für aktuelle Prognosen vorgesehen")
    calendar, publisher_events = calendar_features(events, day)
    available, unavailable = {}, {}
    for app_id, game in games.items():
        base = {"app_id": app_id, "name": game.name, "as_of_date": day}
        timeline = histories.get(app_id)
        if day < game.release:
            status = "before_release"
        elif timeline is None:
            status = "missing_history"
        elif timeline.state(day) is None:
            status = "outside_coverage"
        else:
            features = history_features(timeline, day, overrides.get(app_id))
            if features is not None:
                available[app_id] = {
                    **base, **features, **calendar,
                    **publisher_calendar_features(publisher_events, day, game),
                    "age_days": (day - game.release).days,
                    "publisher": game.publishers[0] if game.publishers else "",
                    "publishers": game.publishers, "genres": game.genres, "status": "ok",
                }
                continue
            status = "missing_price_reference"
        unavailable[app_id] = {**base, "status": status}
    peer_features(available)
    if with_labels:
        for app_id, row in available.items():
            label, deadline, status = label_window(histories[app_id], day)
            row.update(label=label, label_available_at=deadline, label_status=status)
    return available, unavailable


@dataclass(frozen=True, slots=True)
class Split:
    first: date
    validation: date
    test: date
    last: date

    @classmethod
    def from_histories(cls, histories):
        first, last = min(item.start for item in histories.values()), max(item.end for item in histories.values())
        days = (last - first).days + 1
        return cls(first, first + (70 * days // 100) * DAY, first + (85 * days // 100) * DAY, last)

    def block(self, day):
        if day < self.validation:
            return "train"
        return "validation" if day < self.test else "test"

    def label_in_block(self, block, deadline):
        if block == "train":
            return deadline < self.validation
        if block == "validation":
            return deadline < self.test
        return deadline <= self.last

    def mondays(self):
        day = self.first + timedelta(days=(-self.first.weekday()) % 7)
        while day <= self.last:
            yield day
            day += timedelta(days=7)


def training_rows(games, histories, events, split):
    for day in split.mondays():
        block = split.block(day)
        available, unavailable = rows_as_of(games, histories, events, day, with_labels=True)
        for app_id, row in available.items():
            if row["label"] is not None and not split.label_in_block(block, row["label_available_at"]):
                row.update(label=None, label_status="crosses_split_boundary")
            yield block, row
        for row in unavailable.values():
            yield block, {**row, "label": None, "label_status": row["status"]}
