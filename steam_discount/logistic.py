"""Training und historischer Test der logistischen Regression."""

import json
from collections import defaultdict

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from steam_discount.dataset import (
    CALENDAR_FEATURES, HORIZON, HISTORY_FEATURES, PEER_FEATURES, PUBLISHER_CALENDAR_FEATURES,
    SEASONAL_FEATURES, Split, calendar_features, publisher_calendar_features, rows_as_of, training_rows,
)
from steam_discount.history import DAY


matplotlib.use("Agg")
from matplotlib import pyplot as plt


SEED = 42
REGULARIZATION = (0.01, 0.1, 1.0, 10.0)
VARIANTS = {
    "price_history": (HISTORY_FEATURES, False),
    "annual_pattern": (HISTORY_FEATURES + SEASONAL_FEATURES, False),
    "seasonal": (HISTORY_FEATURES + SEASONAL_FEATURES + CALENDAR_FEATURES, False),
    "publisher_peers": (HISTORY_FEATURES + SEASONAL_FEATURES + CALENDAR_FEATURES + PEER_FEATURES, False),
    "publisher_events": (
        HISTORY_FEATURES + SEASONAL_FEATURES + CALENDAR_FEATURES + PEER_FEATURES
        + PUBLISHER_CALENDAR_FEATURES,
        False,
    ),
    "with_catalog_snapshot": (
        HISTORY_FEATURES + SEASONAL_FEATURES + CALENDAR_FEATURES + PEER_FEATURES
        + PUBLISHER_CALENDAR_FEATURES + ["age_days"],
        True,
    ),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def matrix(frame, genre_names):
    genres = {
        f"genre:{genre}": frame["genres"].map(lambda values: int(genre in values))
        for genre in genre_names
    }
    return frame.assign(**genres)


def build_model(numeric, use_catalog, genre_names, c):
    transforms = [("numeric", StandardScaler(), numeric)]
    if use_catalog:
        transforms.append(("publisher", OneHotEncoder(handle_unknown="ignore", min_frequency=30), ["publisher"]))
        if genre_names:
            transforms.append(("genres", "passthrough", [f"genre:{key}" for key in genre_names]))
    return Pipeline([
        ("features", ColumnTransformer(transforms)),
        ("logistic", LogisticRegression(C=c, max_iter=1500, random_state=SEED)),
    ])


def metrics(target, predicted):
    n = len(target)
    if n == 0:
        return {"rows": 0, "positives": 0, "positive_rate": None, "brier": None, "log_loss": None, "average_precision": None}
    positives = int(np.sum(target))
    return {
        "rows": n, "positives": positives, "positive_rate": positives / n,
        "brier": float(brier_score_loss(target, predicted)),
        "log_loss": float(log_loss(target, predicted, labels=[0, 1])),
        "average_precision": float(average_precision_score(target, predicted)) if 0 < positives < n else None,
    }


def get_baselines(train):
    overall = float(train["label"].mean())
    return {
        "historical_rate": overall,
        "season_rate": {
            bool(overlap): float((subset["label"].sum() + 25 * overall) / (len(subset) + 25))
            for overlap, subset in train.groupby(train["season_days"] > 0)
        },
    }


def baseline_predictions(baselines, frame):
    overall = baselines["historical_rate"]
    return {
        "historical_rate": np.repeat(overall, len(frame)),
        "season_rate": np.array([
            baselines["season_rate"].get(value > 0, overall) for value in frame["season_days"]
        ]),
    }


def plot_calibration(path, predictions):
    # Equal-width bins are shared between the logistic model and both baselines.
    results = []
    edges = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
    ax.plot([0, 1], [0, 1], color="0.55", linestyle="--", label="Ideale Kalibrierung")
    for column, name in (
        ("discount_probability_30d", "Logistische Regression"),
        ("historical_rate", "Historische Rabattquote"),
        ("season_rate", "Saisonabhängige Quote"),
    ):
        groups = pd.cut(predictions[column], bins=edges, include_lowest=True)
        points = predictions.groupby(groups, observed=True).agg(
            mean_probability=(column, "mean"), actual_rate=("label", "mean"), rows=("label", "size"),
        )
        ax.plot(points["mean_probability"], points["actual_rate"], marker="o", label=name)
        results.append(points.assign(model=column).reset_index(names="bin"))
    ax.set(
        title="Kalibrierung im chronologischen Abschlusstest",
        xlabel="Mittlere prognostizierte Wahrscheinlichkeit",
        ylabel="Beobachteter Rabattanteil", xlim=(0, 1), ylim=(0, 1),
    )
    ax.legend(loc="upper left")
    fig.savefig(path / "calibration.png", dpi=160)
    plt.close(fig)
    pd.concat(results).to_csv(path / "calibration.csv", index=False)


def report_block(frame):
    valid = frame.loc[frame["label"].notna()]
    return {
        "stichtage": int(frame["as_of_date"].nunique()),
        "games_with_labels": int(valid["app_id"].nunique()),
        "usable_rows": len(valid),
        "positives": int(valid["label"].sum()),
        "excluded_rows_by_reason": frame.loc[frame["label"].isna(), "label_status"].value_counts().to_dict(),
        "seasonal_rows": int((valid["season_days"] > 0).sum()),
        "publisher_calendar_rows": int(((valid["publisher_sale_days"] > 0) | (valid["publisher_sale_active"] > 0)).sum()),
    }


def write_report(out, report):
    split, blocks, result = report["split"], report["blocks"], report["test_metrics"]
    selected = report["selected"]
    lines = [
        "# Logistische Regression für Steam-Rabatte",
        "",
        "Ziel ist der Beginn mindestens einer bestätigten Preisaktion an Tag 1 bis 30.",
        "Die Bewertung verwendet aus SteamDB-Preisverläufen abgeleitete Labels.",
        "",
        "## Chronologischer 70/15/15-Split",
        "",
        f"Abgedeckte Kalendertage: {split['first']} bis {split['last']}. "
        f"Validierung ab {split['validation']}, Test ab {split['test']}.",
        "",
        "| Block | Auswertbare Fenster | Positive Fenster | Spiele | Mit bekanntem Saisontermin | Mit bekanntem Publisher-Sale |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, value in blocks.items():
        lines.append(
            f"| {key} | {value['usable_rows']} | {value['positives']} | {value['games_with_labels']} "
            f"| {value['seasonal_rows']} | {value['publisher_calendar_rows']} |"
        )
    lines += [
        "",
        "## Abschlusstest",
        "",
        f"Die Validierung nach Brier Score wählte `{selected['variant']}` mit `C={selected['C']}` "
        "unter den Modellen mit Saison- und Publisher-Merkmalen.",
        "Average Precision fasst die Precision-Recall-Kurve zusammen.",
        "",
        "| Modell | Brier Score ↓ | Log Loss ↓ | Average Precision ↑ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, scores in result.items():
        lines.append(f"| {name} | {scores['brier']:.4f} | {scores['log_loss']:.4f} | {scores['average_precision']:.4f} |")
    if result["logistic"]["brier"] >= min(result[name]["brier"] for name in ("historical_rate", "season_rate")):
        assessment = "Im Abschlusstest erreichte mindestens eine Baseline einen niedrigeren oder gleichen Brier Score."
    else:
        assessment = "Im Abschlusstest lag der Brier Score der Regression unter beiden Baselines."
    lines += [
        "", assessment, "",
        "Die Teilgruppen und die Sensitivitätsprüfung mit nicht überlappenden Fenstern stehen in `metrics.json`.",
        "Die Kalibrierung ist in `calibration.png` dargestellt.",
        "",
        "## Grenzen",
        "",
        "- Bestätigte Rabatte werden über eine Rückkehr zum vorherigen Preisniveau erkannt. "
        "Lange oder mehrstufige Preisänderungen können deshalb ausgeschlossen oder anders eingeordnet werden.",
        "- Die Quellzeitzone wird angenommen und kann beim Training geändert werden. "
        "Die letzte Preisbeobachtung begrenzt die belastbare Abdeckung pro Spiel.",
        "- Offizielle Kalendereinträge sind selektiv belegt. Fehlende Ankündigungen bedeuten fehlende Information. "
        "Publisher-Zuordnungen und Genres stammen aus dem aktuellen Stammdatenstand.",
        "- Wöchentliche Fenster überlappen sich. Die Anzahl der Zeilen entspricht daher keiner ebenso großen "
        "Zahl unabhängiger Preisereignisse.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fit(games, histories, events, audit, out, inputs):
    if not histories:
        raise ValueError("Keine nutzbaren Preisreihen")
    out.mkdir(parents=True, exist_ok=True)
    split = Split.from_histories(histories)
    raw = pd.DataFrame({**row, "block": block} for block, row in training_rows(games, histories, events, split))
    blocks = {key: report_block(raw.loc[raw["block"] == key]) for key in ("train", "validation", "test")}
    usable = raw.loc[raw["label"].notna()].copy()
    usable["label"] = usable["label"].astype(int)
    train = usable.loc[usable["block"] == "train"]
    validation = usable.loc[usable["block"] == "validation"]
    test = usable.loc[usable["block"] == "test"]
    for key, data in (("train", train), ("validation", validation), ("test", test)):
        if data["label"].nunique() != 2:
            raise ValueError(f"Der Block {key} enthält nicht beide Zielklassen")

    genre_names = sorted({genre for row in train["genres"] for genre in row})
    baselines = get_baselines(train)
    train_x, validation_x = matrix(train, genre_names), matrix(validation, genre_names)
    options, best, winner = [], None, None
    for variant, (numeric, use_catalog) in VARIANTS.items():
        for c in REGULARIZATION:
            pipeline = build_model(numeric, use_catalog, genre_names, c)
            pipeline.fit(train_x, train["label"])
            result = metrics(validation["label"], pipeline.predict_proba(validation_x)[:, 1])
            candidate = {"variant": variant, "C": c, **result}
            options.append(candidate)
            selectable = variant in {"publisher_peers", "publisher_events", "with_catalog_snapshot"}
            if selectable and (
                best is None or (candidate["brier"], candidate["log_loss"]) < (best["brier"], best["log_loss"])
            ):
                best, winner = candidate, pipeline

    validator = {
        key: metrics(validation["label"], scores)
        for key, scores in baseline_predictions(baselines, validation).items()
    }
    test_x = matrix(test, genre_names)
    test_predictions = test[
        ["app_id", "name", "as_of_date", "label", "season_days", "publisher_sale_days", "publisher_sale_active"]
    ].copy()
    test_predictions["discount_probability_30d"] = winner.predict_proba(test_x)[:, 1]
    for key, scores in baseline_predictions(baselines, test).items():
        test_predictions[key] = scores
    tests = {
        "logistic": metrics(test["label"], test_predictions["discount_probability_30d"]),
        **{
            key: metrics(test["label"], test_predictions[key])
            for key in ("historical_rate", "season_rate")
        },
    }
    first_test_origin = min(test_predictions["as_of_date"])
    nonoverlap = ((test_predictions["as_of_date"] - first_test_origin).map(lambda delta: delta.days) % 35) == 0
    slices = {
        "known_season": test_predictions["season_days"] > 0,
        "without_known_season": test_predictions["season_days"] == 0,
        "known_publisher_sale": (test_predictions["publisher_sale_days"] > 0) | (test_predictions["publisher_sale_active"] > 0),
        "non_overlapping": nonoverlap,
    }
    subsets = {
        key: {
            model: metrics(test_predictions.loc[mask, "label"], test_predictions.loc[mask, score])
            for model, score in (
                ("logistic", "discount_probability_30d"),
                ("historical_rate", "historical_rate"),
                ("season_rate", "season_rate"),
            )
        }
        for key, mask in slices.items()
    }
    report = {
        "target": "new_sale_starts_within_30_days",
        "split": {"first": split.first, "validation": split.validation, "test": split.test, "last": split.last},
        "blocks": blocks, "selected": best, "validation_baselines": validator,
        "test_metrics": tests, "test_subsets": subsets, "inputs": inputs, "seed": SEED,
        "calendar": {
            "entries": len(events),
            "seasonal_events": sum(event.event_type != "publisher" for event in events),
            "publisher_events": sum(event.event_type == "publisher" for event in events),
            "first_known": min((event.known for event in events), default=None),
            "last_known": max((event.known for event in events), default=None),
        },
    }
    episodes = [
        {
            "app_id": app_id, "start": entry.start, "end": entry.end,
            "known_at": entry.known, "status": entry.status,
            "reference_eur": entry.reference / 100, "observed_depth_pct": entry.depth,
        }
        for app_id, timeline in histories.items() for entry in timeline.episodes
    ]
    pd.DataFrame(episodes).to_csv(out / "price_episodes.csv", index=False)
    raw[["app_id", "as_of_date", "block", "label", "label_status", "label_available_at"]].to_csv(
        out / "labels.csv", index=False,
    )
    write_json(out / "data_audit.json", audit)
    write_json(out / "metrics.json", report)
    pd.DataFrame(options).to_csv(out / "validation_grid.csv", index=False)
    test_predictions.to_csv(out / "test_predictions.csv", index=False)
    plot_calibration(out, test_predictions)
    pd.DataFrame({
        "feature": winner.named_steps["features"].get_feature_names_out(),
        "coefficient": winner.named_steps["logistic"].coef_[0],
    }).to_csv(out / "coefficients.csv", index=False)
    write_report(out, report)
    joblib.dump({"model": winner, "genre_names": genre_names, "report": report}, out / "logistic.joblib")
    return report


def scenario_rows(candidates, games, events, day, known_through):
    """Keep observed game state fixed and replace the calendar-dependent features."""
    calendar, publisher_events = calendar_features(events, day, known_through=known_through)
    return [
        {
            **row, **calendar,
            **publisher_calendar_features(publisher_events, day, games[row["app_id"]]),
        }
        for row in candidates
    ]


def score_candidates(bundle, candidates):
    frame = pd.DataFrame(candidates)
    return bundle["model"].predict_proba(matrix(frame, bundle["genre_names"]))[:, 1]


def forecast(bundle, games, histories, events, day, out, *, reference_overrides=None, scenario_day=None):
    latest = day is None
    overrides = (reference_overrides or {}) if latest else {}
    model_available = bundle["report"]["split"]["test"]
    if scenario_day is not None:
        if not latest or any(timeline.end > scenario_day for timeline in histories.values()):
            raise ValueError("Das Szenario muss am oder nach den zugrunde liegenden Datenstichtagen liegen.")
        events_without_winter = tuple(event for event in events if event.event_type != "winter")
    by_date = defaultdict(list)
    rows = {}
    for app_id, game in sorted(games.items()):
        timeline = histories.get(app_id)
        as_of_date = (timeline.end if timeline else None) if latest else day
        row = {
            "app_id": app_id, "name": game.name, "as_of_date": as_of_date,
            "discount_probability_30d": None, "status": "missing_history",
        }
        if latest:
            row.update(
                coverage_basis="latest_observation" if as_of_date else None,
                window_start=as_of_date + DAY if as_of_date else None,
                window_end=as_of_date + HORIZON * DAY if as_of_date else None,
                reference_override_eur=None,
                reference_override_verified_on=None,
                reference_override_source=None,
            )
        if scenario_day is not None:
            row.update(
                scenario_as_of_date=scenario_day,
                scenario_window_start=scenario_day + DAY,
                scenario_window_end=scenario_day + HORIZON * DAY,
                baseline_steamwide_sale_days=None,
                scenario_steamwide_sale_days=None,
                scenario_discount_probability_30d=None,
                scenario_delta_pp=None,
                without_winter_signal_probability_30d=None,
                without_winter_signal_delta_pp=None,
            )
        if as_of_date is not None:
            if as_of_date < model_available:
                row["status"] = "before_model_available"
            else:
                by_date[as_of_date].append(app_id)
        rows[app_id] = row

    count = 0
    for origin, app_ids in sorted(by_date.items()):
        available, unavailable = rows_as_of(games, histories, events, origin)
        candidates = [available[app_id] for app_id in app_ids if app_id in available]
        for app_id in app_ids:
            if app_id in unavailable:
                rows[app_id]["status"] = unavailable[app_id]["status"]
        missing_reference = {
            app_id: overrides[app_id, origin]
            for app_id in app_ids
            if (app_id, origin) in overrides and rows[app_id]["status"] == "missing_price_reference"
        }
        if missing_reference:
            recovered, _ = rows_as_of(games, histories, events, origin, reference_overrides=missing_reference)
            for app_id, override in missing_reference.items():
                if app_id in recovered:
                    candidates.append(recovered[app_id])
                    rows[app_id].update(
                        reference_override_eur=override.cents / 100,
                        reference_override_verified_on=override.verified_on,
                        reference_override_source=override.source,
                    )
        if candidates:
            scores = score_candidates(bundle, candidates)
            for candidate, score in zip(candidates, scores):
                rows[candidate["app_id"]].update(discount_probability_30d=score, status="ok")
            if scenario_day is not None:
                future = scenario_rows(candidates, games, events, scenario_day, origin)
                without_winter = scenario_rows(candidates, games, events_without_winter, origin, origin)
                for candidate, scenario, base, later, no_winter in zip(
                    candidates, future, scores, score_candidates(bundle, future),
                    score_candidates(bundle, without_winter),
                ):
                    rows[candidate["app_id"]].update(
                        baseline_steamwide_sale_days=candidate["season_days"],
                        scenario_steamwide_sale_days=scenario["season_days"],
                        scenario_discount_probability_30d=later,
                        scenario_delta_pp=100 * (later - base),
                        without_winter_signal_probability_30d=no_winter,
                        without_winter_signal_delta_pp=100 * (no_winter - base),
                    )
            count += len(candidates)

    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows.values()).to_csv(out, index=False)
    return count
