"""Training und historischer Test der logistischen Regression."""

import json
from collections import defaultdict

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from steam_discount.dataset import (
    DEPTH_TARGET, HORIZON, HISTORY_FEATURES, SEASONAL_FEATURES, Split, annual_features,
    known_season_days, rows_as_of, training_rows,
)
from steam_discount.depth import DEPTH_PREDICTION, fit_depth, predict_depth
from steam_discount.history import DAY


matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


SEED = 42
REGULARIZATION = (0.01, 0.1, 1.0, 10.0)
MODEL_FEATURES = HISTORY_FEATURES + SEASONAL_FEATURES


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def build_model(c):
    return Pipeline([
        ("features", ColumnTransformer([("numeric", StandardScaler(), MODEL_FEATURES)])),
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
    edges = np.linspace(0, 1, 11)
    probability = "discount_probability_30d"
    groups = pd.cut(predictions[probability], bins=edges, include_lowest=True)
    logistic = predictions.groupby(groups, observed=True).agg(
        mean_probability=(probability, "mean"), actual_rate=("label", "mean"), rows=("label", "size"),
    ).reset_index(names="bin").assign(model=probability)

    # Each baseline is evaluated on the test windows that receive its quoted probability.
    historical = pd.DataFrame([{
        "bin": "Alle Testfenster",
        "mean_probability": predictions["historical_rate"].mean(),
        "actual_rate": predictions["label"].mean(),
        "rows": len(predictions),
        "model": "historical_rate",
    }])
    season_names = {False: "ohne bekannten Saisontermin", True: "mit bekanntem Saisontermin"}
    season = predictions.groupby(predictions["season_days"].gt(0)).agg(
        mean_probability=("season_rate", "mean"), actual_rate=("label", "mean"), rows=("label", "size"),
    )

    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#dce4ee", linewidth=0.8)
    ax.grid(which="minor", color="#edf1f6", linewidth=0.5)
    ax.plot([0, 1], [0, 1], color="#758699", linestyle="--", label="Ideale Kalibrierung")
    ax.plot(logistic["mean_probability"], logistic["actual_rate"], marker="o", color="#1565a7",
            label="Logistische Regression")
    ax.scatter(historical["mean_probability"], historical["actual_rate"], marker="D", s=70,
               color="#a84a1e", zorder=4, label="Historische Baseline")
    for has_season, point in season.iterrows():
        ax.scatter(point["mean_probability"], point["actual_rate"], marker="s" if has_season else "P",
                   s=82, color="#74419b", zorder=4, label=f"Saison-Baseline {season_names[has_season]}")
    ax.set(title="Kalibrierung im historischen Backtest", xlim=(0, 1), ylim=(0, 1))
    ax.set_xlabel("Mittlere vorhergesagte Wahrscheinlichkeit\nfür einen Rabattstart",
                  fontsize=13, fontweight="semibold", labelpad=9)
    ax.set_ylabel("Beobachteter Anteil der Testfenster\nmit Rabattstart",
                  fontsize=13, fontweight="semibold", labelpad=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(0.10))
        axis.set_minor_locator(MultipleLocator(0.05))
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="both", which="major", labelsize=9.5, length=4, pad=4)
    ax.tick_params(axis="both", which="minor", length=2.5)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(path / "calibration.png", dpi=220)
    plt.close(fig)
    season = season.rename(index=season_names).reset_index(names="bin").assign(model="season_rate")
    pd.concat([logistic, historical, season], ignore_index=True).to_csv(path / "calibration.csv", index=False)


def evaluate_classification(path, predictions):
    target = predictions["label"]
    probability = predictions["discount_probability_30d"]
    threshold = 0.5
    predicted_positive = probability >= threshold
    roc_auc = float(roc_auc_score(target, probability))
    fpr, tpr, _ = roc_curve(target, probability)

    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
    ax.plot(fpr, tpr, color="#1565a7", label=f"Logistische Regression (AUC {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="0.55", linestyle="--", label="Zufallsreferenz")
    ax.scatter(predicted_positive[target == 0].mean(), predicted_positive[target == 1].mean(),
               color="#a83423", zorder=3, label=f"Schwellenwert {threshold:.0%}")
    ax.set(
        title="ROC-Kurve im historischen Backtest",
        xlabel="Falsch-Positiv-Rate (1 − Spezifität)",
        ylabel="Richtig-Positiv-Rate (Sensitivität)", xlim=(0, 1), ylim=(0, 1),
    )
    ax.legend(loc="lower right")
    fig.savefig(path / "roc.png", dpi=160)
    plt.close(fig)
    return {
        "threshold": threshold,
        "f1": float(f1_score(target, predicted_positive, zero_division=0)),
        "roc_auc": roc_auc,
    }


def report_block(frame):
    valid = frame.loc[frame["label"].notna()]
    return {
        "stichtage": int(frame["as_of_date"].nunique()),
        "games_with_labels": int(valid["app_id"].nunique()),
        "usable_rows": len(valid),
        "positives": int(valid["label"].sum()),
        "excluded_rows_by_reason": frame.loc[frame["label"].isna(), "label_status"].value_counts().to_dict(),
        "seasonal_rows": int((valid["season_days"] > 0).sum()),
    }


def write_report(out, report):
    split, blocks, result = report["split"], report["blocks"], report["test_metrics"]
    selected = report["selected"]
    classification = report["classification"]
    depth = report["depth"]
    lines = [
        "# Zwei Modellstufen für Steam-Rabatte",
        "",
        "Ziel ist der Beginn mindestens einer bestätigten Preisaktion an Tag 1 bis 30.",
        "Die Bewertung verwendet aus SteamDB-Preisverläufen abgeleitete Labels.",
        "Die lineare Regression schätzt die höchste Rabatttiefe im selben Fenster unter der Annahme eines neuen Rabattstarts.",
        "Das Modell verwendet die Preishistorie und die Position im Jahresverlauf. "
        "Der Sale-Kalender liefert die saisonabhängige Baseline und die Vergleichsgruppen.",
        "Die früheren Modellvergleiche und die Prüfung der Nachkalibrierung stehen "
        "im [CRISP-DM-Plan](../../MODEL_PLAN.md#entscheidungsweg-zum-grundmodell).",
        "",
        "## Chronologischer 70/15/15-Split",
        "",
        f"Abgedeckte Kalendertage: {split['first']} bis {split['last']}. "
        f"Validierung ab {split['validation']}, Test ab {split['test']}.",
        "",
        "| Block | Auswertbare Fenster | Positive Fenster | Spiele | Mit bekanntem Saisontermin |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, value in blocks.items():
        lines.append(
            f"| {key} | {value['usable_rows']} | {value['positives']} | {value['games_with_labels']} "
            f"| {value['seasonal_rows']} |"
        )
    lines += [
        "",
        "## Historischer Backtest der Rabattwahrscheinlichkeit",
        "",
        f"Für `{selected['variant']}` ergab die Modellauswahl mit `C={selected['C']}` "
        f"den niedrigsten Brier Score ({selected['brier']:.4f}).",
        "Average Precision fasst die Precision-Recall-Kurve zusammen.",
        "",
        "| Modell | Brier Score ↓ | Log Loss ↓ | Average Precision ↑ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, scores in result.items():
        lines.append(f"| {name} | {scores['brier']:.4f} | {scores['log_loss']:.4f} | {scores['average_precision']:.4f} |")
    if result["logistic"]["brier"] >= min(result[name]["brier"] for name in ("historical_rate", "season_rate")):
        assessment = "Im Backtest erreichte mindestens eine Baseline einen niedrigeren oder gleichen Brier Score."
    else:
        assessment = "Im Backtest lag der Brier Score der Regression unter beiden Baselines."
    lines += [
        "", assessment, "",
        "Die Teilgruppen und die Sensitivitätsprüfung mit nicht überlappenden Fenstern stehen in `metrics.json`.",
        "Die Kalibrierung ist in `calibration.png` dargestellt.",
        f"Der F1-Score bei einem Schwellenwert von {classification['threshold']:.0%} beträgt {classification['f1']:.4f}.",
        f"Die ROC-AUC beträgt {classification['roc_auc']:.4f}. [ROC-Kurve](roc.png)",
        "",
        "## Historischer Backtest der Rabatthöhe",
        "",
        f"Die lineare Regression wurde auf {depth['positive_rows']['train']} bestätigten positiven Fenstern trainiert.",
        f"Die Fehler stammen aus {depth['positive_rows']['test']} positiven Testfenstern und sind in Prozentpunkten angegeben.",
        "",
        "| Modell | MAE ↓ | RMSE ↓ |",
        "| --- | ---: | ---: |",
    ]
    for key, name in (("linear", "Lineare Regression"), ("training_median", "Trainingsmedian"),
                      ("last_confirmed", "Letzte bekannte Rabatthöhe")):
        scores = depth["test_metrics"][key]
        lines.append(f"| {name} | {scores['mae_pp']:.2f} | {scores['rmse_pp']:.2f} |")
    lines += [
        "",
        f"{depth['raw_outside_bounds']['test']} Rohprognosen im Test lagen außerhalb von 0 bis 100 %. "
        "Der Export begrenzt die ausgegebene Schätzung auf diesen Bereich.",
        "Die Auswertung mit und ohne bekannten Saisontermin steht in `metrics.json`. "
        "[Rabatthöhen und Vorhersagefehler je Testfenster](depth_test_predictions.csv)",
        "",
        "## Grenzen",
        "",
        "- Der Testblock wurde bereits für frühere Modellversionen ausgewertet. "
        "Eine unabhängige abschließende Bewertung benötigt spätere, bisher ungenutzte Preisdaten.",
        "- Bestätigte Rabatte werden über eine Rückkehr zum vorherigen Preisniveau erkannt. "
        "Lange oder mehrstufige Preisänderungen können deshalb ausgeschlossen oder anders eingeordnet werden.",
        "- Die Quellzeitzone wird angenommen und kann beim Training geändert werden. "
        "Die letzte Preisbeobachtung begrenzt die belastbare Abdeckung pro Spiel.",
        "- Die Auswertung nach Sale-Terminen beruht auf den belegten Kalenderankündigungen.",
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

    baselines = get_baselines(train)
    options, best, winner = [], None, None
    for c in REGULARIZATION:
        pipeline = build_model(c)
        pipeline.fit(train, train["label"])
        result = metrics(validation["label"], pipeline.predict_proba(validation)[:, 1])
        candidate = {"variant": "annual_pattern", "C": c, **result}
        options.append(candidate)
        if best is None or (candidate["brier"], candidate["log_loss"]) < (best["brier"], best["log_loss"]):
            best, winner = candidate, pipeline

    validation_baselines = {
        key: metrics(validation["label"], scores)
        for key, scores in baseline_predictions(baselines, validation).items()
    }
    test_predictions = test[["app_id", "name", "as_of_date", "label", "season_days"]].copy()
    test_predictions["discount_probability_30d"] = winner.predict_proba(test)[:, 1]
    for key, scores in baseline_predictions(baselines, test).items():
        test_predictions[key] = scores
    classification = evaluate_classification(out, test_predictions)
    score_columns = {
        "logistic": "discount_probability_30d",
        "historical_rate": "historical_rate",
        "season_rate": "season_rate",
    }
    test_metrics = {
        model: metrics(test_predictions["label"], test_predictions[column])
        for model, column in score_columns.items()
    }
    first_test_origin = min(test_predictions["as_of_date"])
    nonoverlap = ((test_predictions["as_of_date"] - first_test_origin).map(lambda delta: delta.days) % 35) == 0
    slices = {
        "known_season": test_predictions["season_days"] > 0,
        "without_known_season": test_predictions["season_days"] == 0,
        "non_overlapping": nonoverlap,
    }
    subsets = {
        key: {
            model: metrics(test_predictions.loc[mask, "label"], test_predictions.loc[mask, column])
            for model, column in score_columns.items()
        }
        for key, mask in slices.items()
    }
    depth_model, depth_report = fit_depth(train, validation, test, MODEL_FEATURES, out)
    report = {
        "target": "new_sale_starts_within_30_days",
        "split": {"first": split.first, "validation": split.validation, "test": split.test, "last": split.last},
        "blocks": blocks, "selected": best, "validation_baselines": validation_baselines,
        "model_features": MODEL_FEATURES,
        "classification": classification,
        "depth": depth_report,
        "test_metrics": test_metrics, "test_subsets": subsets, "inputs": inputs, "seed": SEED,
        "calendar": {
            "entries": len(events),
            "seasonal_events": len({event.event_id for event in events}),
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
    raw[["app_id", "as_of_date", "block", "label", "label_status", "label_available_at", DEPTH_TARGET]].to_csv(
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
    joblib.dump({"model": winner, "depth_model": depth_model, "report": report}, out / "logistic.joblib")
    return report


def forecast_scores(bundle, frame):
    scores = pd.DataFrame({"discount_probability_30d": bundle["model"].predict_proba(frame)[:, 1]}, index=frame.index)
    if bundle.get("depth_model") is not None:
        scores[DEPTH_PREDICTION] = predict_depth(bundle["depth_model"], frame)[DEPTH_PREDICTION]
    return scores.to_dict("records")


def forecast(bundle, games, histories, day, out, *, reference_overrides=None, scenario_day=None, events=()):
    latest = day is None
    overrides = (reference_overrides or {}) if latest else {}
    model_available = bundle["report"]["split"]["test"]
    has_depth = bundle.get("depth_model") is not None
    if scenario_day is not None:
        if not latest or any(timeline.end > scenario_day for timeline in histories.values()):
            raise ValueError("Das Szenario muss am oder nach den zugrunde liegenden Datenstichtagen liegen.")
        scenario_annual = annual_features(scenario_day)
    by_date = defaultdict(list)
    rows = {}
    for app_id, game in sorted(games.items()):
        timeline = histories.get(app_id)
        as_of_date = (timeline.end if timeline else None) if latest else day
        row = {
            "app_id": app_id, "name": game.name, "as_of_date": as_of_date,
            "discount_probability_30d": None, "status": "missing_history",
        }
        if has_depth:
            row[DEPTH_PREDICTION] = None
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
            )
            if has_depth:
                row[f"scenario_{DEPTH_PREDICTION}"] = None
        if as_of_date is not None:
            if as_of_date < model_available:
                row["status"] = "before_model_available"
            else:
                by_date[as_of_date].append(app_id)
        rows[app_id] = row

    count = 0
    for origin, app_ids in sorted(by_date.items()):
        available, unavailable = rows_as_of(games, histories, origin)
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
            recovered, _ = rows_as_of(games, histories, origin, reference_overrides=missing_reference)
            for app_id, override in missing_reference.items():
                if app_id in recovered:
                    candidates.append(recovered[app_id])
                    rows[app_id].update(
                        reference_override_eur=override.cents / 100,
                        reference_override_verified_on=override.verified_on,
                        reference_override_source=override.source,
                    )
        if candidates:
            observed = pd.DataFrame(candidates)
            scores = forecast_scores(bundle, observed)
            for candidate, score in zip(candidates, scores):
                rows[candidate["app_id"]].update(score, status="ok")
            if scenario_day is not None:
                scenario_scores = forecast_scores(bundle, observed.assign(**scenario_annual))
                baseline_sale_days = known_season_days(events, origin)
                scenario_sale_days = known_season_days(events, scenario_day, known_through=origin)
                for candidate, base, later in zip(candidates, scores, scenario_scores):
                    rows[candidate["app_id"]].update(
                        baseline_steamwide_sale_days=baseline_sale_days,
                        scenario_steamwide_sale_days=scenario_sale_days,
                        scenario_delta_pp=100 * (later["discount_probability_30d"] - base["discount_probability_30d"]),
                        **{f"scenario_{key}": value for key, value in later.items()},
                    )
            count += len(candidates)

    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows.values()).to_csv(out, index=False)
    return count
