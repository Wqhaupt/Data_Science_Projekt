"""Lokale CLI für Datenprüfung, Modelltraining und Rabattprognosen."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import joblib

from steam_discount.dataset import load_calendar, load_reference_overrides
from steam_discount.history import load_games, load_histories
from steam_discount.logistic import MODEL_FEATURES, fit, forecast, write_json


def digest(paths, root):
    combined = hashlib.sha256()
    for path in sorted(paths):
        combined.update(path.relative_to(root).as_posix().encode() + b"\0")
        combined.update(hashlib.sha256(path.read_bytes()).digest())
    return combined.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data"))
    parser.add_argument("--source-timezone", default=None, help="Zeitzone der CSV-Zeitstempel, Standard: UTC")
    parser.add_argument("--date-shift", type=int, choices=(-1, 0, 1), default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_cmd = commands.add_parser("audit")
    audit_cmd.add_argument("--out", type=Path, default=Path("artifacts/logistic/data_audit.json"))
    train_cmd = commands.add_parser("train", help="Rabattwahrscheinlichkeit und Rabatthöhe trainieren")
    train_cmd.add_argument("--out", type=Path, default=Path("artifacts/logistic"))
    predict_cmd = commands.add_parser("predict")
    predict_cmd.add_argument("--model", type=Path, default=Path("artifacts/logistic/logistic.joblib"))
    origin = predict_cmd.add_mutually_exclusive_group(required=True)
    origin.add_argument("--as-of", type=date.fromisoformat, help="Gemeinsamer, vollstaendig abgedeckter Stichtag")
    origin.add_argument("--latest", action="store_true", help="Je Spiel den letzten beobachteten Preisstand verwenden")
    predict_cmd.add_argument(
        "--scenario-as-of", type=date.fromisoformat,
        help="Mit --latest die beobachtete Preishistorie fuer ein spaeteres 30-Tage-Fenster auswerten",
    )
    predict_cmd.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "predict" and args.scenario_as_of is not None and not args.latest:
        parser.error("--scenario-as-of setzt --latest voraus.")

    bundle = joblib.load(args.model) if args.command == "predict" else None
    if bundle and bundle["report"].get("model_features") != MODEL_FEATURES:
        parser.error("Dieses Modell verwendet einen anderen Merkmalsumfang. Bitte mit 'train' neu trainieren.")
    training_inputs = bundle["report"]["inputs"] if bundle else {}
    source_timezone = args.source_timezone or training_inputs.get("source_timezone", "UTC")
    date_shift = args.date_shift if args.date_shift is not None else training_inputs.get("date_shift", 0)
    if bundle and (source_timezone, date_shift) != (training_inputs["source_timezone"], training_inputs["date_shift"]):
        parser.error("Zeitzone und Datumsversatz muessen dem trainierten Modell entsprechen.")
    if bundle and args.as_of is not None and args.as_of < bundle["report"]["split"]["test"]:
        parser.error("Der Stichtag muss nach der Modellauswahl liegen (ab Beginn des Testblocks).")

    master = args.data / "masterdata.csv"
    historic = args.data / "historic"
    calendar = args.data / "calendars" / "steam_events.csv"
    games = load_games(master)
    latest = args.command == "predict" and args.latest
    histories, audit = load_histories(
        historic, games, source_timezone, date_shift, include_last_observed_day=latest,
    )
    if args.command == "audit":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, audit)
        print(f"{audit['matched_ids']} passende App-IDs. Datenbericht: {args.out}")
        return

    if args.command == "train":
        events = load_calendar(calendar)
        paths = [master, calendar, *historic.glob("*.csv")]
        inputs = {
            "sha256": digest(paths, args.data),
            "source_timezone": source_timezone, "date_shift": date_shift,
            "calendar_sha256": digest([calendar], args.data),
            "forecast_timezone": "Europe/Berlin",
        }
        report = fit(games, histories, events, audit, args.out, inputs)
        print(json.dumps({
            "selected": report["selected"], "test_metrics": report["test_metrics"],
            "depth_test_metrics": report["depth"]["test_metrics"],
        }, indent=2))
        print(f"Ausgabe: {args.out}")
    else:
        filename = "forecast_latest.csv" if latest else "forecast.csv"
        if args.scenario_as_of is not None:
            filename = f"forecast_scenario_{args.scenario_as_of}.csv"
        output = args.out or Path("artifacts/logistic") / filename
        overrides = load_reference_overrides(args.data / "regular_price_overrides.csv") if latest else {}
        events = load_calendar(calendar) if args.scenario_as_of is not None else ()
        count = forecast(
            bundle, games, histories, args.as_of, output,
            reference_overrides=overrides, scenario_day=args.scenario_as_of, events=events,
        )
        origin_text = "mit individuellem Datenstichtag" if latest else f"fuer {args.as_of}"
        print(f"{count}/{len(games)} Prognosen {origin_text}. Ausgabe: {output}")


if __name__ == "__main__":
    main()
