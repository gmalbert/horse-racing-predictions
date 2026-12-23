#!/usr/bin/env python3
"""Validate daily US ingestion health and detect coverage drift.

This script is designed for CI/workflow guardrails. It checks that:
- core US racecard/source-report artifacts exist
- race/runner volumes are above minimum thresholds
- ML odds coverage is above minimum
- today's race volume is not drifting too far below recent history

Outputs:
- data/processed/us_ingestion_validation_<date>.json
- data/processed/us_ingestion_validation_<date>.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
INCOMPLETE_CARD_CHECKS = {
    "min_total_races",
    "min_total_runners",
    "coverage_drift_guard",
    "harness_source_coverage",
    "thoroughbred_source_coverage",
}
PARTIAL_EXIT_CODE = 3


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _summarize_racecards(payload: dict) -> dict:
    racecards = [race for race in (payload.get("racecards") or []) if race.get('runners')]
    total_races = len(racecards)
    total_runners = 0
    runners_with_ml = 0
    tracks = set()

    for race in racecards:
        track = (race.get("track") or race.get("course") or "").strip()
        if track:
            tracks.add(track)
        runners = race.get("runners") or []
        total_runners += len(runners)
        for r in runners:
            ml = (r.get("ml_odds") or r.get("odds") or "").strip()
            if ml and ml not in {"-", "N/A"}:
                runners_with_ml += 1

    ml_coverage = (runners_with_ml / total_runners) if total_runners else 0.0
    return {
        "total_races": total_races,
        "total_runners": total_runners,
        "unique_tracks": len(tracks),
        "runners_with_ml_odds": runners_with_ml,
        "ml_odds_coverage": ml_coverage,
    }


def _collect_recent_totals(current_date: str, lookback_days: int) -> list[int]:
    totals = []
    cutoff = (datetime.fromisoformat(current_date) - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
    # Count comparable, runner-bearing cards. Old source reports included track
    # landing-page placeholders and cannot establish an actual race baseline.
    for path in sorted(RAW_DIR.glob("us_racecards_*.json")):
        day = path.stem.rsplit('_', 1)[-1]
        if not cutoff <= day < current_date:
            continue
        try:
            payload = _read_json(path)
        except Exception:
            continue
        total_races = _summarize_racecards(payload)['total_races']
        if total_races > 0:
            totals.append(total_races)
    return totals[-lookback_days:]


def _harness_source_checks(report: dict, racecards: dict) -> list[dict]:
    """A working thoroughbred feed cannot mask loss of the harness provider."""
    groups = report.get('groups') or {}
    rows = [row for group_rows in groups.values() for row in group_rows
            if row.get('group') in {'T1-H', 'T2-H'}]
    failed = sorted({r['track_code'] for r in rows if r.get('status') == 'collection_error'})
    harness_races = [r for r in racecards.get('racecards', [])
                     if r.get('runners') and r.get('type') == 'Harness']
    if not rows:
        return []
    ok = bool(harness_races) or not failed
    return [{'name': 'harness_source_coverage', 'ok': ok,
             'message': f'{len(harness_races)} harness races; collection failures: {", ".join(failed) or "none"}'}]


def _thoroughbred_source_checks(report: dict, racecards: dict) -> list[dict]:
    """A large harness card must not masquerade as complete Thoroughbred coverage."""
    rows = [row for group_rows in (report.get("groups") or {}).values()
            for row in group_rows if row.get("group") in {"T1-TB", "T2-TB", "T3"}]
    if not rows:
        return []
    failed = sorted({row.get("track_code", "unknown") for row in rows
                     if row.get("status") == "collection_error"})
    flat = [race for race in racecards.get("racecards", [])
            if race.get("runners") and race.get("type") == "Thoroughbred"]
    return [{"name": "thoroughbred_source_coverage", "ok": bool(flat) or not failed,
             "message": f"{len(flat)} Thoroughbred races; collection failures: {', '.join(failed) or 'none'}"}]


def _to_markdown(result: dict) -> str:
    checks = result["checks"]
    lines = [
        "# US Ingestion Validation Report",
        "",
        f"- Date: {result['date']}",
        f"- Status: **{result['status']}**",
        f"- Generated At (UTC): {result['generated_at_utc']}",
        "",
        "## Metrics",
        "",
        f"- Total races: {result['metrics']['total_races']}",
        f"- Total runners: {result['metrics']['total_runners']}",
        f"- Unique tracks: {result['metrics']['unique_tracks']}",
        f"- ML odds coverage: {result['metrics']['ml_odds_coverage']:.1%}",
        "",
        "## Checks",
        "",
    ]

    for chk in checks:
        icon = "PASS" if chk["ok"] else "FAIL"
        lines.append(f"- [{icon}] {chk['name']}: {chk['message']}")

    if result.get("alerts"):
        lines.extend(["", "## Alerts", ""])
        for alert in result["alerts"]:
            lines.append(f"- {alert}")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate US ingestion health")
    parser.add_argument("--date", required=True, help="Date in YYYY-MM-DD")
    parser.add_argument("--min-total-races", type=int, default=8)
    parser.add_argument("--min-total-runners", type=int, default=50)
    parser.add_argument("--min-ml-odds-coverage", type=float, default=0.50)
    parser.add_argument("--lookback-days", type=int, default=14)
    parser.add_argument("--min-drift-ratio", type=float, default=0.50)
    parser.add_argument(
        "--allow-partial-card",
        action="store_true",
        help="Exit 3 for a nonempty card whose only failures are race or harness coverage checks",
    )
    parser.add_argument(
        "--allow-empty-racecards",
        action="store_true",
        help="Do not fail threshold checks when racecards file exists but contains zero races",
    )
    parser.add_argument(
        "--require-source-report",
        action="store_true",
        help="Fail when data/raw/us_source_report_<date>.json is missing",
    )
    args = parser.parse_args()

    date_str = args.date
    racecards_path = RAW_DIR / f"us_racecards_{date_str}.json"
    source_report_path = RAW_DIR / f"us_source_report_{date_str}.json"

    checks = []
    alerts = []

    racecards_exists = racecards_path.exists()
    source_report_exists = source_report_path.exists()

    checks.append(
        {
            "name": "racecards_file_exists",
            "ok": racecards_exists,
            "message": str(racecards_path),
        }
    )
    source_report_ok = source_report_exists or (not args.require_source_report)
    source_report_msg = str(source_report_path)
    if not source_report_exists and not args.require_source_report:
        source_report_msg += " (missing, non-blocking)"

    checks.append(
        {
            "name": "source_report_exists",
            "ok": source_report_ok,
            "message": source_report_msg,
        }
    )

    metrics = {
        "total_races": 0,
        "total_runners": 0,
        "unique_tracks": 0,
        "runners_with_ml_odds": 0,
        "ml_odds_coverage": 0.0,
        "historical_median_total_races": 0.0,
    }

    if racecards_exists:
        payload = _read_json(racecards_path)
        metrics.update(_summarize_racecards(payload))

    empty_allowed = args.allow_empty_racecards and metrics["total_races"] == 0 and racecards_exists
    empty_suffix = " (empty racecards allowed)" if empty_allowed else ""

    checks.append(
        {
            "name": "min_total_races",
            "ok": empty_allowed or (metrics["total_races"] >= args.min_total_races),
            "message": f"{metrics['total_races']} >= {args.min_total_races}{empty_suffix}",
        }
    )
    checks.append(
        {
            "name": "min_total_runners",
            "ok": empty_allowed or (metrics["total_runners"] >= args.min_total_runners),
            "message": f"{metrics['total_runners']} >= {args.min_total_runners}{empty_suffix}",
        }
    )
    checks.append(
        {
            "name": "min_ml_odds_coverage",
            "ok": empty_allowed or (metrics["ml_odds_coverage"] >= args.min_ml_odds_coverage),
            "message": (
                f"{metrics['ml_odds_coverage']:.1%} >= {args.min_ml_odds_coverage:.1%}{empty_suffix}"
            ),
        }
    )

    historical_totals = _collect_recent_totals(date_str, args.lookback_days)
    if historical_totals:
        median_total = float(statistics.median(historical_totals))
        metrics["historical_median_total_races"] = median_total
        min_allowed = median_total * args.min_drift_ratio
        drift_ok = metrics["total_races"] >= min_allowed
        checks.append(
            {
                "name": "coverage_drift_guard",
                "ok": drift_ok,
                "message": (
                    f"today={metrics['total_races']} vs median={median_total:.1f}, "
                    f"min_allowed={min_allowed:.1f}"
                ),
            }
        )
        if not drift_ok:
            alerts.append("Coverage drift detected: race volume significantly below recent baseline.")
    else:
        checks.append(
            {
                "name": "coverage_drift_guard",
                "ok": True,
                "message": "Insufficient history for drift baseline; check skipped",
            }
        )

    # Cross-check source report totals if available.
    if source_report_exists:
        report = _read_json(source_report_path)
        checks.extend(_harness_source_checks(report, _read_json(racecards_path) if racecards_exists else {}))
        checks.extend(_thoroughbred_source_checks(report, _read_json(racecards_path) if racecards_exists else {}))
        src_counts = report.get("source_counts") or {}
        report_total = _safe_int(src_counts.get("total_races"), 0)
        checks.append(
            {
                "name": "source_report_total_matches_racecards",
                "ok": report_total == metrics["total_races"],
                "message": f"report_total={report_total}, racecards_total={metrics['total_races']}",
            }
        )

    failed_checks = [check for check in checks if not check["ok"]]
    partial = (
        args.allow_partial_card
        and bool(failed_checks)
        and source_report_exists
        and metrics["total_races"] > 0
        and all(check["name"] in INCOMPLETE_CARD_CHECKS for check in failed_checks)
    )
    status = "PARTIAL" if partial else "FAIL" if failed_checks else "PASS"

    result = {
        "date": date_str,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "checks": checks,
        "metrics": metrics,
        "alerts": alerts,
    }

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out_json = PROC_DIR / f"us_ingestion_validation_{date_str}.json"
    out_md = PROC_DIR / f"us_ingestion_validation_{date_str}.md"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    out_md.write_text(_to_markdown(result), encoding="utf-8")

    print(f"Validation status: {status}")
    for check in failed_checks:
        print(f"[FAIL] {check['name']}: {check['message']}")
    print(f"Saved JSON report: {out_json}")
    print(f"Saved Markdown report: {out_md}")

    if not failed_checks:
        return 0
    if partial:
        return PARTIAL_EXIT_CODE
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
