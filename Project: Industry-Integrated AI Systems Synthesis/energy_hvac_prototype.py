"""Read-only energy decision support using historical public datasets.

The workflow is an offline research replay, not a live building assessment or
an HVAC control system.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from public_datasets import load_public_datasets

REQUIRED_COLUMNS = (
    "timestamp",
    "energy_kwh",
    "outdoor_temp_c",
)
OPTIONAL_SENSOR_COLUMNS = ("indoor_temp_c", "occupancy_fraction")
FEATURE_COLUMNS = (
    "energy_lag_1h",
    "energy_lag_24h",
    "outdoor_temp_c",
    "next_hour_sin",
    "next_hour_cos",
    "next_weekday",
)
COMFORT_LIMIT_C = 27.5
MAX_DATA_AGE = pd.Timedelta(hours=2)


@dataclass(frozen=True)
class QualityReport:
    rows_received: int
    invalid_or_missing_values: int
    values_imputed: int
    unresolved_values: int
    data_ready: bool


def _scheduled_occupancy(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Return a synthetic weekday business-hours occupancy schedule."""
    weekday = timestamps.day_of_week < 5
    business_hours = (timestamps.hour >= 8) & (timestamps.hour < 18)
    return np.where(weekday & business_hours, 0.85, 0.15)


def generate_synthetic_building_data(
    periods: int = 24 * 75,
    seed: int = 31,
    inject_incident: bool = True,
) -> pd.DataFrame:
    """Create synthetic hourly readings for isolated unit and policy tests."""
    if periods < 24 * 14:
        raise ValueError("periods must cover at least 14 days for lag features")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=periods, freq="h")
    hour = timestamps.hour.to_numpy()
    day_number = np.arange(periods) / 24
    outdoor = (
        13
        + 7 * np.sin(2 * np.pi * day_number / 75 - 0.8)
        + 3 * np.sin(2 * np.pi * hour / 24 - 1.2)
        + rng.normal(0, 0.9, periods)
    )
    occupancy = _scheduled_occupancy(timestamps)
    cooling_load = np.maximum(outdoor - 18, 0)
    daily_load = 2.2 * np.sin(2 * np.pi * (hour - 7) / 24)
    energy = (
        34
        + 1.25 * cooling_load
        + 8.5 * occupancy
        + daily_load
        + rng.normal(0, 1.6, periods)
    )
    indoor = (
        21.7
        + 0.09 * cooling_load
        + 0.6 * occupancy
        + rng.normal(0, 0.35, periods)
    )

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "energy_kwh": energy,
            "outdoor_temp_c": outdoor,
            "indoor_temp_c": indoor,
            "occupancy_fraction": occupancy,
        }
    )

    # A single missing sample tests bounded interpolation; the final event tests
    # anomaly and comfort escalation without implying a verified equipment fault.
    frame.loc[123, "energy_kwh"] = np.nan
    if inject_incident:
        frame.loc[periods - 1, "energy_kwh"] += 28
        frame.loc[periods - 1, "indoor_temp_c"] = 29.1
    return frame


def validate_and_repair(
    readings: pd.DataFrame,
) -> tuple[pd.DataFrame, QualityReport]:
    """Validate sensors and report whether the newest required readings are usable."""
    missing_columns = set(REQUIRED_COLUMNS) - set(readings.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    columns = [*REQUIRED_COLUMNS]
    columns.extend(column for column in OPTIONAL_SENSOR_COLUMNS if column in readings)
    frame = readings.loc[:, columns].copy()
    for column in OPTIONAL_SENSOR_COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if frame["timestamp"].isna().any():
        raise ValueError("Timestamp contains missing or invalid values")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed")
    frame = frame.sort_values("timestamp").set_index("timestamp")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Timestamps must be ordered")

    valid_ranges = {
        "energy_kwh": (0, 1000),
        "outdoor_temp_c": (-40, 60),
        "indoor_temp_c": (5, 45),
        "occupancy_fraction": (0, 1),
    }
    for column, (lower, upper) in valid_ranges.items():
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        out_of_range = ~frame[column].between(lower, upper)
        frame.loc[out_of_range, column] = np.nan

    required_sensor_columns = list(REQUIRED_COLUMNS[1:])
    active_columns = required_sensor_columns + [
        column
        for column in OPTIONAL_SENSOR_COLUMNS
        if frame[column].notna().any()
    ]
    before = int(frame[active_columns].isna().sum().sum())
    repaired = frame.copy()
    repaired[active_columns] = repaired[active_columns].interpolate(
        method="time", limit=2, limit_area="inside"
    )
    after = int(repaired[active_columns].isna().sum().sum())
    report = QualityReport(
        rows_received=len(frame),
        invalid_or_missing_values=before,
        values_imputed=before - after,
        unresolved_values=after,
        data_ready=not repaired[required_sensor_columns].iloc[-1].isna().any(),
    )
    return repaired.reset_index(), report


def build_supervised_data(readings: pd.DataFrame) -> pd.DataFrame:
    """Build next-hour features from measured energy, weather, and calendar time."""
    frame = readings.set_index("timestamp").copy()
    next_timestamps = frame.index + pd.Timedelta(hours=1)
    next_hour = next_timestamps.hour.to_numpy()
    next_weekday = (next_timestamps.day_of_week < 5).astype(int)

    features = pd.DataFrame(
        {
            "energy_lag_1h": frame["energy_kwh"],
            # At time t, this is the reading 23 hours earlier: 24 hours before t+1.
            "energy_lag_24h": frame["energy_kwh"].shift(23),
            "outdoor_temp_c": frame["outdoor_temp_c"],
            "next_hour_sin": np.sin(2 * np.pi * next_hour / 24),
            "next_hour_cos": np.cos(2 * np.pi * next_hour / 24),
            "next_weekday": next_weekday,
        },
        index=frame.index,
    )
    features["target_energy_kwh"] = frame["energy_kwh"].shift(-1)
    features["target_timestamp"] = next_timestamps
    return features.dropna(subset=[*FEATURE_COLUMNS, "target_energy_kwh"])


def summarize_operating_patterns(readings: pd.DataFrame) -> dict[str, Any]:
    """Summarize measured energy and available weather or occupancy associations."""
    frame = readings.copy()
    hourly_energy = frame.groupby(frame["timestamp"].dt.hour)["energy_kwh"].mean()
    energy_weather_correlation = frame[["energy_kwh", "outdoor_temp_c"]].corr().iloc[0, 1]
    energy_occupancy_correlation = None
    if "occupancy_fraction" in frame and frame["occupancy_fraction"].notna().any():
        energy_occupancy_correlation = frame[
            ["energy_kwh", "occupancy_fraction"]
        ].corr().iloc[0, 1]
    return {
        "energy_mean_kwh": float(frame["energy_kwh"].mean()),
        "energy_median_kwh": float(frame["energy_kwh"].median()),
        "energy_std_kwh": float(frame["energy_kwh"].std()),
        "energy_weather_correlation": (
            float(energy_weather_correlation)
            if pd.notna(energy_weather_correlation)
            else None
        ),
        "energy_occupancy_correlation": (
            float(energy_occupancy_correlation)
            if pd.notna(energy_occupancy_correlation)
            else None
        ),
        "mean_energy_by_hour_kwh": {
            str(hour): float(value) for hour, value in hourly_energy.items()
        },
        "interpretation_note": "Descriptive associations only; not causal effects.",
    }


def fit_and_evaluate(
    readings: pd.DataFrame,
) -> tuple[RandomForestRegressor, dict[str, Any], float, pd.DataFrame]:
    """Train chronologically, calibrate a residual threshold, and evaluate holdout."""
    supervised = build_supervised_data(readings)
    count = len(supervised)
    train_end = int(count * 0.70)
    calibration_end = int(count * 0.85)
    if train_end < 100 or calibration_end <= train_end or calibration_end >= count:
        raise ValueError("Not enough valid observations for chronological evaluation")

    train = supervised.iloc[:train_end]
    calibration = supervised.iloc[train_end:calibration_end]
    test = supervised.iloc[calibration_end:]

    model = RandomForestRegressor(
        n_estimators=160,
        min_samples_leaf=3,
        max_features=0.9,
        random_state=31,
        n_jobs=1,
    )
    model.fit(train.loc[:, FEATURE_COLUMNS], train["target_energy_kwh"])

    calibration_predictions = model.predict(calibration.loc[:, FEATURE_COLUMNS])
    calibration_errors = (
        calibration["target_energy_kwh"].to_numpy() - calibration_predictions
    )
    residual_limit = float(np.quantile(np.abs(calibration_errors), 0.99))

    test_predictions = model.predict(test.loc[:, FEATURE_COLUMNS])
    actual = test["target_energy_kwh"].to_numpy()
    persistence = test["energy_lag_1h"].to_numpy()
    metrics = {
        "training_rows": len(train),
        "calibration_rows": len(calibration),
        "test_rows": len(test),
        "model_mae_kwh": float(mean_absolute_error(actual, test_predictions)),
        "persistence_baseline_mae_kwh": float(mean_absolute_error(actual, persistence)),
        "model_rmse_kwh": float(root_mean_squared_error(actual, test_predictions)),
        "calibration_abs_error_p99_kwh": residual_limit,
        "test_period_start": str(test["target_timestamp"].iloc[0]),
        "test_period_end": str(test["target_timestamp"].iloc[-1]),
    }
    evaluation = pd.DataFrame(
        {
            "timestamp": test["target_timestamp"].to_numpy(),
            "actual_kwh": actual,
            "forecast_kwh": test_predictions,
            "persistence_kwh": persistence,
        }
    )
    return model, metrics, residual_limit, evaluation


def latest_assessment(
    readings: pd.DataFrame,
    model: RandomForestRegressor,
    residual_limit: float,
    quality: QualityReport,
    as_of: pd.Timestamp | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the latest hour while leaving unsupported comfort checks unknown."""
    frame = readings.set_index("timestamp")
    now = pd.Timestamp(as_of) if as_of is not None else frame.index[-1]
    latest = frame.iloc[-1]
    latest_timestamp = frame.index[-1]
    age = now - latest_timestamp
    indoor_temp = (
        None if pd.isna(latest["indoor_temp_c"]) else float(latest["indoor_temp_c"])
    )
    comfort_policy_assessable = indoor_temp is not None and (
        provenance is None or provenance.get("comfort_policy_eligible", False)
    )
    comfort_breach = (
        indoor_temp > COMFORT_LIMIT_C if comfort_policy_assessable else None
    )
    comfort_limit = COMFORT_LIMIT_C if comfort_policy_assessable else None

    supervised = build_supervised_data(readings)
    current_time = latest_timestamp - pd.Timedelta(hours=1)
    history_timestamp = latest_timestamp - pd.Timedelta(hours=23)
    reasons = []
    if not quality.data_ready or latest.loc[list(REQUIRED_COLUMNS[1:])].isna().any():
        reasons.append("unresolved missing or invalid sensor values")
    if age < pd.Timedelta(0) or age > MAX_DATA_AGE:
        reasons.append("latest readings are stale or have a future timestamp")
    if (
        current_time not in supervised.index
        or history_timestamp not in frame.index
        or pd.isna(frame.loc[history_timestamp, "energy_kwh"])
    ):
        reasons.append("insufficient contiguous hourly history for a reliable assessment")

    if reasons:
        return {
            "latest_timestamp": str(latest_timestamp),
            "as_of": str(now),
            "data_age_hours": float(age.total_seconds() / 3600),
            "indoor_temp_c": indoor_temp,
            "outdoor_temp_c": (
                None
                if pd.isna(latest["outdoor_temp_c"])
                else float(latest["outdoor_temp_c"])
            ),
            "comfort_policy_assessable": comfort_policy_assessable,
            "observed_energy_kwh": (
                None if pd.isna(latest["energy_kwh"]) else float(latest["energy_kwh"])
            ),
            "expected_energy_kwh": None,
            "energy_residual_kwh": None,
            "calibrated_residual_limit_kwh": residual_limit,
            "comfort_limit_c": comfort_limit,
            "energy_anomaly": False,
            "comfort_breach": comfort_breach,
            "next_hour_forecast_kwh": None,
            "eligible_for_operator_review": False,
            "requires_escalation": False,
            "reasons": reasons,
            "provenance": provenance or {},
        }

    current_row = supervised.loc[current_time]
    expected_latest = float(
        model.predict(pd.DataFrame([current_row.loc[list(FEATURE_COLUMNS)]]))[0]
    )
    observed_latest = float(latest["energy_kwh"])
    residual = observed_latest - expected_latest

    next_timestamp = latest_timestamp + pd.Timedelta(hours=1)
    next_hour = next_timestamp.hour
    next_features = pd.DataFrame(
        [
            {
                "energy_lag_1h": observed_latest,
                "energy_lag_24h": float(frame.loc[history_timestamp, "energy_kwh"]),
                "outdoor_temp_c": float(latest["outdoor_temp_c"]),
                "next_hour_sin": float(np.sin(2 * np.pi * next_hour / 24)),
                "next_hour_cos": float(np.cos(2 * np.pi * next_hour / 24)),
                "next_weekday": int(next_timestamp.day_of_week < 5),
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    next_forecast = float(
        model.predict(next_features)[0]
    )
    if comfort_breach is True:
        reasons.append(
            f"indoor temperature {indoor_temp:.1f} C exceeds "
            f"the configured {COMFORT_LIMIT_C:.1f} C review threshold"
        )
    elif comfort_breach is None:
        reasons.append(
            "comfort is not assessed because the available temperature signal "
            "does not support the configured comfort policy"
        )
    anomaly = abs(residual) > residual_limit
    if anomaly:
        reasons.append("observed energy differs materially from the calibrated forecast")

    return {
        "latest_timestamp": str(latest_timestamp),
        "as_of": str(now),
        "data_age_hours": float(age.total_seconds() / 3600),
        "indoor_temp_c": indoor_temp,
        "outdoor_temp_c": float(latest["outdoor_temp_c"]),
        "comfort_policy_assessable": comfort_policy_assessable,
        "observed_energy_kwh": observed_latest,
        "expected_energy_kwh": expected_latest,
        "energy_residual_kwh": float(residual),
        "calibrated_residual_limit_kwh": residual_limit,
        "comfort_limit_c": comfort_limit,
        "energy_anomaly": bool(anomaly),
        "comfort_breach": comfort_breach,
        "next_hour_forecast_kwh": next_forecast,
        "eligible_for_operator_review": True,
        "requires_escalation": bool(comfort_breach),
        "reasons": reasons,
        "provenance": provenance or {},
    }


class BuildingSafetyPolicy:
    """Apply deterministic safety decisions without any model or actuator."""

    def __init__(self, assessment: dict[str, Any]) -> None:
        self._assessment = assessment
        self.state: dict[str, Any] = {
            "tool_invocations": 0,
            "max_tool_invocations": 1,
            "audit_events": [],
        }

    def _read_assessment_tool(self) -> dict[str, Any]:
        if self.state["tool_invocations"] >= self.state["max_tool_invocations"]:
            raise RuntimeError("Read-only assessment tool call limit reached")
        self.state["tool_invocations"] += 1
        return dict(self._assessment)

    def run(self) -> dict[str, Any]:
        """Read assessment once and prepare a transparent operator-facing message."""
        evidence = self._read_assessment_tool()
        if not evidence["eligible_for_operator_review"]:
            status = "blocked_data_quality_or_freshness"
            action = "Do not use this assessment; verify or restore current sensor data."
        elif evidence["requires_escalation"]:
            status = "escalate_for_human_review"
            action = (
                "Have qualified facility staff verify the indoor-temperature reading "
                "and local conditions. Do not make an automated setpoint change."
            )
        elif evidence["energy_anomaly"]:
            status = "review_recommended"
            action = (
                "Review the cited readings and operating schedule; investigate locally "
                "before deciding on any intervention."
            )
        elif evidence.get("comfort_breach") is None:
            status = "no_alert"
            action = (
                "No energy anomaly crossed the configured review threshold. "
                "Comfort could not be assessed because a compatible indoor sensor "
                "is unavailable."
            )
        else:
            status = "no_alert"
            action = "No anomaly crossed the configured review threshold."

        message = {
            "status": status,
            "action_for_operator": action,
            "evidence": evidence,
            "limitations": [
                (
                    "Historical public-data replay; not a live building assessment."
                    if evidence.get("provenance", {}).get("historical_replay")
                    else "Synthetic unit-test data; not a live building assessment."
                ),
                "Forecast and anomaly scores do not establish equipment failure.",
                "No HVAC control or work-order action is available.",
            ],
        }
        self.state["audit_events"].append(
            {"event": "assessment_prepared", "status": status}
        )
        return message

    def record_operator_decision(self, decision: str, note: str = "") -> None:
        """Record a human review choice without triggering an operational action."""
        allowed = {"accept_for_investigation", "dismiss", "needs_more_data"}
        if decision not in allowed:
            raise ValueError(f"decision must be one of {sorted(allowed)}")
        self.state["audit_events"].append(
            {
                "event": "operator_decision",
                "decision": decision,
                "note": note.strip()[:500],
            }
        )


class BuildingOperationsAgent:
    """LLM-led evidence orchestration governed by an independent safety policy."""

    def __init__(
        self,
        assessment: dict[str, Any],
        statistics: dict[str, Any],
        metrics: dict[str, Any],
        model: Any = None,
        env_file: str | None = None,
    ) -> None:
        self.policy = BuildingSafetyPolicy(assessment)
        self.statistics = statistics
        self.metrics = metrics
        self.model = model
        self.env_file = env_file
        self.state = self.policy.state

    def run(
        self,
        on_urgent_alert: Callable[[dict[str, Any]], None] | None = None,
        *,
        skip_llm: bool = False,
    ) -> dict[str, Any]:
        """Orchestrate evidence tools only after the deterministic gate allows it."""
        review = self.policy.run()
        if review["status"] == "escalate_for_human_review" and on_urgent_alert is not None:
            on_urgent_alert({
                "status": review["status"],
                "action_for_operator": review["action_for_operator"],
                "dataset_id": review["evidence"].get("provenance", {}).get("dataset_id"),
                "latest_timestamp": review["evidence"].get("latest_timestamp"),
            })
        if not review["evidence"]["eligible_for_operator_review"]:
            review["llm_orchestration"] = {
                "status": "blocked_before_model",
                "reason": "The deterministic safety gate blocked the assessment.",
            }
            return review

        if skip_llm:
            review["llm_orchestration"] = {
                "status": "skipped",
                "reason": (
                    "Policy-only mode was explicitly selected; no model was "
                    "initialized or called."
                ),
            }
            self.state["audit_events"].append(
                {"event": "llm_evidence_review_skipped", "reason": "policy_only_mode"}
            )
            return review

        from smolagents.utils import AgentError, AgentGenerationError
        from llm_review import (
            LLMConfigurationError,
            SynthesisValidationError,
            create_vocareum_model,
            orchestrate_review,
        )

        try:
            model = self.model if self.model is not None else create_vocareum_model(self.env_file)
            review["llm_orchestration"] = orchestrate_review(
                review["evidence"],
                self.statistics,
                self.metrics,
                model,
                policy_status=review["status"],
            )
        except LLMConfigurationError:
            review["llm_orchestration"] = {
                "status": "failed", "error_type": "configuration_error",
                "message": "LLM configuration failed; check the API key and environment file.",
            }
        except AgentError as exc:
            review["llm_orchestration"] = {
                "status": "failed",
                "error_type": "provider_error" if isinstance(exc, AgentGenerationError) else "agent_error",
                "message": "LLM orchestration failed; the policy result is available without a synthesis.",
            }
        except SynthesisValidationError as exc:
            review["llm_orchestration"] = {
                "status": "failed", "error_type": "invalid_synthesis",
                "message": (
                    "LLM synthesis failed evidence validation: "
                    f"{exc} The policy result is available without a synthesis."
                ),
            }
        if review["llm_orchestration"]["status"] == "failed":
            self.state["audit_events"].append(
                {"event": "llm_evidence_review_failed", "error_type": review["llm_orchestration"]["error_type"]}
            )
            return review
        self.state["audit_events"].append(
            {"event": "llm_evidence_review", "tool_calls": review["llm_orchestration"]["tool_calls"]}
        )
        return review

    def record_operator_decision(self, decision: str, note: str = "") -> None:
        """Record a human review decision without changing building controls."""
        self.policy.record_operator_decision(decision, note)


def run_demo(
    env_file: str | None = None, llm_model: Any = None,
    on_urgent_alert: Callable[[dict[str, Any]], None] | None = None,
    policy_only: bool = False,
) -> dict[str, Any]:
    """Run separate historical replays for BDG2 and UCI and report both."""
    dataset_runs = []
    for dataset in load_public_datasets():
        readings, quality = validate_and_repair(dataset.readings)
        model, metrics, residual_limit, evaluation = fit_and_evaluate(readings)
        assessment = latest_assessment(
            readings,
            model,
            residual_limit,
            quality,
            provenance=dataset.provenance,
        )
        statistics = summarize_operating_patterns(readings)
        agent = BuildingOperationsAgent(
            assessment, statistics, metrics, llm_model, env_file
        )
        recommendation = agent.run(
            on_urgent_alert=on_urgent_alert, skip_llm=policy_only
        )

        latest_timestamp = pd.Timestamp(readings["timestamp"].iloc[-1])
        stale_assessment = latest_assessment(
            readings,
            model,
            residual_limit,
            quality,
            as_of=latest_timestamp + pd.Timedelta(hours=3),
            provenance=dataset.provenance,
        )
        stale_result = BuildingOperationsAgent(
            stale_assessment, statistics, metrics, llm_model, env_file
        ).run(skip_llm=policy_only)
        dataset_runs.append(
            {
                "dataset_id": dataset.dataset_id,
                "dataset_name": dataset.display_name,
                "source": dataset.provenance,
                "replay_period": {
                    "start": str(readings["timestamp"].iloc[0]),
                    "end": str(latest_timestamp),
                    "rows": len(readings),
                },
                "quality": asdict(quality),
                "statistical_context": statistics,
                "forecast_evaluation": metrics,
                "latest_operator_review": recommendation,
                "stale_replay": {
                    "status": stale_result["status"],
                    "action_for_operator": stale_result["action_for_operator"],
                },
                "evaluation_rows_preview": evaluation.tail(3).to_dict(orient="records"),
            }
        )
    return {
        "data_source": (
            "historical public-data replays: Building Data Genome Project 2 "
            "and UCI Appliances Energy Prediction"
        ),
        "dataset_runs": dataset_runs,
    }


def publish_urgent_alert(alert: dict[str, Any]) -> None:
    """Immediately publish a policy alert independently of LLM completion."""
    print(json.dumps({"event": "urgent_policy_alert", **alert}), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        help="Optional path to save the JSON run report.",
    )
    parser.add_argument(
        "--env-file",
        help="Optional path to a local dotenv file containing OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--policy-only",
        action="store_true",
        help="Run deterministic policy only; skip model initialization and synthesis.",
    )
    args = parser.parse_args()
    result = run_demo(
        env_file=args.env_file,
        on_urgent_alert=publish_urgent_alert,
        policy_only=args.policy_only,
    )
    rendered = json.dumps(result, indent=2, default=str)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as output_file:
            output_file.write(rendered + "\n")
    if any(
        run["latest_operator_review"]["llm_orchestration"]["status"] == "failed"
        for run in result["dataset_runs"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
