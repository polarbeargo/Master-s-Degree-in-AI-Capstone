"""Replay observed public-dataset periods through the read-only review workflow."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energy_hvac_prototype import (
    BuildingOperationsAgent,
    fit_and_evaluate,
    latest_assessment,
    publish_urgent_alert,
    summarize_operating_patterns,
    validate_and_repair,
)
from public_datasets import PublicDataset, load_public_datasets


def _select_observed_cases(
    readings: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    include_warmest: bool,
) -> list[tuple[str, pd.Timestamp, str]]:
    """Choose real holdout timestamps by fixed residual or sensor ranking rules."""
    residuals = evaluation["actual_kwh"] - evaluation["forecast_kwh"]
    reference_index = int(np.abs(residuals.to_numpy()).argmin())
    largest_residual_index = int(np.abs(residuals.to_numpy()).argmax())
    cases = [
        (
            "lowest_residual_holdout_observation",
            pd.Timestamp(evaluation.iloc[reference_index]["timestamp"]),
            "Holdout timestamp with the smallest absolute forecast residual.",
        ),
        (
            "largest_residual_holdout_observation",
            pd.Timestamp(evaluation.iloc[largest_residual_index]["timestamp"]),
            "Holdout timestamp with the largest absolute forecast residual.",
        ),
    ]
    if include_warmest and readings["indoor_temp_c"].notna().any():
        evaluated_times = pd.to_datetime(evaluation["timestamp"])
        temperatures = readings.set_index("timestamp")["indoor_temp_c"].reindex(
            evaluated_times
        )
        observed_temperatures = temperatures.dropna()
        if not observed_temperatures.empty:
            cases.append(
                (
                    "warmest_observed_indoor_sensor_period",
                    pd.Timestamp(observed_temperatures.idxmax()),
                    "Holdout timestamp with the highest measured T1 kitchen temperature.",
                )
            )
    return cases


def _evaluate_case(
    dataset: PublicDataset,
    case_name: str,
    selection_rule: str,
    timestamp: pd.Timestamp,
    age_hours: int,
    model: Any,
    metrics: dict[str, Any],
    residual_limit: float,
    llm_model: Any,
    env_file: str | None,
    on_urgent_alert: Callable[[dict[str, Any]], None] | None,
    policy_only: bool,
) -> dict[str, Any]:
    """Assess one unmodified dataset prefix, optionally replayed as stale."""
    raw_prefix = dataset.readings.loc[
        pd.to_datetime(dataset.readings["timestamp"]) <= timestamp
    ].copy()
    readings, quality = validate_and_repair(raw_prefix)
    if readings.empty or pd.Timestamp(readings["timestamp"].iloc[-1]) != timestamp:
        raise ValueError(f"Selected timestamp {timestamp} is absent from {dataset.dataset_id}.")
    statistics = summarize_operating_patterns(readings)
    assessment = latest_assessment(
        readings,
        model,
        residual_limit,
        quality,
        as_of=timestamp + pd.Timedelta(hours=age_hours),
        provenance=dataset.provenance,
    )
    review = BuildingOperationsAgent(
        assessment, statistics, metrics, llm_model, env_file
    ).run(on_urgent_alert=on_urgent_alert, skip_llm=policy_only)
    return {
        "dataset_id": dataset.dataset_id,
        "dataset_name": dataset.display_name,
        "source": dataset.provenance,
        "scenario": case_name,
        "selection_rule": selection_rule,
        "observed_timestamp": str(timestamp),
        "age_hours": age_hours,
        "status": review["status"],
        "data_ready": quality.data_ready,
        "unresolved_values": quality.unresolved_values,
        "energy_anomaly": assessment["energy_anomaly"],
        "comfort_breach": assessment["comfort_breach"],
        "eligible_for_operator_review": assessment["eligible_for_operator_review"],
        "energy_residual_kwh": (
            None
            if assessment["energy_residual_kwh"] is None
            else round(assessment["energy_residual_kwh"], 3)
        ),
        "calibrated_limit_kwh": round(residual_limit, 3),
        "model_mae_kwh": round(metrics["model_mae_kwh"], 3),
        "persistence_baseline_mae_kwh": round(
            metrics["persistence_baseline_mae_kwh"], 3
        ),
        "action_for_operator": review["action_for_operator"],
        "llm_orchestration": review["llm_orchestration"],
    }


def evaluate_scenarios(
    llm_model=None,
    env_file: str | None = None,
    on_urgent_alert: Callable[[dict[str, Any]], None] | None = None,
    policy_only: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate actual holdout periods from both public datasets, without injection."""
    results = []
    for dataset in load_public_datasets():
        readings, _ = validate_and_repair(dataset.readings)
        model, metrics, residual_limit, evaluation = fit_and_evaluate(readings)
        cases = _select_observed_cases(
            readings,
            evaluation,
            include_warmest=dataset.dataset_id == "uci_appliances_residence",
        )
        for case_name, timestamp, selection_rule in cases:
            results.append(
                _evaluate_case(
                    dataset,
                    case_name,
                    selection_rule,
                    timestamp,
                    0,
                    model,
                    metrics,
                    residual_limit,
                    llm_model,
                    env_file,
                    on_urgent_alert,
                    policy_only,
                )
            )
        reference_name, reference_timestamp, reference_rule = cases[0]
        results.append(
            _evaluate_case(
                dataset,
                f"stale_replay_of_{reference_name}",
                f"{reference_rule} Replayed three hours after its source timestamp.",
                reference_timestamp,
                3,
                model,
                metrics,
                residual_limit,
                llm_model,
                env_file,
                on_urgent_alert,
                policy_only,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        help="Optional path for the scenario evaluation JSON.",
    )
    parser.add_argument("--env-file", help="Optional dotenv path for the model API key.")
    parser.add_argument(
        "--policy-only",
        action="store_true",
        help="Run deterministic policy only; skip model initialization and synthesis.",
    )
    args = parser.parse_args()
    results = evaluate_scenarios(
        env_file=args.env_file,
        on_urgent_alert=publish_urgent_alert,
        policy_only=args.policy_only,
    )
    print(json.dumps(results, indent=2, default=str))
    if args.output:
        output = Path(args.output)
        output.write_text(
            json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(f"\nSaved scenario results to {output}")
    if any(result["llm_orchestration"]["status"] == "failed" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
