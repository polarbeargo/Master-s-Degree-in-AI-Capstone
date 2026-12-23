"""Bounded LLM orchestration of source-grounded building-energy evidence."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from smolagents import OpenAIServerModel, Tool, ToolCallingAgent
from smolagents.models import Model
from smolagents.monitoring import LogLevel

OPENAI_API_BASE = "https://openai.vocareum.com/v1"
OPENAI_MODEL = "gpt-4o-mini"


class LLMConfigurationError(RuntimeError):
    """The provider cannot be configured."""


class SynthesisValidationError(ValueError):
    """The agent response cannot be grounded in its tool evidence."""


class EvidenceSelectionError(SynthesisValidationError):
    """The evidence selection has an invalid shape, count, or duplicates."""


def create_vocareum_model(env_file: str | None = None) -> OpenAIServerModel:
    """Configure the OpenAI-compatible client from an explicit dotenv path or environment."""
    if env_file is not None:
        path = Path(env_file).expanduser()
        if not path.is_file():
            raise LLMConfigurationError(f"Environment file does not exist: {path}")
        load_dotenv(dotenv_path=path, override=False)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMConfigurationError(
            "Set OPENAI_API_KEY in the environment or supply --env-file "
            "with a Vocareum-compatible credential."
        )
    client = OpenAI(base_url=OPENAI_API_BASE, api_key=api_key, timeout=30.0)
    return OpenAIServerModel(model_id=OPENAI_MODEL, client=client)


class EvidenceTool(Tool):
    """Provide one bounded read-only view of an evidence source."""

    inputs = {}
    output_type = "string"

    def __init__(
        self, name: str, description: str, data: dict[str, Any], calls: list[str]
    ) -> None:
        self.name = name
        self.description = description
        self.data = data
        self.calls = calls
        super().__init__()

    def forward(self) -> str:
        """Return evidence once; reject repeated reads."""
        if self.name in self.calls:
            raise RuntimeError(f"{self.name} may be called only once.")
        result = json.dumps(self.data, allow_nan=False)
        self.calls.append(self.name)
        return result


MISSING_CONTEXT = {
    "equipment_status": "No equipment-level status telemetry is included.",
    "maintenance_history": "No maintenance or repair records are included.",
    "measured_occupancy": "No measured occupancy signal is included.",
    "operator_observations": "No facility staff inspection notes are included.",
    "indoor_temperature_sensor": (
        "No compatible indoor-temperature sensor reading is available."
    ),
    "comfort_policy_compatibility": (
        "The available temperature sensor and threshold are not validated for a "
        "comfort-safety decision."
    ),
}


def _signal_relation(assessment: dict[str, Any]) -> str:
    comfort = assessment.get("comfort_breach") is True
    energy = assessment.get("energy_anomaly") is True
    if comfort and energy:
        return "comfort_and_energy"
    if comfort:
        return "comfort_only"
    if energy:
        return "energy_only"
    return "neither"


def _evidence_catalog(
    assessment: dict[str, Any],
    statistics: dict[str, Any],
    metrics: dict[str, Any],
    policy_status: str,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    provenance = assessment.get("provenance", {})
    energy_source = provenance.get("energy_file", "assessment.observed_energy_kwh")
    temperature_source = (
        provenance.get("temperature_file")
        or provenance.get("temperature_sensor")
        or provenance.get("energy_file")
        or "assessment.indoor_temp_c"
    )
    weather_source = provenance.get("weather_file", "assessment.outdoor_temp_c")
    candidates = [
        ("policy_status", policy_status, "policy.status", None),
        ("indoor_temperature_c", assessment.get("indoor_temp_c"), temperature_source, "C"),
        ("comfort_limit_c", assessment.get("comfort_limit_c"), "assessment.comfort_limit_c", "C"),
        ("comfort_breach", assessment.get("comfort_breach"), "assessment.comfort_breach", None),
        ("observed_energy_kwh", assessment.get("observed_energy_kwh"), energy_source, "kWh"),
        ("expected_energy_kwh", assessment.get("expected_energy_kwh"), "forecast.model", "kWh"),
        ("energy_residual_kwh", assessment.get("energy_residual_kwh"), "assessment.energy_residual_kwh", "kWh"),
        ("energy_residual_limit_kwh", assessment.get("calibrated_residual_limit_kwh"), "assessment.calibrated_residual_limit_kwh", "kWh"),
        ("energy_anomaly", assessment.get("energy_anomaly"), "assessment.energy_anomaly", None),
        ("data_age_hours", assessment.get("data_age_hours"), "assessment.data_age_hours", "hours"),
        ("energy_mean_kwh", statistics.get("energy_mean_kwh"), "statistics.energy_mean_kwh", "kWh"),
        ("energy_median_kwh", statistics.get("energy_median_kwh"), "statistics.energy_median_kwh", "kWh"),
        ("energy_std_kwh", statistics.get("energy_std_kwh"), "statistics.energy_std_kwh", "kWh"),
        ("weather_correlation", statistics.get("energy_weather_correlation"), "statistics.energy_weather_correlation", None),
        ("occupancy_correlation", statistics.get("energy_occupancy_correlation"), "statistics.energy_occupancy_correlation", None),
        ("model_mae_kwh", metrics.get("model_mae_kwh"), "metrics.model_mae_kwh", "kWh"),
        ("model_rmse_kwh", metrics.get("model_rmse_kwh"), "metrics.model_rmse_kwh", "kWh"),
        ("persistence_mae_kwh", metrics.get("persistence_baseline_mae_kwh"), "metrics.persistence_baseline_mae_kwh", "kWh"),
    ]
    provenance_ids = (
        ("dataset_name", "dataset_name"),
        ("dataset_source_url", "source_url"),
        ("energy_source_file", "energy_file"),
        ("weather_source_file", "weather_file"),
        ("temperature_source_file", "temperature_file"),
        ("temperature_sensor_description", "temperature_sensor"),
    )
    candidates.extend(
        (evidence_id, provenance[key], f"provenance.{key}", None)
        for evidence_id, key in provenance_ids
        if key in provenance
    )
    if "outdoor_temp_c" in assessment:
        candidates.append(
            ("outdoor_temperature_c", assessment["outdoor_temp_c"], weather_source, "C")
        )
    for evidence_id, key in (
        ("latest_timestamp", "latest_timestamp"),
        ("comfort_policy_assessable", "comfort_policy_assessable"),
    ):
        if key in assessment:
            candidates.append(
                (evidence_id, assessment[key], f"assessment.{key}", None)
            )
    catalog: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for evidence_id, value, source, unit in candidates:
        if value is None or (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not math.isfinite(value)
        ):
            missing.append(evidence_id)
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        catalog[evidence_id] = {
            "id": evidence_id,
            "value": value,
            "unit": unit,
            "source": source,
        }
    return catalog, missing


def _required_evidence_ids(
    catalog: dict[str, dict[str, Any]]
) -> list[str]:
    required = [
        "policy_status",
        "comfort_breach",
        "energy_anomaly",
        "data_age_hours",
        "indoor_temperature_c",
        "comfort_limit_c",
        "observed_energy_kwh",
        "expected_energy_kwh",
        "energy_residual_kwh",
        "energy_residual_limit_kwh",
    ]
    if "dataset_name" in catalog:
        required.extend(
            ["dataset_name", "energy_source_file", "outdoor_temperature_c"]
        )
    return [evidence_id for evidence_id in required if evidence_id in catalog]


def _canonicalize_evidence_ids(
    findings: list[str], catalog: dict[str, dict[str, Any]]
) -> list[str]:
    """Reduce an exact ID-and-value label to its catalog ID, if present."""
    normalized = []
    for finding in findings:
        if finding not in catalog:
            finding = next(
                (
                    evidence_id
                    for evidence_id, fact in catalog.items()
                    if finding == f"{evidence_id}:{fact['value']}"
                ),
                finding,
            )
        normalized.append(finding)
    return normalized


def _validate_agent_answer(
    answer: Any, catalog: dict[str, dict[str, Any]]
) -> tuple[str, list[str], list[str]]:
    if not isinstance(answer, str):
        raise SynthesisValidationError("LLM response must be a JSON string.")
    try:
        result = json.loads(answer)
    except json.JSONDecodeError as exc:
        raise SynthesisValidationError("LLM response is not valid JSON.") from exc
    if not isinstance(result, dict) or set(result) != {
        "alert_relation", "evidence_ids", "missing_context_ids"
    }:
        raise SynthesisValidationError(
            "LLM response must contain alert_relation, evidence_ids, and missing_context_ids."
        )
    agent_relation = result["alert_relation"]
    if not isinstance(agent_relation, str) or agent_relation not in {
        "comfort_only", "energy_only", "comfort_and_energy", "neither"
    }:
        raise SynthesisValidationError("LLM alert relation is not a supported signal category.")
    findings = result["evidence_ids"]
    if not isinstance(findings, list):
        raise EvidenceSelectionError("evidence_ids must be an array of strings.")
    if not all(isinstance(item, str) for item in findings):
        raise EvidenceSelectionError("Every evidence ID must be a string.")
    if not 4 <= len(findings) <= 10:
        raise EvidenceSelectionError(
            f"Select four to ten distinct evidence IDs; received {len(findings)}."
        )
    findings = _canonicalize_evidence_ids(findings, catalog)
    if len(set(findings)) != len(findings):
        raise EvidenceSelectionError("Evidence IDs must be distinct.")
    unknown_ids = set(findings) - set(catalog)
    if unknown_ids:
        raise SynthesisValidationError(
            f"Selected evidence is unavailable or unsupported: {sorted(unknown_ids)}"
        )
    missing_ids = result["missing_context_ids"]
    if (
        not isinstance(missing_ids, list)
        or not 1 <= len(missing_ids) <= 4
        or not all(isinstance(item, str) for item in missing_ids)
        or len(set(missing_ids)) != len(missing_ids)
        or set(missing_ids) - set(MISSING_CONTEXT)
    ):
        raise SynthesisValidationError(
            "Select one to four distinct IDs from the unavailable context list."
        )
    return agent_relation, findings, missing_ids


def _recommended_missing_context(
    relation: str, assessment: dict[str, Any]
) -> list[str]:
    if relation == "comfort_only":
        recommended = [
            "equipment_status", "measured_occupancy", "operator_observations"
        ]
    elif relation == "energy_only":
        recommended = [
            "equipment_status", "maintenance_history", "operator_observations"
        ]
    elif relation == "comfort_and_energy":
        recommended = [
            "equipment_status", "maintenance_history", "measured_occupancy",
            "operator_observations",
        ]
    else:
        recommended = ["equipment_status", "maintenance_history"]

    comfort_assessable = assessment.get(
        "comfort_policy_assessable",
        assessment.get("comfort_breach") is not None,
    )
    if not comfort_assessable:
        context_id = (
            "indoor_temperature_sensor"
            if assessment.get("indoor_temp_c") is None
            else "comfort_policy_compatibility"
        )
        recommended.append(context_id)
    return recommended


def _value(catalog: dict[str, dict[str, Any]], evidence_id: str, precision: int = 1) -> str:
    fact = catalog.get(evidence_id)
    if fact is None:
        return "unavailable"
    value = fact["value"]
    if isinstance(value, float):
        return f'{value:.{precision}f} {fact["unit"] or ""}'.strip()
    return str(value)


def _deterministic_explanation(
    relation: str, catalog: dict[str, dict[str, Any]]
) -> tuple[str, list[str], str]:
    temperature = _value(catalog, "indoor_temperature_c")
    comfort_limit = _value(catalog, "comfort_limit_c")
    observed_energy = _value(catalog, "observed_energy_kwh", 2)
    expected_energy = _value(catalog, "expected_energy_kwh", 2)
    residual = _value(catalog, "energy_residual_kwh", 2)
    residual_limit = _value(catalog, "energy_residual_limit_kwh", 2)
    if "comfort_breach" not in catalog:
        energy_state = (
            "flagged"
            if catalog.get("energy_anomaly", {}).get("value") is True
            else "not flagged"
        )
        sensor_note = (
            "No compatible indoor-temperature reading is available."
            if catalog.get("indoor_temperature_c", {}).get("value") is None
            else (
                f"The available indoor-temperature reading ({temperature}) is "
                "context only; its sensor and threshold are not validated for a "
                "comfort-safety decision."
            )
        )
        return (
            f"{sensor_note} The energy indicator is {energy_state}: observed "
            f"energy was {observed_energy} versus expected {expected_energy}, "
            f"with residual {residual} against the calibrated limit {residual_limit}.",
            [
                evidence_id
                for evidence_id in (
                    "indoor_temperature_c", "outdoor_temperature_c",
                    "observed_energy_kwh", "expected_energy_kwh",
                    "energy_residual_kwh", "energy_residual_limit_kwh",
                    "energy_anomaly",
                )
                if evidence_id in catalog
            ],
            "Comfort status is unavailable or not policy-validated; no agreement "
            "or conflict with the energy indicator can be concluded.",
        )
    if relation == "comfort_only":
        text = (
            f"Comfort is flagged because indoor temperature ({temperature}) exceeds "
            f"the review threshold ({comfort_limit}); energy was {observed_energy} "
            f"versus an expected {expected_energy}, with residual magnitude "
            f"({residual}) below its calibrated limit ({residual_limit})."
        )
        return text, ["indoor_temperature_c", "comfort_limit_c", "comfort_breach",
                      "observed_energy_kwh", "expected_energy_kwh",
                      "energy_residual_kwh", "energy_residual_limit_kwh",
                      "energy_anomaly"], (
            "The comfort and energy indicators are discordant; they measure different conditions, "
            "so this is not by itself evidence that either reading is wrong."
        )
    if relation == "energy_only":
        text = (
            f"Energy is flagged: observed energy was {observed_energy} versus an "
            f"expected {expected_energy}, and residual magnitude ({residual}) exceeds "
            f"its calibrated limit ({residual_limit}); indoor temperature ({temperature}) "
            f"does not exceed the comfort threshold ({comfort_limit})."
        )
        return text, ["energy_residual_kwh", "energy_residual_limit_kwh", "energy_anomaly",
                      "observed_energy_kwh", "expected_energy_kwh",
                      "indoor_temperature_c", "comfort_limit_c", "comfort_breach"], (
            "The energy and comfort indicators are discordant; they measure different conditions, "
            "so this is not by itself evidence that either reading is wrong."
        )
    if relation == "comfort_and_energy":
        return (
            f"Both review indicators are flagged: indoor temperature is {temperature} "
            f"against {comfort_limit}; observed energy is {observed_energy} versus "
            f"expected {expected_energy}, with residual magnitude {residual} against "
            f"a calibrated limit of {residual_limit}.",
            ["indoor_temperature_c", "comfort_limit_c", "comfort_breach",
             "observed_energy_kwh", "expected_energy_kwh", "energy_residual_kwh",
             "energy_residual_limit_kwh", "energy_anomaly"],
            "No disagreement between the two threshold indicators was detected.",
        )
    return (
        f"Neither threshold is flagged: indoor temperature is {temperature} against "
        f"{comfort_limit}; observed energy is {observed_energy} versus expected "
        f"{expected_energy}, and residual magnitude is {residual} against a "
        f"calibrated limit of {residual_limit}.",
        ["indoor_temperature_c", "comfort_limit_c", "comfort_breach",
         "observed_energy_kwh", "expected_energy_kwh", "energy_residual_kwh",
         "energy_residual_limit_kwh", "energy_anomaly"],
        "No disagreement between the two threshold indicators was detected.",
    )


def _evaluation(
    selected_ids: list[str],
    missing_ids: list[str],
    required_ids: list[str],
    recommended_missing: list[str],
    relation_matches: bool,
    catalog: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    selected_relevant = set(selected_ids) & set(required_ids)
    evidence_precision = len(selected_relevant) / len(selected_ids)
    evidence_recall = len(selected_relevant) / len(required_ids) if required_ids else 1.0
    evidence_f1 = (
        2 * evidence_precision * evidence_recall / (evidence_precision + evidence_recall)
        if evidence_precision + evidence_recall
        else 0.0
    )
    missing_relevant = set(missing_ids) & set(recommended_missing)
    missing_precision = len(missing_relevant) / len(missing_ids)
    missing_recall = (
        len(missing_relevant) / len(recommended_missing)
        if recommended_missing
        else 1.0
    )
    citation_integrity = sum(
        evidence_id in catalog and bool(catalog[evidence_id].get("source"))
        for evidence_id in selected_ids
    ) / len(selected_ids)
    accuracy = (float(relation_matches) + citation_integrity + missing_precision) / 3
    usefulness = 0.8 * evidence_f1 + 0.2 * missing_recall
    return {
        "accuracy": {
            "score": round(accuracy, 3),
            "relation_matches_policy_signals": relation_matches,
            "citation_integrity": round(citation_integrity, 3),
            "missing_context_precision": round(missing_precision, 3),
        },
        "usefulness": {
            "score": round(usefulness, 3),
            "relevant_evidence_precision": round(evidence_precision, 3),
            "relevant_evidence_recall": round(evidence_recall, 3),
            "relevant_evidence_f1": round(evidence_f1, 3),
            "recommended_missing_context_recall": round(missing_recall, 3),
        },
        "evaluation_note": (
            "Deterministic structural proxies against a rule-based reference; "
            "not a human-operator study or a measure of field performance."
        ),
    }


def orchestrate_review(
    assessment: dict[str, Any],
    statistics: dict[str, Any],
    metrics: dict[str, Any],
    model: Model,
    *,
    policy_status: str,
) -> dict[str, Any]:
    """Build and score a source-grounded evidence packet without changing policy."""
    if not assessment["eligible_for_operator_review"]:
        raise ValueError("Blocked assessments must not be sent to the LLM.")
    relation = _signal_relation(assessment)
    catalog, missing_data = _evidence_catalog(
        assessment, statistics, metrics, policy_status
    )
    reference_ids = _required_evidence_ids(catalog)
    recommended_missing = _recommended_missing_context(relation, assessment)
    explanation, explanation_ids, disagreement = _deterministic_explanation(
        relation, catalog
    )
    calls: list[str] = []
    assessment_tool_data = {
        "assessment": assessment,
        "policy_status": policy_status,
        "unavailable_context": MISSING_CONTEXT,
    }
    tools = [
        EvidenceTool(
            "read_assessment",
            "Read the current assessment, deterministic policy status, and unavailable operational context.",
            assessment_tool_data,
            calls,
        ),
        EvidenceTool(
            "read_statistics",
            "Read descriptive statistics computed from the current source dataset.",
            statistics,
            calls,
        ),
        EvidenceTool(
            "read_forecast_metrics",
            "Read forecast and persistence-baseline evaluation metrics.",
            metrics,
            calls,
        ),
    ]
    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        instructions=(
            "You are a cautious building-operations evidence reviewer. Read each "
            "of read_assessment, read_statistics, and read_forecast_metrics exactly "
            "once. Then call final_answer with a JSON string containing exactly "
            'three keys: "alert_relation", "evidence_ids", and "missing_context_ids". '
            f'alert_relation should be "{relation}", as derived from the two '
            "policy signal flags. evidence_ids must contain 4 to 10 distinct IDs "
            "that actually appeared in the read-only evidence, prioritizing facts "
            "that explain this alert, include source attribution, and compare "
            "comfort with energy only when comfort is policy-assessable. "
            f"The valid evidence IDs are exactly {json.dumps(sorted(catalog))}; "
            "return IDs only, without appending values or labels. "
            "missing_context_ids must contain 1 to 4 distinct IDs from the "
            "unavailable_context list in read_assessment. Do not invent values, "
            "sources, site observations, diagnoses, or causes. Never recommend "
            "a control action or override the independent safety policy."
        ),
        max_steps=5,
        max_tool_threads=1,
        verbosity_level=LogLevel.OFF,
    )
    prompt = (
        "Review the alert using all read-only evidence sources. Return only the "
        "required JSON evidence selection."
    )
    for attempt in range(2):
        calls.clear()
        answer = agent.run(prompt)
        if len(calls) != 3 or set(calls) != {
            "read_assessment", "read_statistics", "read_forecast_metrics"
        }:
            raise SynthesisValidationError(
                "The LLM agent must read each evidence source exactly once."
            )
        try:
            agent_relation, findings, missing_ids = _validate_agent_answer(answer, catalog)
            break
        except EvidenceSelectionError as exc:
            if attempt == 1:
                raise EvidenceSelectionError(
                    f"Evidence selection remained invalid after one retry: {exc}"
                ) from exc
            prompt = (
                f"The previous evidence selection was invalid: {exc} "
                "Read each evidence source once again and return a corrected "
                "JSON selection with four to ten distinct, available evidence IDs."
            )
    explanation_sources = [
        catalog[evidence_id]
        for evidence_id in explanation_ids
        if evidence_id in catalog
    ]
    missing_evidence = [
        {"id": evidence_id, "description": MISSING_CONTEXT[evidence_id]}
        for evidence_id in missing_ids
    ]
    missing_evidence.extend(
        {"id": evidence_id, "description": "Required assessment value was unavailable."}
        for evidence_id in missing_data
    )
    evaluation = _evaluation(
        findings,
        missing_ids,
        reference_ids,
        recommended_missing,
        agent_relation == relation,
        catalog,
    )
    relation_warning = (
        None
        if agent_relation == relation
        else (
            f"The agent selected {agent_relation}, but the deterministic signals "
            f"indicate {relation}; the deterministic relation remains authoritative."
        )
    )
    return {
        "status": "completed",
        "alert_relation": relation,
        "agent_alert_relation": agent_relation,
        "agent_relation_warning": relation_warning,
        "explanation": explanation,
        "signal_disagreement": disagreement,
        "tool_calls": calls,
        "selection_retry_count": attempt,
        "evidence_packet": {
            "alert_explanation": {
                "text": explanation,
                "sources": explanation_sources,
            },
            "agent_selected_evidence": [catalog[evidence_id] for evidence_id in findings],
            "missing_evidence": missing_evidence,
            "deterministic_reference": {
                "policy_status": policy_status,
                "alert_relation": relation,
                "required_evidence_ids": reference_ids,
                "recommended_missing_context_ids": recommended_missing,
            },
            "evaluation": evaluation,
        },
    }
