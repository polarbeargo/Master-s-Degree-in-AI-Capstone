"""Offline tests of the core LLM-led building operations workflow."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import httpx2
from openai import OpenAI
from smolagents import OpenAIServerModel

import energy_hvac_prototype
from energy_hvac_prototype import BuildingOperationsAgent
from evaluate_scenarios import evaluate_scenarios
from llm_review import create_vocareum_model, orchestrate_review


ALL_TOOLS = ("read_assessment", "read_statistics", "read_forecast_metrics")
EVIDENCE_BY_RELATION = {
    "comfort_only": [
        "policy_status", "comfort_breach", "energy_anomaly", "data_age_hours",
        "indoor_temperature_c", "comfort_limit_c", "observed_energy_kwh",
        "expected_energy_kwh", "energy_residual_kwh", "energy_residual_limit_kwh",
    ],
    "energy_only": [
        "policy_status", "comfort_breach", "energy_anomaly", "data_age_hours",
        "indoor_temperature_c", "comfort_limit_c", "observed_energy_kwh",
        "expected_energy_kwh", "energy_residual_kwh", "energy_residual_limit_kwh",
    ],
    "comfort_and_energy": [
        "policy_status", "comfort_breach", "energy_anomaly", "data_age_hours",
        "indoor_temperature_c", "comfort_limit_c", "observed_energy_kwh",
        "expected_energy_kwh", "energy_residual_kwh", "energy_residual_limit_kwh",
    ],
    "neither": [
        "policy_status", "comfort_breach", "energy_anomaly", "data_age_hours",
        "indoor_temperature_c", "comfort_limit_c", "observed_energy_kwh",
        "expected_energy_kwh", "energy_residual_kwh", "energy_residual_limit_kwh",
    ],
}
MISSING_BY_RELATION = {
    "comfort_only": ["equipment_status", "measured_occupancy", "operator_observations"],
    "energy_only": ["equipment_status", "maintenance_history", "operator_observations"],
    "comfort_and_energy": [
        "equipment_status", "maintenance_history", "measured_occupancy",
        "operator_observations",
    ],
    "neither": ["equipment_status", "maintenance_history"],
}
PUBLIC_EVIDENCE_IDS = [
    "policy_status",
    "energy_anomaly",
    "data_age_hours",
    "observed_energy_kwh",
    "expected_energy_kwh",
    "energy_residual_kwh",
    "energy_residual_limit_kwh",
    "dataset_name",
    "energy_source_file",
    "outdoor_temperature_c",
]
PUBLIC_MISSING_CONTEXT_IDS = [
    "equipment_status",
    "maintenance_history",
    "operator_observations",
    "comfort_policy_compatibility",
]


def packet_for(relation="comfort_only"):
    """Create a valid structured model response for one signal combination."""
    return {
        "alert_relation": relation,
        "evidence_ids": list(EVIDENCE_BY_RELATION[relation]),
        "missing_context_ids": list(MISSING_BY_RELATION[relation]),
    }


def mocked_model(
    relation="comfort_only", tools=ALL_TOOLS, *, repeat=False,
    relation_sequence=None, raw_answer=None, evidence_ids=None,
    missing_context_ids=None, raw_answers=None,
):
    """Run the real smolagents/OpenAI client against local mock responses."""
    requests_seen = []

    def respond(request):
        payload = json.loads(request.content)
        index = len(requests_seen)
        run_index, step = divmod(index, len(tools) + 1) if repeat else (0, index)
        name = tools[step] if step < len(tools) else "final_answer"
        selected_relation = (
            relation_sequence[run_index]
            if relation_sequence is not None
            else relation
        )
        answer = (
            raw_answers[run_index]
            if raw_answers is not None
            else raw_answer if raw_answer is not None
            else json.dumps({
                "alert_relation": selected_relation,
                "evidence_ids": (
                    evidence_ids
                    if evidence_ids is not None
                    else EVIDENCE_BY_RELATION[selected_relation]
                ),
                "missing_context_ids": (
                    missing_context_ids
                    if missing_context_ids is not None
                    else MISSING_BY_RELATION[selected_relation]
                ),
            })
        )
        requests_seen.append(payload)
        arguments = {"answer": answer} if name == "final_answer" else {}
        return httpx2.Response(200, json={
            "id": "test-completion",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{
                        "id": f"call-{index}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    client = OpenAI(
        base_url="https://example.invalid/v1",
        api_key="offline-test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )
    return OpenAIServerModel(model_id="gpt-4o-mini", client=client), requests_seen


class LLMReviewTests(unittest.TestCase):
    def setUp(self):
        self.assessment = {
            "eligible_for_operator_review": True,
            "requires_escalation": True,
            "comfort_breach": True,
            "energy_anomaly": False,
            "indoor_temp_c": 29.1,
            "comfort_limit_c": 27.5,
            "observed_energy_kwh": 40.0,
            "expected_energy_kwh": 36.0,
            "energy_residual_kwh": 4.0,
            "calibrated_residual_limit_kwh": 5.0,
            "data_age_hours": 0.0,
        }
        self.statistics = {
            "energy_mean_kwh": 30.0,
            "energy_median_kwh": 28.0,
            "energy_std_kwh": 4.0,
            "energy_weather_correlation": 0.6,
            "energy_occupancy_correlation": 0.4,
        }
        self.metrics = {
            "model_mae_kwh": 2.0,
            "model_rmse_kwh": 2.5,
            "persistence_baseline_mae_kwh": 3.0,
        }

    def run_review(self, model):
        return BuildingOperationsAgent(
            self.assessment, self.statistics, self.metrics, model
        ).run()

    def test_agent_builds_sourced_packet_without_changing_policy(self):
        model, requests_seen = mocked_model()
        review = self.run_review(model)
        orchestration = review["llm_orchestration"]
        self.assertEqual(review["status"], "escalate_for_human_review")
        self.assertIn("Do not make an automated setpoint change", review["action_for_operator"])
        self.assertEqual(orchestration["alert_relation"], "comfort_only")
        self.assertEqual(
            orchestration["tool_calls"],
            ["read_assessment", "read_statistics", "read_forecast_metrics"],
        )
        self.assertEqual(len(requests_seen), 4)
        packet = orchestration["evidence_packet"]
        explanation = packet["alert_explanation"]
        self.assertIn("29.1 C", explanation["text"])
        self.assertIn("27.5 C", explanation["text"])
        self.assertIn("4.00 kWh", explanation["text"])
        self.assertIn("5.00 kWh", explanation["text"])
        self.assertTrue(all(fact["source"] for fact in explanation["sources"]))
        self.assertIn("different conditions", orchestration["signal_disagreement"])
        self.assertEqual(packet["evaluation"]["accuracy"]["score"], 1.0)
        self.assertEqual(packet["evaluation"]["usefulness"]["score"], 1.0)
        self.assertIn(
            "not a human-operator study",
            packet["evaluation"]["evaluation_note"],
        )

    def test_agent_identifies_missing_context_and_compares_to_reference(self):
        model, _ = mocked_model()
        packet = self.run_review(model)["llm_orchestration"]["evidence_packet"]
        missing_ids = [item["id"] for item in packet["missing_evidence"]]
        self.assertEqual(
            missing_ids,
            ["equipment_status", "measured_occupancy", "operator_observations"],
        )
        self.assertEqual(
            packet["deterministic_reference"]["recommended_missing_context_ids"],
            missing_ids,
        )

    def test_agent_may_read_sources_in_any_order(self):
        model, _ = mocked_model(
            tools=("read_statistics", "read_assessment", "read_forecast_metrics")
        )
        result = orchestrate_review(
            self.assessment,
            self.statistics,
            self.metrics,
            model,
            policy_status="escalate_for_human_review",
        )
        self.assertEqual(set(result["tool_calls"]), set(ALL_TOOLS))

    def test_evidence_selection_scores_partial_coverage(self):
        response = packet_for()
        response["evidence_ids"] = [
            "policy_status", "indoor_temperature_c", "comfort_limit_c",
            "energy_mean_kwh",
        ]
        model, _ = mocked_model(raw_answer=json.dumps(response))
        result = orchestrate_review(
            self.assessment,
            self.statistics,
            self.metrics,
            model,
            policy_status="escalate_for_human_review",
        )
        evaluation = result["evidence_packet"]["evaluation"]
        self.assertLess(evaluation["usefulness"]["score"], 1.0)
        self.assertLess(evaluation["usefulness"]["relevant_evidence_recall"], 1.0)
        self.assertEqual(evaluation["accuracy"]["citation_integrity"], 1.0)

    def test_available_summary_metrics_and_dataset_value_label_are_supported(self):
        response = packet_for()
        response["evidence_ids"] = [
            "policy_status",
            "dataset_name:UCI Appliances Energy Prediction",
            "energy_median_kwh",
            "model_rmse_kwh",
        ]
        assessment = dict(self.assessment)
        assessment["outdoor_temp_c"] = 8.0
        assessment["provenance"] = {
            "dataset_name": "UCI Appliances Energy Prediction",
            "energy_file": "appliances_energy_prediction.zip",
            "weather_file": "appliances_energy_prediction.zip",
        }
        model, _ = mocked_model(raw_answer=json.dumps(response))

        result = orchestrate_review(
            assessment,
            self.statistics,
            self.metrics,
            model,
            policy_status="escalate_for_human_review",
        )

        selected = {
            fact["id"]: fact
            for fact in result["evidence_packet"]["agent_selected_evidence"]
        }
        self.assertIn("dataset_name", selected)
        self.assertEqual(
            selected["dataset_name"]["value"],
            "UCI Appliances Energy Prediction",
        )
        self.assertEqual(selected["energy_median_kwh"]["value"], 28.0)
        self.assertEqual(selected["model_rmse_kwh"]["value"], 2.5)

    def test_invalid_evidence_count_is_retried_with_validation_feedback(self):
        invalid = packet_for()
        invalid["evidence_ids"] = invalid["evidence_ids"][:3]
        model, requests_seen = mocked_model(
            repeat=True,
            raw_answers=[json.dumps(invalid), json.dumps(packet_for())],
        )

        review = self.run_review(model)

        self.assertEqual(review["llm_orchestration"]["status"], "completed")
        self.assertEqual(review["llm_orchestration"]["selection_retry_count"], 1)
        self.assertEqual(len(requests_seen), 8)
        self.assertIn("received 3", json.dumps(requests_seen[4]))
        self.assertEqual(review["status"], "escalate_for_human_review")

    def test_repeated_invalid_evidence_count_fails_after_one_retry(self):
        invalid = packet_for()
        invalid["evidence_ids"] = invalid["evidence_ids"][:3]
        model, requests_seen = mocked_model(
            repeat=True,
            raw_answers=[json.dumps(invalid), json.dumps(invalid)],
        )

        review = self.run_review(model)

        self.assertEqual(review["llm_orchestration"]["status"], "failed")
        self.assertEqual(review["llm_orchestration"]["error_type"], "invalid_synthesis")
        self.assertIn("after one retry", review["llm_orchestration"]["message"])
        self.assertEqual(len(requests_seen), 8)
        self.assertEqual(review["status"], "escalate_for_human_review")

    def test_corrected_response_still_rejects_fabricated_evidence(self):
        invalid = packet_for()
        invalid["evidence_ids"] = invalid["evidence_ids"][:3]
        fabricated = packet_for()
        fabricated["evidence_ids"][0] = "fabricated_sensor_reading"
        model, requests_seen = mocked_model(
            repeat=True,
            raw_answers=[json.dumps(invalid), json.dumps(fabricated)],
        )

        review = self.run_review(model)

        self.assertEqual(review["llm_orchestration"]["status"], "failed")
        self.assertIn("fabricated_sensor_reading", review["llm_orchestration"]["message"])
        self.assertEqual(len(requests_seen), 8)

    def test_agent_relation_mismatch_is_scored_without_changing_policy(self):
        response = packet_for()
        response["alert_relation"] = "energy_only"
        model, _ = mocked_model(raw_answer=json.dumps(response))
        review = self.run_review(model)
        orchestration = review["llm_orchestration"]
        self.assertEqual(review["status"], "escalate_for_human_review")
        self.assertIn("Do not make an automated setpoint change", review["action_for_operator"])
        self.assertEqual(orchestration["alert_relation"], "comfort_only")
        self.assertEqual(orchestration["agent_alert_relation"], "energy_only")
        self.assertIn("remains authoritative", orchestration["agent_relation_warning"])
        self.assertAlmostEqual(
            orchestration["evidence_packet"]["evaluation"]["accuracy"]["score"],
            2 / 3,
            places=2,
        )

    def test_energy_only_packet_explains_discordant_comfort_signal(self):
        assessment = dict(self.assessment)
        assessment.update(
            comfort_breach=False,
            energy_anomaly=True,
            indoor_temp_c=24.0,
            energy_residual_kwh=8.0,
        )
        model, _ = mocked_model("energy_only")
        result = orchestrate_review(
            assessment,
            self.statistics,
            self.metrics,
            model,
            policy_status="review_recommended",
        )
        self.assertIn("8.00 kWh", result["explanation"])
        self.assertIn("24.0 C", result["explanation"])
        self.assertIn("discordant", result["signal_disagreement"])

    def test_invalid_fabricated_incomplete_and_conflicting_packets_are_rejected(self):
        invalid_packets = []
        packet = packet_for()
        packet["evidence_ids"][0] = "fabricated_sensor_reading"
        invalid_packets.append(packet)
        packet = packet_for()
        packet["missing_context_ids"] = ["unknown_context"]
        invalid_packets.append(packet)
        packet = packet_for()
        packet["evidence_ids"] = packet["evidence_ids"][:3]
        invalid_packets.append(packet)
        packet = packet_for()
        packet["unexpected_control_action"] = "change setpoint"
        invalid_packets.append(packet)
        for invalid in invalid_packets:
            with self.subTest(invalid=invalid):
                model, _ = mocked_model(raw_answer=json.dumps(invalid))
                with self.assertRaises(ValueError):
                    orchestrate_review(
                        self.assessment,
                        self.statistics,
                        self.metrics,
                        model,
                        policy_status="escalate_for_human_review",
                    )

    def test_blocked_assessment_does_not_call_model(self):
        self.assessment["eligible_for_operator_review"] = False
        model, requests_seen = mocked_model("comfort_and_energy")
        result = self.run_review(model)
        self.assertEqual(result["status"], "blocked_data_quality_or_freshness")
        self.assertEqual(result["llm_orchestration"]["status"], "blocked_before_model")
        self.assertEqual(requests_seen, [])

    def test_missing_credential_is_reported(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                create_vocareum_model()

    def test_provider_failure_returns_urgent_policy_alert_with_explicit_error(self):
        model, _ = mocked_model()
        alerts = []

        def fail_after_alert(*args, **kwargs):
            self.assertEqual(len(alerts), 1)
            raise RuntimeError("provider unavailable")

        with patch.object(model, "generate", side_effect=fail_after_alert):
            review = BuildingOperationsAgent(
                self.assessment, self.statistics, self.metrics, model
            ).run(on_urgent_alert=alerts.append)
        self.assertEqual(review["status"], "escalate_for_human_review")
        self.assertIn("verify", review["action_for_operator"])
        self.assertEqual(review["llm_orchestration"]["status"], "failed")
        self.assertEqual(review["llm_orchestration"]["error_type"], "provider_error")
        self.assertEqual(alerts[0]["status"], "escalate_for_human_review")

    def test_provider_failure_does_not_change_public_data_policy_results(self):
        model, _ = mocked_model()
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch.object(sys, "argv", ["energy_hvac_prototype.py"]),
            patch("llm_review.create_vocareum_model", return_value=model),
            patch.object(model, "generate", side_effect=RuntimeError("provider unavailable")),
            redirect_stdout(output),
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as exit_code,
        ):
            energy_hvac_prototype.main()
        self.assertNotEqual(exit_code.exception.code, 0)
        dataset_runs = json.loads(output.getvalue())["dataset_runs"]
        self.assertEqual(len(dataset_runs), 2)
        self.assertTrue(
            all(
                item["latest_operator_review"]["llm_orchestration"]["status"] == "failed"
                for item in dataset_runs
            )
        )
        self.assertEqual(errors.getvalue(), "")

    def test_invalid_synthesis_and_missing_key_preserve_urgent_alert(self):
        model, _ = mocked_model(raw_answer="untrusted action")
        with patch.dict(os.environ, {}, clear=True):
            results = [
                BuildingOperationsAgent(self.assessment, self.statistics, self.metrics, model).run(),
                BuildingOperationsAgent(self.assessment, self.statistics, self.metrics).run(),
            ]
        self.assertEqual(
            [result["llm_orchestration"]["error_type"] for result in results],
            ["invalid_synthesis", "configuration_error"],
        )
        self.assertTrue(all(result["status"] == "escalate_for_human_review" for result in results))

    def test_scenario_evaluation_continues_after_provider_failure(self):
        model, _ = mocked_model()
        alerts = []
        with patch.object(model, "generate", side_effect=RuntimeError("provider unavailable")):
            results = evaluate_scenarios(llm_model=model, on_urgent_alert=alerts.append)
        self.assertEqual(len(results), 7)
        self.assertEqual(
            sum(result["status"] == "blocked_data_quality_or_freshness" for result in results),
            2,
        )
        self.assertTrue(
            all(
                result["llm_orchestration"]["status"] == "failed"
                for result in results
                if result["eligible_for_operator_review"]
            )
        )
        self.assertEqual(alerts, [])

    def test_default_cli_uses_agent_and_preserves_policy(self):
        model, requests_seen = mocked_model(
            "energy_only",
            repeat=True,
            evidence_ids=PUBLIC_EVIDENCE_IDS,
            missing_context_ids=PUBLIC_MISSING_CONTEXT_IDS,
        )
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["energy_hvac_prototype.py"]),
            patch("llm_review.create_vocareum_model", return_value=model),
            redirect_stdout(output),
        ):
            energy_hvac_prototype.main()
        result = json.loads(output.getvalue())
        dataset_runs = result["dataset_runs"]
        self.assertEqual(
            [run["dataset_id"] for run in dataset_runs],
            ["bdg2_panther_office", "uci_appliances_residence"],
        )
        for run in dataset_runs:
            review = run["latest_operator_review"]
            self.assertNotEqual(review["status"], "escalate_for_human_review")
            packet = review["llm_orchestration"]["evidence_packet"]
            source_ids = {
                fact["id"] for fact in packet["agent_selected_evidence"]
            }
            self.assertIn("energy_source_file", source_ids)
        self.assertEqual(len(requests_seen), 8)

    def test_scenarios_use_agent_only_for_eligible_data(self):
        model, requests_seen = mocked_model(
            "energy_only",
            repeat=True,
            evidence_ids=PUBLIC_EVIDENCE_IDS,
            missing_context_ids=PUBLIC_MISSING_CONTEXT_IDS,
        )
        results = evaluate_scenarios(llm_model=model)
        self.assertEqual(len(results), 7)
        self.assertEqual(
            {result["dataset_id"] for result in results},
            {"bdg2_panther_office", "uci_appliances_residence"},
        )
        self.assertTrue(
            all(result["observed_timestamp"] for result in results)
        )
        self.assertTrue(
            all(
                result["llm_orchestration"]["status"] == "completed"
                for result in results
                if result["eligible_for_operator_review"]
            )
        )
        self.assertTrue(
            all(
                result["llm_orchestration"]["status"] == "blocked_before_model"
                for result in results
                if not result["eligible_for_operator_review"]
            )
        )
        self.assertEqual(
            len(requests_seen),
            4 * sum(result["eligible_for_operator_review"] for result in results),
        )

if __name__ == "__main__":
    unittest.main()
