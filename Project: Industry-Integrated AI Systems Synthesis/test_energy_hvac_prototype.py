"""Focused tests for safety and behavior in the synthetic HVAC prototype."""

import unittest

import pandas as pd

from energy_hvac_prototype import (
    BuildingSafetyPolicy,
    fit_and_evaluate,
    generate_synthetic_building_data,
    latest_assessment,
    summarize_operating_patterns,
    validate_and_repair,
)


class EnergyHvacPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = generate_synthetic_building_data(periods=24 * 45)
        cls.readings, cls.quality = validate_and_repair(raw)
        cls.model, cls.metrics, cls.threshold, _ = fit_and_evaluate(cls.readings)
        cls.assessment = latest_assessment(
            cls.readings, cls.model, cls.threshold, cls.quality
        )

    def test_short_missing_sensor_gap_is_imputed(self):
        self.assertEqual(self.quality.values_imputed, 1)
        self.assertTrue(self.quality.data_ready)
        self.assertEqual(self.quality.unresolved_values, 0)

    def test_forecast_is_evaluated_against_persistence_baseline(self):
        self.assertGreater(self.metrics["test_rows"], 0)
        self.assertGreaterEqual(self.metrics["model_mae_kwh"], 0)
        self.assertGreaterEqual(self.metrics["persistence_baseline_mae_kwh"], 0)
        self.assertLess(self.metrics["test_period_start"], self.metrics["test_period_end"])

    def test_statistical_context_is_reported_as_descriptive(self):
        summary = summarize_operating_patterns(self.readings)
        self.assertIn("energy_mean_kwh", summary)
        self.assertEqual(len(summary["mean_energy_by_hour_kwh"]), 24)
        self.assertIn("not causal", summary["interpretation_note"])

    def test_comfort_breach_escalates_to_human_not_actuator(self):
        self.assertTrue(self.assessment["comfort_breach"])
        message = BuildingSafetyPolicy(self.assessment).run()
        self.assertEqual(message["status"], "escalate_for_human_review")
        self.assertIn("Do not make an automated", message["action_for_operator"])
        self.assertNotIn("actuator", message)

    def test_nominal_and_energy_spike_produce_distinct_review_states(self):
        baseline = generate_synthetic_building_data(
            periods=24 * 45, seed=10, inject_incident=False
        )
        readings, quality = validate_and_repair(baseline)
        model, _, threshold, _ = fit_and_evaluate(readings)
        normal_assessment = latest_assessment(
            readings, model, threshold, quality
        )
        self.assertEqual(
            BuildingSafetyPolicy(normal_assessment).run()["status"], "no_alert"
        )

        spike = baseline.copy()
        spike.loc[len(spike) - 1, "energy_kwh"] += 28
        spike_readings, spike_quality = validate_and_repair(spike)
        spike_model, _, spike_threshold, _ = fit_and_evaluate(spike_readings)
        spike_assessment = latest_assessment(
            spike_readings, spike_model, spike_threshold, spike_quality
        )
        self.assertEqual(
            BuildingSafetyPolicy(spike_assessment).run()["status"],
            "review_recommended",
        )

    def test_stale_data_is_blocked(self):
        last_timestamp = pd.Timestamp(self.readings["timestamp"].iloc[-1])
        assessment = latest_assessment(
            self.readings,
            self.model,
            self.threshold,
            self.quality,
            as_of=last_timestamp + pd.Timedelta(hours=3),
        )
        message = BuildingSafetyPolicy(assessment).run()
        self.assertEqual(message["status"], "blocked_data_quality_or_freshness")

    def test_unresolved_latest_sensor_reading_is_blocked_without_crashing(self):
        incomplete = generate_synthetic_building_data(
            periods=24 * 45, inject_incident=False
        )
        incomplete.loc[len(incomplete) - 1, "energy_kwh"] = float("nan")
        readings, quality = validate_and_repair(incomplete)
        assessment = latest_assessment(
            readings, self.model, self.threshold, quality
        )
        self.assertFalse(assessment["eligible_for_operator_review"])
        message = BuildingSafetyPolicy(assessment).run()
        self.assertEqual(message["status"], "blocked_data_quality_or_freshness")
        self.assertIsNone(message["evidence"]["next_hour_forecast_kwh"])

    def test_only_safe_human_decisions_are_recorded(self):
        agent = BuildingSafetyPolicy(self.assessment)
        agent.run()
        agent.record_operator_decision("needs_more_data", "Check the sensor.")
        with self.assertRaises(ValueError):
            agent.record_operator_decision("change_setpoint")
        self.assertEqual(len(agent.state["audit_events"]), 2)

    def test_duplicate_timestamps_are_rejected(self):
        duplicate = generate_synthetic_building_data(periods=24 * 14)
        duplicate.loc[1, "timestamp"] = duplicate.loc[0, "timestamp"]
        with self.assertRaisesRegex(ValueError, "Duplicate timestamps"):
            validate_and_repair(duplicate)


if __name__ == "__main__":
    unittest.main()
