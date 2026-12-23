"""Tests for source-specific preparation of the collected public datasets."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

import public_datasets
from energy_hvac_prototype import latest_assessment, validate_and_repair
from public_datasets import (
    load_bdg2_dataset,
    load_uci_appliances_dataset,
)


class ZeroForecastModel:
    def predict(self, features):
        return np.zeros(len(features))


class PublicDatasetTests(unittest.TestCase):
    def test_bdg2_joins_site_weather_without_fabricating_optional_sensors(self):
        dataset = load_bdg2_dataset()
        readings = dataset.readings

        self.assertEqual(len(readings), 17_544)
        self.assertEqual(readings["energy_kwh"].isna().sum(), 12)
        self.assertTrue(readings["outdoor_temp_c"].notna().any())
        self.assertTrue(readings["indoor_temp_c"].isna().all())
        self.assertTrue(readings["occupancy_fraction"].isna().all())
        self.assertEqual(dataset.provenance["timezone"], "US/Eastern")

    def test_uci_uses_complete_hourly_groups_and_converts_wh_to_kwh(self):
        dataset = load_uci_appliances_dataset()
        readings = dataset.readings

        self.assertGreater(len(readings), 3_000)
        self.assertTrue(
            readings["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
        )
        self.assertEqual(readings["timestamp"].iloc[0].hour, 18)
        self.assertTrue(readings["energy_kwh"].ge(0).all())
        self.assertTrue(readings["indoor_temp_c"].notna().all())
        self.assertTrue(readings["outdoor_temp_c"].notna().all())
        self.assertTrue(readings["occupancy_fraction"].isna().all())
        self.assertIn("converted to hourly kWh", dataset.provenance["energy_interpretation"])
        self.assertFalse(dataset.provenance["comfort_policy_eligible"])

    def test_unresolved_historical_gaps_do_not_block_current_readings(self):
        dataset = load_bdg2_dataset()
        readings, quality = validate_and_repair(dataset.readings)

        self.assertGreater(quality.unresolved_values, 0)
        self.assertTrue(quality.data_ready)
        self.assertTrue(readings.iloc[-1][["energy_kwh", "outdoor_temp_c"]].notna().all())

    def test_public_temperature_signals_do_not_trigger_unvalidated_comfort_policy(self):
        for loader in (load_bdg2_dataset, load_uci_appliances_dataset):
            dataset = loader()
            readings, quality = validate_and_repair(dataset.readings)
            assessment = latest_assessment(
                readings,
                ZeroForecastModel(),
                1_000_000,
                quality,
                provenance=dataset.provenance,
            )
            with self.subTest(dataset=dataset.dataset_id):
                self.assertTrue(assessment["eligible_for_operator_review"])
                self.assertIsNone(assessment["comfort_breach"])
                self.assertFalse(assessment["requires_escalation"])

    def test_missing_bdg2_extracts_are_rebuilt_from_selected_pinned_source_rows(self):
        source_frames = {
            public_datasets.BDG2_ELECTRICITY_SOURCE: pd.DataFrame(
                {
                    "timestamp": ["2016-01-01 00:00:00", "2016-01-01 01:00:00"],
                    public_datasets.BDG2_BUILDING_ID: [10.0, 12.0],
                }
            ),
            public_datasets.BDG2_WEATHER_SOURCE: pd.DataFrame(
                {
                    "timestamp": ["2016-01-01 00:00:00", "2016-01-01 01:00:00"],
                    "site_id": ["Panther", "Panther"],
                    "airTemperature": [19.4, 21.1],
                    "cloudCoverage": [np.nan, 6.0],
                    "dewTemperature": [19.4, 21.1],
                    "precipDepth1HR": [0.0, -1.0],
                    "precipDepth6HR": [np.nan, np.nan],
                    "seaLvlPressure": [np.nan, 1019.4],
                    "windDirection": [0.0, 0.0],
                    "windSpeed": [0.0, 0.0],
                }
            ),
            public_datasets.BDG2_METADATA_SOURCE: pd.DataFrame(
                {
                    "building_id": [public_datasets.BDG2_BUILDING_ID],
                    "site_id": ["Panther"],
                    "primaryspaceusage": ["Office"],
                    "sub_primaryspaceusage": ["Office"],
                    "sqm": [375.1],
                    "timezone": ["US/Eastern"],
                    "electricity": ["Yes"],
                    "yearbuilt": [1986.0],
                }
            ),
        }

        def fake_read_source(url, columns):
            return source_frames[url].loc[:, columns].copy()

        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(public_datasets, "DATA_DIR", Path(temporary_directory)),
                patch.object(
                    public_datasets, "_read_verified_csv", side_effect=fake_read_source
                ) as read_source,
            ):
                dataset = load_bdg2_dataset()
                energy_path = (
                    Path(temporary_directory)
                    / "bdg2"
                    / "bdg2_electricity_sample.csv"
                )
                metadata_path = (
                    Path(temporary_directory)
                    / "bdg2"
                    / "bdg2_building_metadata.csv"
                )

            self.assertEqual(read_source.call_count, 3)
            self.assertEqual(dataset.readings["energy_kwh"].tolist(), [10.0, 12.0])
            self.assertEqual(dataset.readings["outdoor_temp_c"].tolist(), [19.4, 21.1])
            self.assertEqual(
                list(pd.read_csv(energy_path).columns),
                ["timestamp", "building_id", "site_id", "energy_kwh"],
            )
            self.assertEqual(
                list(pd.read_csv(metadata_path).columns),
                public_datasets.BDG2_METADATA_COLUMNS,
            )

    def test_missing_uci_archive_download_is_checksum_verified_and_readable(self):
        csv_content = (
            "date,Appliances,T1,T_out\n"
            "2016-01-01 00:00:00,10,20,5\n"
            "2016-01-01 00:10:00,11,21,6\n"
            "2016-01-01 00:20:00,12,22,7\n"
            "2016-01-01 00:30:00,13,23,8\n"
            "2016-01-01 00:40:00,14,24,9\n"
            "2016-01-01 00:50:00,15,25,10\n"
        )
        archive_buffer = io.BytesIO()
        with ZipFile(archive_buffer, "w") as archive:
            archive.writestr("energydata_complete.csv", csv_content)
        archive_bytes = archive_buffer.getvalue()

        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(public_datasets, "DATA_DIR", Path(temporary_directory)),
                patch.object(
                    public_datasets,
                    "UCI_ARCHIVE_SHA256",
                    hashlib.sha256(archive_bytes).hexdigest(),
                ),
                patch.object(
                    public_datasets, "urlopen", return_value=io.BytesIO(archive_bytes)
                ),
            ):
                dataset = load_uci_appliances_dataset()
                archive_path = (
                    Path(temporary_directory)
                    / "uci_appliances"
                    / "appliances_energy_prediction.zip"
                )

            self.assertTrue(archive_path.is_file())
            self.assertEqual(len(dataset.readings), 1)
            self.assertAlmostEqual(dataset.readings.iloc[0]["energy_kwh"], 0.075)

    def test_uci_download_checksum_mismatch_leaves_no_archive(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(public_datasets, "DATA_DIR", Path(temporary_directory)),
                patch.object(public_datasets, "UCI_ARCHIVE_SHA256", "incorrect"),
                patch.object(
                    public_datasets, "urlopen", return_value=io.BytesIO(b"not a zip")
                ),
                self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
            ):
                public_datasets._ensure_uci_archive()

            self.assertFalse(
                (
                    Path(temporary_directory)
                    / "uci_appliances"
                    / "appliances_energy_prediction.zip"
                ).exists()
            )


if __name__ == "__main__":
    unittest.main()
