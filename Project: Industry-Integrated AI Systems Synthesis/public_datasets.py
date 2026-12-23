"""Load and normalize the project's collected public energy datasets."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "real_world"
BDG2_REVISION = "9b97ccbe90096aff42ed4fd6493bf7ae692d7118"
BDG2_SOURCE_BASE = (
    "https://media.githubusercontent.com/media/buds-lab/"
    f"building-data-genome-project-2/{BDG2_REVISION}/"
)
BDG2_BUILDING_ID = "Panther_office_Hannah"
BDG2_SITE_ID = "Panther"
BDG2_ELECTRICITY_SOURCE = BDG2_SOURCE_BASE + "data/meters/raw/electricity.csv"
BDG2_WEATHER_SOURCE = BDG2_SOURCE_BASE + "data/weather/weather.csv"
BDG2_METADATA_SOURCE = BDG2_SOURCE_BASE + "data/metadata/metadata.csv"
BDG2_SOURCE_SHA256 = {
    BDG2_ELECTRICITY_SOURCE: (
        "039d909d8981e2d69eaeb366144e6ab7e84fa5e7e216aee42bddd95384a66418"
    ),
    BDG2_WEATHER_SOURCE: (
        "a8189f1c6acdf3b9933a9e6354b8e7c1278cd56a7075929623a17565d44f04bd"
    ),
    BDG2_METADATA_SOURCE: (
        "992d0b29f24f96ad4332bc4dbb534b7bdd7dd2689aad093f94e93068ecddca02"
    ),
}
BDG2_WEATHER_COLUMNS = [
    "timestamp", "site_id", "airTemperature", "cloudCoverage",
    "dewTemperature", "precipDepth1HR", "precipDepth6HR",
    "seaLvlPressure", "windDirection", "windSpeed",
]
BDG2_METADATA_COLUMNS = [
    "building_id", "site_id", "primaryspaceusage", "sub_primaryspaceusage",
    "sqm", "timezone", "electricity", "yearbuilt",
]
UCI_ARCHIVE_SOURCE = (
    "https://archive.ics.uci.edu/static/public/374/"
    "appliances+energy+prediction.zip"
)
UCI_ARCHIVE_SHA256 = (
    "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"
)
DOWNLOAD_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class PublicDataset:
    """A normalized hourly series and its source-specific interpretation."""

    dataset_id: str
    display_name: str
    readings: pd.DataFrame
    provenance: dict[str, Any]


def _stream_source(url: str, destination: BinaryIO) -> str:
    """Stream a public source into a file while computing its SHA-256 digest."""
    digest = hashlib.sha256()
    request = Request(url, headers={"User-Agent": "public-dataset-loader/1.0"})
    with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        while chunk := response.read(1024 * 1024):
            destination.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def _read_verified_csv(url: str, columns: list[str]) -> pd.DataFrame:
    """Download a pinned upstream CSV, verify it, and return selected columns."""
    with tempfile.TemporaryFile(mode="w+b") as source:
        actual_sha256 = _stream_source(url, source)
        expected_sha256 = BDG2_SOURCE_SHA256[url]
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, "
                f"received {actual_sha256}."
            )
        source.seek(0)
        return pd.read_csv(source, usecols=columns).loc[:, columns]


def _write_csv_atomically(frame: pd.DataFrame, path: Path) -> None:
    """Write a curated extract atomically so an interrupted run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        frame.to_csv(temporary_path, index=False)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _ensure_bdg2_extracts() -> None:
    """Recreate missing curated BDG2 files from checksum-pinned public sources."""
    data_dir = DATA_DIR / "bdg2"
    energy_path = data_dir / "bdg2_electricity_sample.csv"
    weather_path = data_dir / "bdg2_weather_panther.csv"
    metadata_path = data_dir / "bdg2_building_metadata.csv"

    if not energy_path.is_file() or energy_path.stat().st_size == 0:
        energy = _read_verified_csv(
            BDG2_ELECTRICITY_SOURCE, ["timestamp", BDG2_BUILDING_ID]
        )
        energy = energy.rename(columns={BDG2_BUILDING_ID: "energy_kwh"})
        energy.insert(1, "building_id", BDG2_BUILDING_ID)
        energy.insert(2, "site_id", BDG2_SITE_ID)
        _write_csv_atomically(
            energy.loc[:, ["timestamp", "building_id", "site_id", "energy_kwh"]],
            energy_path,
        )

    if not weather_path.is_file() or weather_path.stat().st_size == 0:
        weather = _read_verified_csv(BDG2_WEATHER_SOURCE, BDG2_WEATHER_COLUMNS)
        weather = weather.loc[weather["site_id"].eq(BDG2_SITE_ID)]
        _write_csv_atomically(weather, weather_path)

    if not metadata_path.is_file() or metadata_path.stat().st_size == 0:
        metadata = _read_verified_csv(BDG2_METADATA_SOURCE, BDG2_METADATA_COLUMNS)
        metadata = metadata.loc[
            metadata["building_id"].eq(BDG2_BUILDING_ID)
        ]
        if len(metadata) != 1 or metadata.iloc[0]["site_id"] != BDG2_SITE_ID:
            raise ValueError(
                f"Expected one BDG2 metadata row for {BDG2_BUILDING_ID}."
            )
        _write_csv_atomically(metadata, metadata_path)


def _ensure_uci_archive() -> Path:
    """Download the official UCI archive if it is missing, verifying its checksum."""
    archive_path = DATA_DIR / "uci_appliances" / "appliances_energy_prediction.zip"
    if archive_path.is_file() and archive_path.stat().st_size > 0:
        return archive_path

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=archive_path.parent, prefix=".uci-download-"
    ) as temporary_directory:
        temporary_path = Path(temporary_directory) / archive_path.name
        with temporary_path.open("wb") as destination:
            actual_sha256 = _stream_source(UCI_ARCHIVE_SOURCE, destination)
        if actual_sha256 != UCI_ARCHIVE_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for {UCI_ARCHIVE_SOURCE}: "
                f"expected {UCI_ARCHIVE_SHA256}, received {actual_sha256}."
            )
        os.replace(temporary_path, archive_path)
    return archive_path


def load_bdg2_dataset() -> PublicDataset:
    """Load the retained BDG2 office meter and its matching site weather."""
    _ensure_bdg2_extracts()
    data_dir = DATA_DIR / "bdg2"
    energy_path = data_dir / "bdg2_electricity_sample.csv"
    weather_path = data_dir / "bdg2_weather_panther.csv"
    metadata_path = data_dir / "bdg2_building_metadata.csv"
    energy = pd.read_csv(energy_path, parse_dates=["timestamp"])
    weather = pd.read_csv(weather_path, parse_dates=["timestamp"])
    metadata = pd.read_csv(metadata_path)

    building_id = BDG2_BUILDING_ID
    site_id = BDG2_SITE_ID
    building = metadata.loc[metadata["building_id"].eq(building_id)]
    if len(building) != 1 or building.iloc[0]["site_id"] != site_id:
        raise ValueError(f"Expected one BDG2 metadata row for {building_id}.")
    if not energy["building_id"].eq(building_id).all():
        raise ValueError("The BDG2 electricity extract contains an unexpected meter.")
    if not weather["site_id"].eq(site_id).all():
        raise ValueError("The BDG2 weather extract contains an unexpected site.")

    joined = energy.merge(
        weather.loc[:, ["timestamp", "site_id", "airTemperature"]],
        on=["timestamp", "site_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("BDG2 meter readings do not all have matching site weather.")
    readings = joined.loc[
        :, ["timestamp", "energy_kwh", "airTemperature"]
    ].rename(columns={"airTemperature": "outdoor_temp_c"})
    readings["indoor_temp_c"] = float("nan")
    readings["occupancy_fraction"] = float("nan")
    readings = readings.sort_values("timestamp").reset_index(drop=True)

    return PublicDataset(
        dataset_id="bdg2_panther_office",
        display_name="BDG2 Panther office electricity",
        readings=readings,
        provenance={
            "dataset_name": "Building Data Genome Project 2",
            "dataset_id": "bdg2_panther_office",
            "source_url": (
                "https://github.com/buds-lab/building-data-genome-project-2/"
                "tree/9b97ccbe90096aff42ed4fd6493bf7ae692d7118"
            ),
            "energy_file": "data/real_world/bdg2/bdg2_electricity_sample.csv",
            "weather_file": "data/real_world/bdg2/bdg2_weather_panther.csv",
            "metadata_file": "data/real_world/bdg2/bdg2_building_metadata.csv",
            "building_id": building_id,
            "site_id": site_id,
            "building_type": str(building.iloc[0]["primaryspaceusage"]),
            "timezone": str(building.iloc[0]["timezone"]),
            "energy_interpretation": "source hourly electricity meter field in kWh",
            "temperature_sensor": None,
            "comfort_policy_eligible": False,
            "historical_replay": True,
            "limitations": [
                "No compatible indoor-temperature or measured-occupancy signal.",
                "Timestamps are naive as supplied; the metadata time zone is US/Eastern.",
                "A single office meter does not represent whole-building HVAC use.",
            ],
        },
    )


def load_uci_appliances_dataset() -> PublicDataset:
    """Aggregate complete six-sample UCI intervals to hourly kWh and temperatures."""
    archive_path = _ensure_uci_archive()
    with ZipFile(archive_path) as archive:
        csv_files = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(csv_files) != 1:
            raise ValueError("Expected exactly one CSV in the UCI dataset archive.")
        with archive.open(csv_files[0]) as source:
            source_frame = pd.read_csv(source, usecols=["date", "Appliances", "T1", "T_out"])

    source_frame["date"] = pd.to_datetime(source_frame["date"], errors="raise")
    for column in ("Appliances", "T1", "T_out"):
        source_frame[column] = pd.to_numeric(source_frame[column], errors="coerce")
    source_frame["hour"] = source_frame["date"].dt.floor("h")
    hourly = source_frame.groupby("hour", sort=True).agg(
        energy_wh=("Appliances", lambda values: values.sum(min_count=6)),
        energy_samples=("Appliances", "count"),
        indoor_temp_c=("T1", "mean"),
        indoor_temp_samples=("T1", "count"),
        outdoor_temp_c=("T_out", "mean"),
        outdoor_temp_samples=("T_out", "count"),
    )
    complete_hours = hourly.loc[
        hourly["energy_samples"].eq(6)
        & hourly["indoor_temp_samples"].eq(6)
        & hourly["outdoor_temp_samples"].eq(6)
    ].copy()
    if complete_hours.empty:
        raise ValueError("The UCI dataset has no complete hourly intervals.")
    readings = complete_hours.reset_index().rename(columns={"hour": "timestamp"})
    readings["timestamp"] += pd.Timedelta(hours=1)
    readings["energy_kwh"] = readings["energy_wh"] / 1000
    readings["occupancy_fraction"] = float("nan")
    readings = readings.loc[
        :, ["timestamp", "energy_kwh", "outdoor_temp_c", "indoor_temp_c", "occupancy_fraction"]
    ]

    return PublicDataset(
        dataset_id="uci_appliances_residence",
        display_name="UCI Appliances Energy Prediction residence",
        readings=readings,
        provenance={
            "dataset_name": "UCI Appliances Energy Prediction",
            "dataset_id": "uci_appliances_residence",
            "source_url": "https://doi.org/10.24432/C5VC8G",
            "energy_file": "data/real_world/uci_appliances/appliances_energy_prediction.zip",
            "weather_file": "data/real_world/uci_appliances/appliances_energy_prediction.zip",
            "temperature_file": "data/real_world/uci_appliances/appliances_energy_prediction.zip",
            "energy_interpretation": (
                "Appliances Wh per ten-minute sample, summed over six complete "
                "samples and converted to hourly kWh"
            ),
            "temperature_sensor": "T1 kitchen sensor; six ten-minute values averaged hourly",
            "comfort_policy_eligible": False,
            "historical_replay": True,
            "limitations": [
                "Residential appliance energy is not HVAC or whole-building energy.",
                "T1 is a kitchen sensor and is not an approved comfort-safety sensor.",
                "The archive does not provide measured occupancy.",
            ],
        },
    )


def load_public_datasets() -> list[PublicDataset]:
    """Load both collected sources in a stable order for the demo and evaluator."""
    return [load_bdg2_dataset(), load_uci_appliances_dataset()]
