"""Offline fixtures exercise parsers. They are never research observations."""

import pytest

from energyintel.cli import main
from energyintel.data import checksum, identity, read_config


@pytest.mark.parametrize(("name", "expected"), [
    ("dataset/2/WELL-00011_20140530083203.parquet", (2, "real", "WELL-00011")),
    ("dataset/6/SIMULATED_00119.parquet", (6, "simulated", None)),
    ("dataset/1/DRAWN_00008.parquet", (1, "drawn", None)),
])
def test_identity(name, expected):
    assert identity(name) == expected


def test_config_has_distinct_phases_and_preserves_sensor_names(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    config = dataset / "dataset.ini"
    fixture = """[VERSION]
DATASET = 2.0.0
[PARQUET_FILE_PROPERTIES]
timestamp = Time
P-Example = Example [Pa]
class = Label
state = Status
[EVENTS]
NAMES = NORMAL,
    TEST_EVENT
TRANSIENT_OFFSET = 100
[NORMAL]
LABEL = 0
DESCRIPTION = Normal
[TEST_EVENT]
LABEL = 6
DESCRIPTION = Test event
TRANSIENT = true
"""
    config.write_text(fixture)
    events, phases, sensors = read_config(tmp_path)
    assert events == {0: "Normal", 6: "Test event"}
    assert phases == {0: "normal", 6: "anomaly", 106: "transient"}
    assert sensors == {"P-Example": "Example [Pa]"}
    config.write_text(fixture.replace("2.0.0", "1.0.0"))
    with pytest.raises(ValueError, match="2.0.0"):
        read_config(tmp_path)


def test_git_blob_checksum():
    assert checksum(b"")[0] == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["data", "--help"])
    assert exc.value.code == 0
    assert "verify-samples" in capsys.readouterr().out
