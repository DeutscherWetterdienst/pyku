from pathlib import Path

import pytest
from netCDF4 import Dataset

from pyku.find import select_files_by_datetimes


def _write_time_file(
    path: Path,
    value: float,
    units: str,
    calendar: str = "standard",
) -> None:
    with Dataset(path, "w") as dataset:
        dataset.createDimension("time", 1)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = units
        time.calendar = calendar
        time[:] = [value]


@pytest.mark.parametrize(
    ("units", "value"),
    [
        ("seconds since 2001-01-01 00:00:00", 86400.0),
        ("hours since 2001-01-01 00:00:00", 24.0),
        ("days since 2001-01-01 00:00:00", 1.0),
    ],
)
def test_file_offset_uses_decoded_time_units(
    tmp_path: Path,
    units: str,
    value: float,
) -> None:
    path = tmp_path / "time.nc"
    _write_time_file(path, value, units)

    selected = select_files_by_datetimes(
        [str(path)],
        min_date="2001-01-01",
        max_date="2001-01-01",
        offset="-1 day",
    )

    assert selected == [str(path)]


def test_file_selection_uses_nonstandard_calendar(tmp_path: Path) -> None:
    path = tmp_path / "noleap.nc"
    _write_time_file(
        path,
        59.0,
        "days since 2000-01-01 00:00:00",
        calendar="noleap",
    )

    selected = select_files_by_datetimes(
        [str(path)],
        min_date="2000-03-01",
        max_date="2000-03-01",
    )

    assert selected == [str(path)]


def test_file_selection_preserves_360_day_dates(tmp_path: Path) -> None:
    path = tmp_path / "360_day.nc"
    _write_time_file(
        path,
        59.0,
        "days since 2001-01-01 00:00:00",
        calendar="360_day",
    )

    selected = select_files_by_datetimes(
        [str(path)],
        min_date="2001-02-30",
        max_date="2001-02-30",
    )

    assert selected == [str(path)]
