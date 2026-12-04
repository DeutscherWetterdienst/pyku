import unittest
from datetime import timedelta

import cftime
import numpy as np

import xarray as xr
from pyku import meta, timekit


class TestTimeBounds(unittest.TestCase):
    def test_cf_declared_bounds_name_is_used(self) -> None:
        bounds = np.array(
            [["2001-01-01", "2001-02-01"]],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {"interval_bounds": (("time", "bnds"), bounds)},
            coords={"time": np.array(["2001-01-15"], dtype="datetime64[ns]")},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        self.assertEqual(meta.get_time_bounds_varname(ds), "interval_bounds")
        np.testing.assert_array_equal(meta.get_time_bounds(ds), bounds)

    def test_bounds_coordinate_and_encoding_are_recognized(self) -> None:
        bounds = np.array(
            [["2001-01-01", "2001-02-01"]],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            coords={
                "time": np.array(["2001-01-15"], dtype="datetime64[ns]"),
                "interval_bounds": (("time", "bnds"), bounds),
            }
        )
        ds.time.encoding["bounds"] = "interval_bounds"

        self.assertEqual(meta.get_time_bounds_varname(ds), "interval_bounds")
        np.testing.assert_array_equal(meta.get_time_bounds(ds), bounds)

    def test_calendar_conversion_uses_cf_bounds_name(self) -> None:
        bounds = np.array(
            [["2001-01-01", "2001-02-01"]],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "tas": ("time", [1.0]),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": np.array(["2001-01-15"], dtype="datetime64[ns]")},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_calendar(ds, calendar="360_day")

        self.assertEqual(output.time.attrs["bounds"], "interval_bounds")
        for bound in output.interval_bounds.values.flat:
            self.assertEqual(bound.calendar, "360_day")

    def test_calendar_conversion_keeps_bounds_paired_with_labels(self) -> None:
        times = np.array(
            ["2020-01-29", "2020-01-30"],
            dtype="datetime64[ns]",
        )
        bounds = np.column_stack([times, times + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "tas": ("time", [1.0, 2.0]),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": times},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_calendar(ds, calendar="360_day")

        self.assertEqual(output.sizes["time"], 2)
        self.assertEqual(output.sizes["bnds"], 2)
        self.assertEqual(output.interval_bounds.shape, (2, 2))
        for label, row in zip(
            output.time.values,
            output.interval_bounds.values,
            strict=True,
        ):
            self.assertEqual(label.calendar, "360_day")
            self.assertEqual(label, row[0])
            self.assertEqual(row[0].calendar, "360_day")
            self.assertEqual(row[1].calendar, "360_day")

    def test_noleap_conversion_drops_february_29_bounds_row(self) -> None:
        times = np.array(
            ["2020-02-28", "2020-02-29", "2020-03-01"],
            dtype="datetime64[ns]",
        )
        bounds = np.column_stack([times, times + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "tas": ("time", [1.0, 2.0, 3.0]),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": times},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_calendar(ds, calendar="noleap")

        self.assertEqual(output.sizes["time"], 2)
        self.assertEqual(output.interval_bounds.shape, (2, 2))
        np.testing.assert_array_equal(
            output.time.dt.day.values,
            np.array([28, 1]),
        )
        np.testing.assert_array_equal(
            output.time.values,
            output.interval_bounds.values[:, 0],
        )

    def test_resampling_handles_time_bounds_coordinate(self) -> None:
        times = np.array(
            ["2001-01-01", "2001-01-02"],
            dtype="datetime64[ns]",
        )
        bounds = np.column_stack([times, times + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [1.0, 2.0],
                    {"units": "K", "cell_methods": "time: point"},
                ),
            },
            coords={
                "time": times,
                "interval_bounds": (("time", "bnds"), bounds),
            },
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            data_frequency="D",
        )

        self.assertEqual(output.sizes["time"], 1)
        self.assertEqual(output.time.attrs["bounds"], "interval_bounds")
        self.assertEqual(output.interval_bounds.shape, (1, 2))

    def test_to_gregorian_calendar_uses_cf_bounds_name(self) -> None:
        bounds = np.array(
            [
                [
                    cftime.DatetimeNoLeap(2001, 1, 1),
                    cftime.DatetimeNoLeap(2001, 2, 1),
                ]
            ],
            dtype=object,
        )
        ds = xr.Dataset(
            {
                "tas": ("time", [1.0]),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={
                "time": [cftime.DatetimeNoLeap(2001, 1, 15)],
            },
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_gregorian_calendar(ds)

        self.assertTrue(
            np.issubdtype(output.interval_bounds.dtype, np.datetime64)
        )
        self.assertEqual(output.time.attrs["bounds"], "interval_bounds")

    def test_to_gregorian_adds_bounds_for_inserted_leap_day(self) -> None:
        times = xr.date_range(
            start="2000-02-26",
            periods=6,
            freq="D",
            calendar="noleap",
            use_cftime=True,
        )
        bounds = np.array(
            [[time, time + timedelta(days=1)] for time in times],
            dtype=object,
        )
        ds = xr.Dataset(
            {
                "tas": ("time", np.arange(6.0)),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": times},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_gregorian_calendar(ds, add_missing=True)

        expected_times = np.array(
            [
                "2000-02-26",
                "2000-02-27",
                "2000-02-28",
                "2000-02-29",
                "2000-03-01",
                "2000-03-02",
                "2000-03-03",
            ],
            dtype="datetime64[ns]",
        )
        expected_bounds = np.array(
            [
                ["2000-02-26", "2000-02-27"],
                ["2000-02-27", "2000-02-28"],
                ["2000-02-28", "2000-02-29"],
                ["2000-02-29", "2000-03-01"],
                ["2000-03-01", "2000-03-02"],
                ["2000-03-02", "2000-03-03"],
                ["2000-03-03", "2000-03-04"],
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(output.time.values, expected_times)
        np.testing.assert_array_equal(
            output.interval_bounds.values,
            expected_bounds,
        )
        self.assertTrue(np.isnan(output.tas.values[3]))
        self.assertEqual(output.time.attrs["bounds"], "interval_bounds")

    def test_to_gregorian_midpoint_bounds_do_not_overlap_leap_day(self) -> None:
        times = xr.date_range(
            start="2000-02-26 12:00",
            periods=6,
            freq="D",
            calendar="noleap",
            use_cftime=True,
        )
        bounds = np.array(
            [
                [
                    time.replace(hour=0),
                    (time + timedelta(days=1)).replace(hour=0),
                ]
                for time in times
            ],
            dtype=object,
        )
        ds = xr.Dataset(
            {
                "tas": ("time", np.arange(6.0)),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": times},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_gregorian_calendar(ds, add_missing=True)

        expected_bounds = np.array(
            [
                ["2000-02-28T00", "2000-02-29T00"],
                ["2000-02-29T00", "2000-03-01T00"],
                ["2000-03-01T00", "2000-03-02T00"],
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(
            output.interval_bounds.values[2:5],
            expected_bounds,
        )

    def test_to_gregorian_preserves_gapped_bounds_for_inserted_leap_day(
        self,
    ) -> None:
        times = xr.date_range(
            start="2000-02-26 12:00",
            periods=6,
            freq="D",
            calendar="noleap",
            use_cftime=True,
        )
        bounds = np.array(
            [
                [
                    time - timedelta(minutes=30),
                    time + timedelta(minutes=30),
                ]
                for time in times
            ],
            dtype=object,
        )
        ds = xr.Dataset(
            {
                "tas": ("time", np.arange(6.0)),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": times},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_gregorian_calendar(ds, add_missing=True)

        expected_bounds = np.array(
            [
                ["2000-02-26T11:30", "2000-02-26T12:30"],
                ["2000-02-27T11:30", "2000-02-27T12:30"],
                ["2000-02-28T11:30", "2000-02-28T12:30"],
                ["2000-02-29T11:30", "2000-02-29T12:30"],
                ["2000-03-01T11:30", "2000-03-01T12:30"],
                ["2000-03-02T11:30", "2000-03-02T12:30"],
                ["2000-03-03T11:30", "2000-03-03T12:30"],
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(
            output.interval_bounds.values,
            expected_bounds,
        )

    def test_to_gregorian_keeps_month_bounds_without_inserted_labels(
        self,
    ) -> None:
        times = xr.date_range(
            start="2000-01-01",
            periods=6,
            freq="MS",
            calendar="noleap",
            use_cftime=True,
        )
        bounds = np.array(
            [
                [
                    cftime.DatetimeNoLeap(2000, month, 1),
                    cftime.DatetimeNoLeap(2000, month + 1, 1),
                ]
                for month in range(1, 7)
            ],
            dtype=object,
        )
        ds = xr.Dataset(
            {
                "tas": ("time", np.arange(6.0)),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={"time": times},
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.to_gregorian_calendar(ds, add_missing=True)

        expected_bounds = np.array(
            [
                ["2000-01-01", "2000-02-01"],
                ["2000-02-01", "2000-03-01"],
                ["2000-03-01", "2000-04-01"],
                ["2000-04-01", "2000-05-01"],
                ["2000-05-01", "2000-06-01"],
                ["2000-06-01", "2000-07-01"],
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(
            output.interval_bounds.values,
            expected_bounds,
        )

    def test_single_time_label_can_have_bounds(self) -> None:
        ds = xr.Dataset(
            {"tas": ("time", [1.0])},
            coords={"time": np.array(["2001-01-01"], dtype="datetime64[ns]")},
        )

        output = timekit.set_time_bounds_from_time_labels(
            ds,
            frequency="1D",
        )

        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.array(
                [["2001-01-01", "2001-01-02"]],
                dtype="datetime64[ns]",
            ),
        )
        self.assertEqual(output.time.attrs["bounds"], "time_bnds")

    def test_resampling_labels_and_bounds_match_partial_month(self) -> None:
        dates = np.arange(
            np.datetime64("2024-01-15"),
            np.datetime64("2024-02-11"),
            dtype="datetime64[D]",
        ).astype("datetime64[ns]")
        daily_bounds = np.column_stack([dates, dates + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "pr": (
                    ("time", "lat", "lon"),
                    np.arange(1.0, len(dates) + 1)[:, None, None],
                    {"units": "mm", "cell_methods": "time: sum"},
                ),
                "interval_bounds": (("time", "bnds"), daily_bounds),
            },
            coords={
                "time": dates,
                "lat": ("lat", [50.0], {"units": "degrees_north"}),
                "lon": ("lon", [10.0], {"units": "degrees_east"}),
            },
        )
        ds.time.attrs["bounds"] = "interval_bounds"
        output = timekit.resample_datetimes(
            ds,
            how="sum",
            frequency="MS",
            data_frequency="D",
        )

        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]"),
        )
        np.testing.assert_array_equal(
            output.interval_bounds.values,
            np.array(
                [
                    ["2024-01-01", "2024-02-01"],
                    ["2024-02-01", "2024-03-01"],
                ],
                dtype="datetime64[ns]",
            ),
        )
        self.assertEqual(output.time.attrs["bounds"], "interval_bounds")

    def test_sum_integrates_rate_using_custom_time_bounds(self) -> None:
        times = np.array(
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            dtype="datetime64[ns]",
        )
        bounds = np.column_stack([times, times + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "pr": (
                    ("time", "lat", "lon"),
                    np.full((3, 1, 1), 1e-5),
                    {"units": "mm/s", "cell_methods": "time: mean"},
                ),
                "interval_bounds": (("time", "bnds"), bounds),
            },
            coords={
                "time": times,
                "lat": ("lat", [50.0], {"units": "degrees_north"}),
                "lon": ("lon", [10.0], {"units": "degrees_east"}),
            },
        )
        ds.time.attrs["bounds"] = "interval_bounds"

        output = timekit.resample_datetimes(
            ds,
            how="sum",
            frequency="3D",
            data_frequency="D",
        )

        np.testing.assert_allclose(output.pr.values, [[[2.592]]])
        self.assertIn(output.pr.attrs["units"], {"mm", "millimeter"})

    def test_resampling_cftime_labels_and_bounds_match(self) -> None:
        dates = xr.date_range(
            start="2001-01-15",
            end="2001-02-10",
            freq="D",
            calendar="360_day",
            use_cftime=True,
        )
        ds = xr.Dataset(
            {
                "pr": (
                    ("time", "lat", "lon"),
                    np.ones((len(dates), 1, 1)),
                    {"units": "mm", "cell_methods": "time: sum"},
                )
            },
            coords={
                "time": dates,
                "lat": ("lat", [50.0], {"units": "degrees_north"}),
                "lon": ("lon", [10.0], {"units": "degrees_east"}),
            },
        )

        output = timekit.resample_datetimes(
            ds,
            how="sum",
            frequency="MS",
            data_frequency="D",
        )

        expected_bounds = xr.date_range(
            start="2001-01-01",
            periods=3,
            freq="MS",
            calendar="360_day",
            use_cftime=True,
        )
        np.testing.assert_array_equal(output.time.values, expected_bounds[:2])
        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.stack([expected_bounds[:2], expected_bounds[1:]], axis=1),
        )

    def test_month_end_resampling_uses_bin_edges_for_bounds(self) -> None:
        dates = np.arange(
            np.datetime64("2024-01-01"),
            np.datetime64("2024-03-01"),
            dtype="datetime64[D]",
        ).astype("datetime64[ns]")
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    np.ones(len(dates)),
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": dates},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="ME",
            data_frequency="D",
        )

        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]"),
        )
        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.array(
                [
                    ["2024-01-01", "2024-02-01"],
                    ["2024-02-01", "2024-03-01"],
                ],
                dtype="datetime64[ns]",
            ),
        )

    def test_two_month_end_resampling_uses_full_frequency_bounds(self) -> None:
        dates = np.arange(
            np.datetime64("2024-01-01"),
            np.datetime64("2024-05-01"),
            dtype="datetime64[D]",
        ).astype("datetime64[ns]")
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    np.ones(len(dates)),
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": dates},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2ME",
            data_frequency="D",
        )

        self.assertEqual(
            output.time.values[1], np.datetime64("2024-02-01T00:00:00")
        )
        np.testing.assert_array_equal(
            output.time_bnds.values[1],
            np.array(
                ["2024-02-01", "2024-04-01"],
                dtype="datetime64[ns]",
            ),
        )

    def test_month_end_resampling_preserves_cftime_datetime_types(self) -> None:
        for calendar, days_in_february in [
            ("julian", 29),
            ("standard", 28),
            ("proleptic_gregorian", 28),
        ]:
            with self.subTest(calendar=calendar):
                times = xr.date_range(
                    start="1900-02-01",
                    periods=days_in_february,
                    freq="D",
                    calendar=calendar,
                    use_cftime=True,
                )
                bounds = np.array(
                    [[time, time + timedelta(days=1)] for time in times],
                    dtype=object,
                )
                ds = xr.Dataset(
                    {
                        "tas": (
                            "time",
                            np.ones(days_in_february),
                            {"units": "K", "cell_methods": "time: point"},
                        ),
                        "interval_bounds": (("time", "bnds"), bounds),
                    },
                    coords={"time": times},
                )
                ds.time.attrs["bounds"] = "interval_bounds"
                intervals = meta.get_time_intervals(ds)
                np.testing.assert_array_equal(
                    intervals.interval.values,
                    np.full(days_in_february, 86400.0),
                )

                output = timekit.resample_datetimes(
                    ds,
                    how="mean",
                    frequency="ME",
                    data_frequency="D",
                )

                self.assertIsInstance(output.indexes["time"], xr.CFTimeIndex)
                self.assertEqual(output.sizes["time"], 1)
                self.assertIs(type(output.time.values[0]), type(times[0]))
                self.assertEqual(output.time.values[0], times[0])
                self.assertIs(
                    type(output.interval_bounds.values[0, 0]), type(times[0])
                )
                np.testing.assert_array_equal(
                    output.interval_bounds.values,
                    np.array(
                        [[times[0], times[-1] + timedelta(days=1)]],
                        dtype=object,
                    ),
                )

    def test_single_record_resampling_keeps_one_lower_bound(self) -> None:
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [2.0],
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": np.array(["2024-01-15"], dtype="datetime64[ns]")},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="MS",
            data_frequency="D",
        )

        self.assertEqual(output.sizes["time"], 1)
        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2024-01-01"], dtype="datetime64[ns]"),
        )
        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.array([["2024-01-01", "2024-02-01"]], dtype="datetime64[ns]"),
        )


if __name__ == "__main__":
    unittest.main()
