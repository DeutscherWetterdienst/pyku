import unittest

import numpy as np

import xarray as xr
from pyku import meta, timekit


class TestTimeFrequency(unittest.TestCase):
    def test_warns_when_frequency_comes_from_metadata(self) -> None:
        ds = xr.Dataset(
            {"tas": ("time", [1.0])},
            coords={"time": np.array(["2001-01-01"], dtype="datetime64[ns]")},
            attrs={"frequency": "day"},
        )

        with self.assertLogs("pyku", level="WARNING") as log:
            frequency = meta.get_frequency(ds)

        self.assertEqual(frequency, "D")
        self.assertIn("time labels", log.output[0])
        self.assertIn("CMOR metadata", log.output[0])

    def test_warns_when_frequency_comes_from_time_bounds(self) -> None:
        ds = xr.Dataset(
            {
                "time_bnds": (
                    ("time", "bnds"),
                    np.array(
                        [["2001-01-01", "2001-01-02"]],
                        dtype="datetime64[ns]",
                    ),
                )
            },
            coords={"time": np.array(["2001-01-01"], dtype="datetime64[ns]")},
        )

        with self.assertLogs("pyku", level="WARNING") as log:
            frequency = meta.get_frequency(ds)

        self.assertEqual(frequency, "24h")
        self.assertIn("time bounds", log.output[0])

    def test_complete_resampling_uses_explicit_data_frequency(self) -> None:
        dates = np.array(
            ["2001-01-01", "2001-01-02"],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [1.0, 3.0],
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": dates},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            data_frequency="D",
            complete=True,
        )

        self.assertEqual(output.sizes["time"], 1)
        np.testing.assert_allclose(output.tas.values, [2.0])

    def test_complete_resampling_drops_incomplete_groups(self) -> None:
        dates = np.array(
            [
                "2001-01-01",
                "2001-01-03",
                "2001-01-04",
                "2001-01-05",
                "2001-01-06",
            ],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [1.0, 3.0, 4.0, 5.0, 6.0],
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": dates},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            data_frequency="D",
            complete=True,
        )

        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2001-01-03", "2001-01-05"], dtype="datetime64[ns]"),
        )
        np.testing.assert_allclose(output.tas.values, [3.5, 5.5])

    def test_complete_resampling_drops_interior_bin_with_time_bounds(
        self,
    ) -> None:
        dates = np.array(
            [
                "2001-01-01",
                "2001-01-02",
                "2001-01-03",
                "2001-01-05",
                "2001-01-06",
            ],
            dtype="datetime64[ns]",
        )
        bounds = np.column_stack([dates, dates + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [1.0, 2.0, 3.0, 5.0, 6.0],
                    {"units": "K", "cell_methods": "time: point"},
                ),
                "time_bnds": (("time", "bnds"), bounds),
            },
            coords={"time": dates},
        )
        ds.time.attrs["bounds"] = "time_bnds"

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            data_frequency="D",
            complete=True,
        )

        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2001-01-01", "2001-01-05"], dtype="datetime64[ns]"),
        )
        np.testing.assert_allclose(output.tas.values, [1.5, 5.5])
        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.array(
                [
                    ["2001-01-01", "2001-01-03"],
                    ["2001-01-05", "2001-01-07"],
                ],
                dtype="datetime64[ns]",
            ),
        )

    def test_complete_resampling_drops_interior_bin_without_time_bounds(
        self,
    ) -> None:
        dates = np.array(
            [
                "2001-01-01",
                "2001-01-02",
                "2001-01-03",
                "2001-01-05",
                "2001-01-06",
            ],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [1.0, 2.0, 3.0, 5.0, 6.0],
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": dates},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            data_frequency="D",
            complete=True,
        )

        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2001-01-01", "2001-01-05"], dtype="datetime64[ns]"),
        )
        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.array(
                [
                    ["2001-01-01", "2001-01-03"],
                    ["2001-01-05", "2001-01-07"],
                ],
                dtype="datetime64[ns]",
            ),
        )

    def test_complete_resampling_keeps_all_nan_bins(self) -> None:
        dates = np.array(
            [
                "2001-01-01",
                "2001-01-02",
                "2001-01-03",
                "2001-01-04",
            ],
            dtype="datetime64[ns]",
        )
        bounds = np.column_stack([dates, dates + np.timedelta64(1, "D")])
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [np.nan, np.nan, np.nan, np.nan],
                    {"units": "K", "cell_methods": "time: point"},
                ),
                "time_bnds": (("time", "bnds"), bounds),
            },
            coords={"time": dates},
        )
        ds.time.attrs["bounds"] = "time_bnds"

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            data_frequency="D",
            complete=True,
        )

        np.testing.assert_array_equal(
            output.time.values,
            np.array(["2001-01-01", "2001-01-03"], dtype="datetime64[ns]"),
        )
        self.assertTrue(np.isnan(output.tas.values).all())
        np.testing.assert_array_equal(
            output.time_bnds.values,
            np.array(
                [
                    ["2001-01-01", "2001-01-03"],
                    ["2001-01-03", "2001-01-05"],
                ],
                dtype="datetime64[ns]",
            ),
        )

    def test_complete_resampling_still_infers_frequency_when_omitted(
        self,
    ) -> None:
        dates = np.array(
            [
                "2001-01-01",
                "2001-01-02",
                "2001-01-03",
                "2001-01-04",
            ],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "tas": (
                    "time",
                    [1.0, 3.0, 5.0, 7.0],
                    {"units": "K", "cell_methods": "time: point"},
                )
            },
            coords={"time": dates},
        )

        output = timekit.resample_datetimes(
            ds,
            how="mean",
            frequency="2D",
            complete=True,
        )

        self.assertEqual(output.sizes["time"], 2)
        np.testing.assert_allclose(output.tas.values, [2.0, 6.0])


if __name__ == "__main__":
    unittest.main()
