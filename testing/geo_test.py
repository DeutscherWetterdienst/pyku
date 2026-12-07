import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyproj import CRS
from pyresample.geometry import AreaDefinition

import pyku
import xarray as xr
from pyku import geo, meta


def _crs_test_dataset(
    crs: CRS,
    latitude_offset: float = 0,
) -> xr.Dataset:
    """Build a small projected Dataset for CRS regression tests."""
    dataset = xr.Dataset(
        {
            "tas": (("y", "x"), np.ones((2, 2))),
            "custom_crs": xr.DataArray(0, attrs=crs.to_cf()),
        },
        coords={
            "x": xr.DataArray(
                [0.0, 1000.0],
                dims="x",
                attrs={"units": "m"},
            ),
            "y": xr.DataArray(
                [1000.0, 0.0],
                dims="y",
                attrs={"units": "m"},
            ),
            "lat": (
                ("y", "x"),
                [[50.0 + latitude_offset, 50.0], [51.0, 51.0]],
            ),
            "lon": (("y", "x"), [[7.0, 8.0], [7.0, 8.0]]),
        },
    )
    dataset["tas"].attrs["grid_mapping"] = "custom_crs"
    return dataset


def _small_area_dataset(area_name: str) -> xr.Dataset:
    base_area = geo.load_area_def(area_name)
    area = AreaDefinition(
        area_name,
        area_name,
        area_name,
        base_area.proj_dict,
        4,
        4,
        base_area.area_extent,
    )
    dataset = xr.Dataset(
        {"tas": (("y", "x"), np.ones((4, 4)))},
    )
    return geo.apply_georeferencing(dataset, area)


class TestGeoMethods(unittest.TestCase):
    ds = (
        pyku.resources.get_test_data("global_data")
        .pyku.wrap_longitudes()
        .pyku.sort_georeferencing()
        .compute()
    )

    def test_project_eur_11_rotated_pole(self):
        """Test projection to EUR-11 grid.

        Verifies that rotated_pole variable and rlat coordinate are generated
        correctly and that rlat contains degree units.
        """
        ds_proj = self.ds.pyku.project("EUR-11")

        self.assertIn("rotated_pole", ds_proj)
        self.assertIn("rlat", ds_proj.coords)
        self.assertEqual(ds_proj["rlat"].dims, ("rlat",))
        self.assertEqual(ds_proj["rlon"].dims, ("rlon",))
        self.assertEqual(ds_proj["lat"].dims, ("rlat", "rlon"))
        self.assertEqual(ds_proj["lon"].dims, ("rlat", "rlon"))

        rlat_units = str(ds_proj["rlat"].attrs.get("units", "")).lower()
        self.assertIn("degree", rlat_units)

    def test_project_updates_cordex_domain(self):
        """The CORDEX domain describes the target projection."""

        source = self.ds.assign_attrs(CORDEX_domain="source-domain")
        projected = source.pyku.project("EUR-11")

        self.assertEqual(projected.attrs["CORDEX_domain"], "EUR-11")

    def test_round_spatial_coordinates(self):
        """Test round_spatial_coordinates on projected dataset coordinates.

        Verifies that floating-point coordinate precision drift is cleaned
        across both 1D/2D geographic and projected coordinates.
        """

        projected = self.ds.pyku.project("HYR-LAEA-5")

        rounded = projected.pyku.round_spatial_coordinates()

        self.assertEqual(projected.sizes, rounded.sizes)
        self.assertEqual(projected.coords.keys(), rounded.coords.keys())

        orig_val = float(projected["lon"].values[0, 0])
        round_val = float(rounded["lon"].values[0, 0])

        self.assertNotEqual(orig_val, round_val)
        self.assertAlmostEqual(orig_val, round_val, places=5)
        self.assertEqual(round_val, round(orig_val, 6))

    def test_apply_georeferencing_regular_grid(self):
        """
        Test apply_georeferencing on valid, unbroken regular grid data.

        Verifies compatibility with 1D geographic (lat/lon) grids,
        where projection dimensions (y/x) align directly with lat/lon.
        """

        regular = pyku.resources.get_test_data("air_temperature")
        regular_grid = (
            regular.pyku.sort_georeferencing()
            .pyku.wrap_longitudes()
            .pyku.get_area_def()
        )

        repaired = regular.pyku.apply_georeferencing(regular_grid)

        self.assertIn("lat", repaired.coords)
        self.assertIn("lon", repaired.coords)
        self.assertEqual(repaired["lat"].dims, ("lat",))
        self.assertEqual(repaired["lon"].dims, ("lon",))

    def test_apply_georeferencing_preserves_regular_grid_dimensions(
        self,
    ) -> None:
        target_crs = CRS.from_epsg(4326)
        target_area = AreaDefinition(
            "geographic",
            "geographic",
            "geographic",
            target_crs.to_dict(),
            2,
            2,
            (-180, -90, 180, 90),
        )
        layouts = (
            xr.Dataset(
                {"tas": (("y", "x"), np.ones((2, 2)))},
                coords={
                    "y": ("y", [1.0, -1.0]),
                    "x": ("x", [0.0, 180.0]),
                    "lat": ("y", [1.0, -1.0]),
                    "lon": ("x", [0.0, 180.0]),
                },
            ),
            xr.Dataset(
                {"tas": (("lat", "lon"), np.ones((2, 2)))},
                coords={
                    "lat": ("lat", [1.0, -1.0]),
                    "lon": ("lon", [0.0, 180.0]),
                },
            ),
        )

        for source in layouts:
            with self.subTest(source_dims=source["tas"].dims):
                result = geo.apply_georeferencing(source, target_area)

                self.assertEqual(result["tas"].dims, source["tas"].dims)
                self.assertEqual(result["lat"].dims, (source["tas"].dims[0],))
                self.assertEqual(result["lon"].dims, (source["tas"].dims[1],))

                recovered_area = geo.get_area_def(result)
                self.assertTrue(
                    recovered_area.crs.equals(
                        target_crs,
                        ignore_axis_order=True,
                    )
                )
                np.testing.assert_allclose(
                    recovered_area.area_extent,
                    target_area.area_extent,
                )

                selected = geo.select_area_extent(result)
                self.assertEqual(selected["tas"].dims, source["tas"].dims)
                self.assertEqual(selected.sizes, result.sizes)

    def test_apply_georeferencing_projected_target_from_regular_grid(
        self,
    ) -> None:
        source = xr.Dataset(
            {
                "tas": (
                    ("lat", "lon"),
                    np.arange(4, dtype=float).reshape(2, 2),
                )
            },
            coords={
                "lat": ("lat", [1.0, -1.0]),
                "lon": ("lon", [0.0, 1.0]),
            },
        )
        target_crs = CRS.from_epsg(3857)
        target_area = AreaDefinition(
            "projected",
            "projected",
            "projected",
            target_crs.to_dict(),
            2,
            2,
            (0, 0, 2000, 2000),
        )

        result = geo.apply_georeferencing(source, target_area)

        self.assertEqual(result["tas"].dims, ("lat", "lon"))
        self.assertEqual(result["y"].dims, ("lat",))
        self.assertEqual(result["x"].dims, ("lon",))
        self.assertEqual(result["lat"].dims, ("lat", "lon"))
        self.assertEqual(result["lon"].dims, ("lat", "lon"))

        recovered_area = geo.get_area_def(result)
        self.assertTrue(recovered_area.crs.equals(target_crs))
        np.testing.assert_allclose(
            recovered_area.area_extent,
            target_area.area_extent,
        )

        lower_left_lon, lower_left_lat, upper_right_lon, upper_right_lat = (
            recovered_area.area_extent_ll
        )
        selected = geo.select_area_extent(
            result,
            lower_left_lat=lower_left_lat,
            lower_left_lon=lower_left_lon,
            upper_right_lat=upper_right_lat,
            upper_right_lon=upper_right_lon,
        )
        self.assertEqual(selected["tas"].dims, ("lat", "lon"))
        self.assertEqual(selected.sizes, result.sizes)

        source_snapshot = result.copy(deep=True)
        projected = geo.project(
            result,
            target_area,
            method="nearest_neighbor",
        )
        self.assertEqual(projected["tas"].dims, ("y", "x"))
        np.testing.assert_array_equal(projected["tas"], result["tas"])
        np.testing.assert_allclose(projected["y"], result["y"])
        np.testing.assert_allclose(projected["x"], result["x"])
        xr.testing.assert_identical(result, source_snapshot)

    def test_project_resizes_grid_with_labeled_spatial_dimensions(
        self,
    ) -> None:
        source_area = AreaDefinition(
            "source",
            "source",
            "source",
            CRS.from_epsg(3857).to_dict(),
            2,
            2,
            (-1000, -1000, 1000, 1000),
        )
        source_y, source_x, source_lons, source_lats = (
            geo._get_target_grid_coordinates(source_area)
        )
        source = xr.Dataset(
            {
                "tas": (
                    ("time", "row", "col"),
                    np.arange(8, dtype=float).reshape(2, 2, 2),
                )
            },
            coords={
                "time": np.array(
                    ["2000-01-01", "2000-01-02"],
                    dtype="datetime64[D]",
                ),
                "row": [10, 20],
                "col": [30, 40],
                "y": ("row", source_y),
                "x": ("col", source_x),
                "lat": (("row", "col"), source_lats),
                "lon": (("row", "col"), source_lons),
            },
        )
        source = geo.apply_georeferencing(source, source_area)
        target_area = AreaDefinition(
            "target",
            "target",
            "target",
            CRS.from_epsg(3857).to_dict(),
            3,
            3,
            (-1000, -1000, 1000, 1000),
        )
        source_snapshot = source.copy(deep=True)

        projected = geo.project(
            source,
            target_area,
            method="nearest_neighbor",
        )

        self.assertEqual(projected["tas"].dims, ("time", "y", "x"))
        self.assertEqual(projected.sizes["time"], 2)
        self.assertEqual(projected.sizes["y"], 3)
        self.assertEqual(projected.sizes["x"], 3)
        xr.testing.assert_identical(projected["time"], source["time"])
        self.assertNotIn("row", projected.coords)
        self.assertNotIn("col", projected.coords)
        xr.testing.assert_identical(source, source_snapshot)

    def test_project_preserves_swath_order_for_transposed_variables(
        self,
    ) -> None:
        area = AreaDefinition(
            "source",
            "source",
            "source",
            CRS.from_epsg(3857).to_dict(),
            3,
            2,
            (-3000, -2000, 3000, 2000),
        )
        values = np.arange(6, dtype=float).reshape(2, 3)
        source = geo.apply_georeferencing(
            xr.Dataset({"tas": (("y", "x"), values)}),
            area,
        )
        transposed = source.assign(
            tas=source["tas"].transpose("x", "y").variable,
        )
        dataset_transposed = source.transpose("x", "y")

        projected = geo.project(source, area)
        projected_transposed = geo.project(transposed, area)
        projected_dataset_transposed = geo.project(dataset_transposed, area)

        self.assertEqual(projected["tas"].dims, ("y", "x"))
        self.assertEqual(projected_transposed["tas"].dims, ("y", "x"))
        self.assertEqual(
            projected_dataset_transposed["tas"].dims,
            ("y", "x"),
        )
        np.testing.assert_array_equal(projected["tas"], values)
        np.testing.assert_array_equal(projected_transposed["tas"], values)
        np.testing.assert_array_equal(
            projected_dataset_transposed["tas"],
            values,
        )

    def test_project_preserves_unstructured_swath_order(self) -> None:
        source = xr.Dataset(
            {
                "tas": (
                    ("time", "cell"),
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                )
            },
            coords={
                "time": [0, 1],
                "clat": ("cell", [0.5, 0.0, -0.5]),
                "clon": ("cell", [-0.5, 0.0, 0.5]),
            },
        )
        area = AreaDefinition(
            "target",
            "target",
            "target",
            CRS.from_epsg(4326).to_dict(),
            2,
            2,
            (-1, -1, 1, 1),
        )
        transposed = source.assign(
            tas=source["tas"].transpose("cell", "time").variable,
        )

        projected = geo.project(source, area)
        projected_transposed = geo.project(transposed, area)

        self.assertEqual(projected["tas"].dims, ("time", "y", "x"))
        self.assertEqual(
            projected_transposed["tas"].dims,
            ("time", "y", "x"),
        )
        np.testing.assert_array_equal(
            projected_transposed["tas"],
            projected["tas"],
        )

    def test_select_area_extent_sorts_an_unordered_y_axis(self) -> None:
        source = xr.Dataset(
            {"tas": (("y", "x"), np.ones((3, 3)))},
        )
        target_crs = CRS.from_epsg(3857)
        target_area = AreaDefinition(
            "projected",
            "projected",
            "projected",
            target_crs.to_dict(),
            3,
            3,
            (-3000, -3000, 3000, 3000),
        )
        georeferenced = geo.apply_georeferencing(source, target_area)
        unordered = georeferenced.isel(y=[1, 2, 0])

        selected = geo.select_area_extent(
            unordered,
            lower_left_lat=-0.02,
            lower_left_lon=-0.02,
            upper_right_lat=0.02,
            upper_right_lon=0.02,
        )

        np.testing.assert_array_equal(selected["y"], [-2000, 0, 2000])
        self.assertEqual(selected.sizes["y"], 3)

    def test_area_weights_require_bounds_dimension(self) -> None:
        dataset = _small_area_dataset("HYR-LAEA-5")
        bounds = dataset.assign(
            lat_bounds=(
                ("y", "x", "vertices"),
                np.zeros((4, 4, 2)),
            ),
            lon_bounds=(
                ("y", "x", "vertices"),
                np.zeros((4, 4, 2)),
            ),
        )

        with patch("pyku.geo.set_latlon_bounds", return_value=bounds):
            with self.assertRaisesRegex(ValueError, "need a bounds dim"):
                geo.set_spatial_weights(dataset)

    def test_apply_georeferencing_projected_broken(self):
        """
        Test apply_georeferencing on a dataset with missing spatial metadata.

        Intentionally breaks the projection and spatial coordinates of a
        dataset to verify that correct georeferencing is successfully restored.
        """

        target_area = "HYR-LAEA-5"
        projected = self.ds.pyku.project(target_area)

        # Break georeferencing by removing spatial/CRS variables
        broken = projected.drop_vars(["crs", "y", "x"], errors="ignore")

        repaired = geo.apply_georeferencing(broken, target_area)

        self.assertIn("y", repaired.coords)
        self.assertIn("x", repaired.coords)
        self.assertIn("lat", repaired.coords)
        self.assertIn("lon", repaired.coords)
        self.assertEqual(repaired["y"].dims, ("y",))
        self.assertEqual(repaired["x"].dims, ("x",))
        self.assertEqual(repaired["lat"].ndim, 2)
        self.assertEqual(repaired["lon"].ndim, 2)
        self.assertEqual(repaired["lat"].dims, ("y", "x"))
        self.assertEqual(repaired["lon"].dims, ("y", "x"))

    def test_apply_georeferencing_replaces_custom_source_crs(self) -> None:
        source_crs = CRS.from_epsg(3857)
        target_crs = CRS.from_epsg(32632)
        dataset = _crs_test_dataset(source_crs)
        dataset["other_crs"] = xr.DataArray(
            0,
            attrs=CRS.from_epsg(4326).to_cf(),
        )
        dataset["latitude_bounds"] = (
            ("y", "x", "bounds"),
            np.zeros((2, 2, 2)),
        )
        dataset = dataset.assign_coords(
            longitude_bounds=(
                ("y", "x", "bounds"),
                np.zeros((2, 2, 2)),
            )
        )
        dataset["tas"].encoding["grid_mapping"] = "custom_crs"
        target_area = AreaDefinition(
            "target",
            "target",
            "target",
            target_crs.to_dict(),
            2,
            2,
            (0, 0, 2000, 2000),
        )

        result = geo.apply_georeferencing(dataset, target_area)

        target_crs_name = meta.get_crs_varname(result)
        self.assertIsNotNone(target_crs_name)
        self.assertEqual(result["tas"].attrs["grid_mapping"], target_crs_name)
        self.assertNotIn("custom_crs", result.variables)
        self.assertIn("other_crs", result.variables)
        self.assertNotIn("latitude_bounds", result.variables)
        self.assertNotIn("longitude_bounds", result.variables)
        self.assertNotIn("grid_mapping", result["tas"].encoding)
        self.assertTrue(
            CRS.from_cf(result[target_crs_name].attrs).equals(target_crs)
        )
        self.assertTrue(geo.get_area_def(result).crs.equals(target_crs))

    def test_apply_georeferencing_missing_and_partial_coordinates(
        self,
    ) -> None:
        """Rebuild all spatial coordinates when some are missing."""

        target_area = "HYR-LAEA-5"
        projected = self.ds.pyku.project(target_area)

        for missing_coords in (
            ["crs", "y", "x", "lat", "lon"],
            ["lat"],
            ["lon"],
            ["lat", "lon"],
            ["x", "lon"],
        ):
            with self.subTest(missing_coords=missing_coords):
                broken = projected.drop_vars(
                    missing_coords,
                    errors="ignore",
                )
                repaired = geo.apply_georeferencing(broken, target_area)

                for coord_name in ("y", "x", "lat", "lon"):
                    xr.testing.assert_allclose(
                        repaired[coord_name],
                        projected[coord_name],
                    )

    def test_get_crs_varname_follows_custom_grid_mapping(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))

        self.assertEqual(meta.get_crs_varname(dataset), "custom_crs")

    def test_get_crs_varname_reads_decoded_grid_mapping_encoding(
        self,
    ) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(32632))
        dataset["x"].attrs["standard_name"] = "projection_x_coordinate"
        dataset["y"].attrs["standard_name"] = "projection_y_coordinate"
        dataset["other_crs"] = xr.DataArray(
            0,
            attrs=CRS.from_epsg(4326).to_cf(),
        )
        decoded = xr.decode_cf(dataset, decode_coords="all")

        self.assertEqual(meta.get_crs_varname(decoded), "custom_crs")
        area_def = geo._get_area_def_from_crs_cf(decoded)

        self.assertIsNotNone(area_def)
        self.assertTrue(area_def.crs.equals(CRS.from_epsg(32632)))
        self.assertNotIn("grid_mapping", decoded["tas"].attrs)
        self.assertEqual(
            decoded["tas"].encoding["grid_mapping"],
            "custom_crs",
        )

    def test_get_crs_varname_parses_expanded_grid_mapping(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        dataset["tas"].attrs["grid_mapping"] = "custom_crs: x y"

        self.assertEqual(meta.get_crs_varname(dataset), "custom_crs")

    def test_get_crs_varname_rejects_ambiguous_expanded_grid_mapping(
        self,
    ) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        dataset["other_crs"] = xr.DataArray(
            0,
            attrs=CRS.from_epsg(4326).to_cf(),
        )
        dataset["tas"].attrs["grid_mapping"] = (
            "custom_crs: x y other_crs: lat lon"
        )

        with self.assertLogs("pyku", level="WARNING"):
            crs_varname = meta.get_crs_varname(dataset)

        self.assertIsNone(crs_varname)

    def test_area_at_true_scale_preserves_projection_results(self) -> None:
        expected_areas = {
            "EUR-11": 1642118412935.4812,
            "world_360x180": 59521027889481.81,
            "DWD_RADOLAN_900x900": 1828573794515.125,
            "HOSTRADA-1": 42209187954.07756,
            "HYR-LAEA-5": 88711944243.01398,
        }

        for area_name, expected_area in expected_areas.items():
            with self.subTest(area_name=area_name):
                actual_area = geo.get_area_at_true_scale(
                    _small_area_dataset(area_name)
                )

                self.assertAlmostEqual(
                    actual_area / expected_area,
                    1.0,
                    places=8,
                )

    def test_area_at_true_scale_preserves_longitude_latitude_result(
        self,
    ) -> None:
        dataset = xr.Dataset(
            {"tas": (("y", "x"), np.ones((4, 4)))},
            coords={
                "x": xr.DataArray(
                    [-1.5, -0.5, 0.5, 1.5],
                    dims="x",
                    attrs={
                        "standard_name": "projection_x_coordinate",
                        "units": "degrees_east",
                    },
                ),
                "y": xr.DataArray(
                    [1.5, 0.5, -0.5, -1.5],
                    dims="y",
                    attrs={
                        "standard_name": "projection_y_coordinate",
                        "units": "degrees_north",
                    },
                ),
            },
        )
        area = SimpleNamespace(
            proj_dict={"proj": "longlat"},
            proj_str="+proj=longlat +datum=WGS84 +no_defs",
        )

        with patch.object(geo, "get_area_def", return_value=area):
            actual_area = geo.get_area_at_true_scale(dataset)

        self.assertAlmostEqual(
            actual_area / 12309234582.502956,
            1.0,
            places=8,
        )

    def test_align_rejects_incompatible_crs(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(32632))

        with self.assertRaisesRegex(ValueError, "CRSs are not equivalent"):
            geo.align_georeferencing(dataset, reference)

    def test_align_rejects_incompatible_coordinate_units(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(3857))
        reference["x"].attrs["units"] = "km"

        with self.assertRaisesRegex(ValueError, "coordinate units"):
            geo.align_georeferencing(dataset, reference)

    def test_align_accepts_configured_unit_aliases(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(3857))
        dataset["x"].attrs["units"] = "meter"
        reference["x"].attrs["units"] = "metres"

        aligned = geo.align_georeferencing(dataset, reference)

        xr.testing.assert_equal(aligned["lat"], reference["lat"])

    def test_align_uses_canonical_units_for_default_tolerance(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(3857))
        reference = reference.assign_coords(x=reference["x"] + 1)
        reference["x"].attrs["units"] = "metres"

        aligned = geo.align_georeferencing(dataset, reference)

        xr.testing.assert_equal(aligned["x"], reference["x"])

    def test_align_rejects_different_projection_dimension_names(
        self,
    ) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857)).rename(
            {"y": "Y", "x": "X"}
        )
        reference = _crs_test_dataset(CRS.from_epsg(3857))
        source_x = dataset["X"].copy()
        source_lat_dims = dataset["lat"].dims
        reference_x = reference["x"].copy()
        reference_lat_dims = reference["lat"].dims

        with self.assertRaisesRegex(
            ValueError,
            "Spatial coordinate dimensions must match",
        ):
            geo.align_georeferencing(dataset, reference)

        xr.testing.assert_equal(dataset["X"], source_x)
        xr.testing.assert_equal(reference["x"], reference_x)
        self.assertEqual(dataset["tas"].dims, ("Y", "X"))
        self.assertEqual(dataset["lat"].dims, source_lat_dims)
        self.assertEqual(reference["tas"].dims, ("y", "x"))
        self.assertEqual(reference["lat"].dims, reference_lat_dims)

    def test_align_rejects_incompatible_geographic_coordinate_units(
        self,
    ) -> None:
        for source_units, reference_units in (
            ("radian", "degrees_north"),
            ("radian", "radian"),
        ):
            with self.subTest(
                source_units=source_units,
                reference_units=reference_units,
            ):
                dataset = _crs_test_dataset(CRS.from_epsg(3857))
                reference = _crs_test_dataset(CRS.from_epsg(3857))
                dataset["lat"].attrs["units"] = source_units
                reference["lat"].attrs["units"] = reference_units

                with self.assertRaisesRegex(
                    ValueError,
                    "Geographic coordinate units must be compatible degrees",
                ):
                    geo.align_georeferencing(dataset, reference)

    def test_align_rejects_unsupported_projected_units(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(3857))
        dataset["x"].attrs["units"] = "km"
        reference["x"].attrs["units"] = "km"

        with self.assertRaisesRegex(NotImplementedError, "only supported"):
            geo.align_georeferencing(dataset, reference)

    def test_align_rejects_projected_crs_with_non_meter_axes(self) -> None:
        crs = CRS.from_epsg(2263)
        dataset = _crs_test_dataset(crs)
        reference = _crs_test_dataset(crs)

        with self.assertRaisesRegex(NotImplementedError, "only supported"):
            geo.align_georeferencing(dataset, reference)

    def test_align_rejects_mismatched_geographic_coordinates(self) -> None:
        dataset = _crs_test_dataset(
            CRS.from_epsg(3857),
            latitude_offset=0.1,
        )
        reference = _crs_test_dataset(CRS.from_epsg(3857))

        with self.assertRaisesRegex(ValueError, "Geographic coordinates"):
            geo.align_georeferencing(dataset, reference)

    def test_align_accepts_equivalent_crs(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(3857))

        aligned = geo.align_georeferencing(dataset, reference)

        xr.testing.assert_equal(aligned["lat"], reference["lat"])
        xr.testing.assert_equal(aligned["lon"], reference["lon"])

    def test_align_compares_longitudes_circularly(self) -> None:
        dataset = _crs_test_dataset(CRS.from_epsg(3857))
        reference = _crs_test_dataset(CRS.from_epsg(3857))
        dataset["lon"] = dataset["lon"] + 360

        aligned = geo.align_georeferencing(dataset, reference)

        xr.testing.assert_equal(aligned["lon"], reference["lon"])

    def test_longitude_wrapping_and_sorting_do_not_mutate_input_or_options(
        self,
    ) -> None:
        dataset = xr.Dataset(
            {
                "tas": (
                    ("lat", "lon"),
                    [[10.0, 20.0], [30.0, 40.0]],
                    {"units": "K"},
                )
            },
            coords={
                "lat": xr.DataArray(
                    [0.0, 1.0],
                    dims="lat",
                    attrs={"units": "degrees_north"},
                ),
                "lon": xr.DataArray(
                    [0.0, 270.0],
                    dims="lon",
                    attrs={"units": "degrees_east"},
                ),
            },
            attrs={"source": "test"},
        )
        original = dataset.copy(deep=True)
        original_keep_attrs = xr.get_options()["keep_attrs"]

        with xr.set_options(keep_attrs=not original_keep_attrs):
            wrapped = geo.wrap_longitudes(dataset)
            sorted_dataset = geo.sort_georeferencing(dataset)

            self.assertEqual(
                xr.get_options()["keep_attrs"],
                not original_keep_attrs,
            )

        self.assertEqual(xr.get_options()["keep_attrs"], original_keep_attrs)
        xr.testing.assert_identical(dataset, original)
        np.testing.assert_array_equal(wrapped["lon"], [-90.0, 0.0])
        np.testing.assert_array_equal(
            wrapped["tas"], [[20.0, 10.0], [40.0, 30.0]]
        )
        self.assertTrue(geo.are_longitudes_wrapped(wrapped))
        xr.testing.assert_identical(
            sorted_dataset,
            original.sortby("lon").sortby("lat", ascending=False),
        )

    def test_are_longitudes_wrapped_uses_half_open_range(self) -> None:
        included_boundary = xr.Dataset(coords={"lon": ("lon", [-180.0, 179.0])})
        excluded_boundary = xr.Dataset(coords={"lon": ("lon", [180.0])})

        self.assertTrue(geo.are_longitudes_wrapped(included_boundary))
        self.assertFalse(geo.are_longitudes_wrapped(excluded_boundary))

    def test_area_def_uses_single_crs_without_grid_mapping(self) -> None:
        dataset = pyku.resources.get_test_data("hyras").copy()
        crs_varname = meta.get_crs_varname(dataset)
        for name in dataset.data_vars:
            attrs = dict(dataset[name].attrs)
            attrs.pop("grid_mapping", None)
            dataset[name].attrs = attrs

        with self.assertLogs("pyku", level="WARNING"):
            area_def = geo._get_area_def_from_crs_cf(dataset)

        self.assertIsNotNone(area_def)
        self.assertTrue(
            area_def.crs.equals(CRS.from_cf(dataset[crs_varname].attrs))
        )
        self.assertNotIn("grid_mapping", dataset["tas"].attrs)

    def test_area_def_returns_cf_before_malformed_proj_metadata(
        self,
    ) -> None:
        dataset = xr.Dataset(
            {"tas": (("y", "x"), np.ones((2, 3)))},
            coords={
                "x": xr.DataArray(
                    [7.0, 8.0, 9.0],
                    dims="x",
                    attrs={
                        "standard_name": "longitude",
                        "units": "degrees_east",
                    },
                ),
                "y": xr.DataArray(
                    [50.0, 51.0],
                    dims="y",
                    attrs={
                        "standard_name": "latitude",
                        "units": "degrees_north",
                    },
                ),
                "lat": (
                    ("y", "x"),
                    [[50.0, 50.0, 50.0], [51.0, 51.0, 51.0]],
                ),
                "lon": (
                    ("y", "x"),
                    [[7.0, 8.0, 9.0], [7.0, 8.0, 9.0]],
                ),
            },
        )
        dataset["crs"] = xr.DataArray(
            0,
            attrs={
                **CRS.from_epsg(4326).to_cf(),
                "proj4": "broken",
            },
        )
        dataset["tas"].attrs["grid_mapping"] = "crs"

        with (
            patch.object(
                geo,
                "_get_area_def_from_crs_proj_str",
                side_effect=AssertionError("PROJ fallback should not run"),
            ),
            patch.object(
                geo,
                "_get_area_def_from_global_attrs",
                side_effect=AssertionError("global fallback should not run"),
            ),
        ):
            area_def = geo.get_area_def(dataset)

        self.assertEqual(area_def.shape, (2, 3))
        self.assertTrue(area_def.crs.equals(CRS.from_epsg(4326)))

    def test_area_def_falls_back_to_proj_after_invalid_cf_metadata(
        self,
    ) -> None:
        dataset = xr.Dataset(
            {"tas": (("y", "x"), np.ones((2, 3)))},
            coords={
                "x": xr.DataArray(
                    [0.0, 1000.0, 2000.0],
                    dims="x",
                    attrs={
                        "standard_name": "projection_x_coordinate",
                        "units": "m",
                    },
                ),
                "y": xr.DataArray(
                    [1000.0, 0.0],
                    dims="y",
                    attrs={
                        "standard_name": "projection_y_coordinate",
                        "units": "m",
                    },
                ),
                "lat": (("y", "x"), np.full((2, 3), 50.0)),
                "lon": (
                    ("y", "x"),
                    [[7.0, 8.0, 9.0], [7.0, 8.0, 9.0]],
                ),
            },
        )
        dataset["crs"] = xr.DataArray(
            0,
            attrs={
                "grid_mapping_name": "mercator",
                "crs_wkt": "broken",
                "proj4": "EPSG:3857",
            },
        )
        dataset["tas"].attrs["grid_mapping"] = "crs"

        area_def = geo.get_area_def(dataset)

        self.assertEqual(area_def.shape, (2, 3))
        self.assertTrue(area_def.crs.equals(CRS.from_epsg(3857)))

    def test_default_methods(self):
        """
        Test default projection methods.
        """

        _ = self.ds.pyku.project(area_def="HYR-LAEA-5")
        _ = self.ds.pyku.project(
            area_def="HYR-LAEA-5", method="nearest_neighbor"
        )
        _ = self.ds.pyku.project(area_def="HYR-LAEA-5", method="bilinear")
        # _ = self.ds.pyku.project(
        #     area_def='HYR-LAEA-5',
        #     method='conservative'
        # )
        _ = self.ds.pyku.project(
            area_def="HYR-LAEA-5", method="idw", power_parameter=2
        )

    def test_pyresample_methods(self):
        """
        Test pyresample projection methods.
        """

        _ = self.ds.pyku.project(
            area_def="HYR-LAEA-5", method="pyresample_nearest_neighbor"
        )
        _ = self.ds.pyku.project(
            area_def="HYR-LAEA-5", method="pyresample_bilinear"
        )
        _ = self.ds.pyku.project(
            area_def="HYR-LAEA-5", method="pyresample_idw", power_parameter=2
        )
        _ = self.ds.pyku.project(
            area_def="HYR-LAEA-5", method="pyresample_bilinear_swath_to_grid"
        )

    def test_project_keeps_xesmf_method_for_each_variable(self) -> None:
        source_area = AreaDefinition(
            "source",
            "source",
            "source",
            CRS.from_epsg(3857).to_dict(),
            2,
            2,
            (-1000, -1000, 1000, 1000),
        )
        source = xr.Dataset(
            {
                "first": (("y", "x"), np.ones((2, 2))),
                "second": (("y", "x"), np.full((2, 2), 2.0)),
            }
        )
        source = geo.apply_georeferencing(source, source_area)
        target_area = AreaDefinition(
            "target",
            "target",
            "target",
            CRS.from_epsg(3857).to_dict(),
            2,
            2,
            (-1000, -1000, 1000, 1000),
        )
        backend_methods = []

        class FakeRegridder:
            def __init__(
                self,
                source_grid: xr.Dataset,
                target_grid: xr.Dataset,
                method: str,
            ) -> None:
                backend_methods.append(method)
                self.target_grid = target_grid

            def __call__(
                self,
                dataset: xr.Dataset,
                keep_attrs: bool,
            ) -> xr.Dataset:
                return xr.Dataset(
                    {
                        name: (
                            ("y", "x"),
                            np.full(
                                (
                                    self.target_grid.sizes["y"],
                                    self.target_grid.sizes["x"],
                                ),
                                float(len(backend_methods)),
                            ),
                        )
                        for name in dataset.data_vars
                    }
                )

        fake_xesmf = SimpleNamespace(Regridder=FakeRegridder)
        with (
            patch.dict("sys.modules", {"xesmf": fake_xesmf}),
            patch.object(
                geo,
                "set_latlon_bounds",
                side_effect=lambda dataset: dataset,
            ) as set_bounds,
            patch.object(
                geo,
                "_get_target_grid_coordinates",
                wraps=geo._get_target_grid_coordinates,
            ) as get_target_coordinates,
        ):
            projected = geo.project(
                source,
                target_area,
                method="esmf_conservative",
            )

        get_target_coordinates.assert_called_once_with(target_area)
        target_bounds_calls = [
            call
            for call in set_bounds.call_args_list
            if not call.args[0].data_vars
        ]
        self.assertEqual(len(target_bounds_calls), 1)
        self.assertEqual(backend_methods, ["conservative", "conservative"])
        self.assertIn("first", projected)
        self.assertIn("second", projected)
        np.testing.assert_array_equal(
            projected["first"],
            np.ones((2, 2)),
        )
        np.testing.assert_array_equal(
            projected["second"],
            np.full((2, 2), 2.0),
        )

    # def test_pyresample_legacy_methods(self):
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='pyresample_bilinear_swath_to_grid_legacy'
    #     )
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='pyresample_bilinear_swath_to_swath_legacy'
    #     )
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='pyresample_nearest_neighbor_legacy'
    #     )

    # def test_esmf_methods(self):
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='esmf_conservative'
    #     )
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='esmf_conservative_normed'
    #     )
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='esmf_patch'
    #     )
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='esmf_nearest_s2d'
    #     )
    #     _ = self.ds.pyku.project(
    #         area_def='HYR-LAEA-5',
    #         method='esmf_nearest_d2s'
    #     )


if __name__ == "__main__":
    unittest.main()
