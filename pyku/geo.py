"""Functions for managing georeferencing.

Resources
---------
https://cordex.org/domains/
"""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    from pyproj import CRS
    from pyresample.geometry import AreaDefinition

    import xarray as xr

__all__ = ["list_standard_areas", "load_area_def"]

from pyku import PYKU_RESOURCES, logger

# Define projections which are deprecated. This should be removed in a later
# version of pyku

DEPRECATED_PROJECTIONS = {
    "HYR-1": "HYR-LCC-1",
    "HYR-2": "HYR-LCC-2",
    "HYR-3": "HYR-LCC-3",
    "HYR-5": "HYR-LCC-5",
    "HYR-125": "HYR-LCC-12.5",
    "HYR-50": "HYR-LCC-50",
    "HYR-100": "HYR-LCC-100",
    "GER-LAEA-3": "HYR-GER-LAEA-3",
    "GER-LAEA-5": "HYR-GER-LAEA-5",
    "germany_5km_laea": "HYR-GER-LAEA-5",
    "germany_50km_laea": "HYR-GER-LAEA-50",
    "hyras_5km_laea": "HYR-GER-LAEA-5",
}


def list_standard_areas() -> list[str]:
    """List the standard area definitions included with pyku.

    Returns
    -------
    list of str
        Names of the standard area definitions.

    Examples
    --------
    .. ipython::

       In [0]: import pyku.geo as geo
          ...: print(geo.list_standard_areas())
    """

    return list(PYKU_RESOURCES.get_keys("areas"))


def get_areas_cf_definitions() -> dict[str, Any]:
    """Get the CF-conformant area definitions included with pyku.

    Returns
    -------
    dict
        Area definitions containing CF metadata.

    Examples
    --------
    .. ipython::

       In [0]: import pyku.geo as geo
          ...: print(geo.get_areas_cf_definitions()['EUR-11']['crs_data'])
    """

    return PYKU_RESOURCES.load_resource("areas_cf")


def get_areas_definitions() -> dict[str, Any]:
    """Get all standard area definitions included with pyku.

    Returns
    -------
    dict
        Definitions of the standard areas.

    Examples
    --------
    .. ipython::

       In [0]: import pyku.geo as geo
          ...: geo.get_areas_definitions().keys()
    """

    return PYKU_RESOURCES.load_resource("areas")


def load_area_def(projection_name, area_file=None):
    """Load an area definition by name from an area configuration file.

    Parameters
    ----------
    projection_name : str
        Name of the area definition to load.
    area_file : str or os.PathLike, optional
        Configuration file containing the area definition. Defaults to pyku's
        bundled ``areas.yaml`` file.

    Returns
    -------
    pyresample.geometry.AreaDefinition
        Loaded area definition.

    Examples
    --------

        .. ipython::
           :okwarning:

           In [0]: import pyku.geo as geo
              ...: geo.load_area_def('HYR-LAEA-5')
    """

    import importlib
    import warnings

    from pyresample.area_config import load_area

    warnings.filterwarnings(
        "ignore",
        "You will likely lose important projection information",
        UserWarning,
    )

    if projection_name is None:
        raise ValueError("projection_name is None")

    if area_file is None:
        area_file = importlib.resources.files("pyku.etc") / "areas.yaml"

    area_def = load_area(area_file, projection_name)

    return area_def


def _get_dataset_crs(ds: xr.Dataset) -> CRS:
    """Build a pyproj CRS from a Dataset's CRS variable.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing CRS metadata.

    Returns
    -------
    pyproj.CRS
        Parsed coordinate reference system.

    Raises
    ------
    ValueError
        If the CRS variable or a usable CRS definition cannot be identified.
    """
    from pyproj import CRS

    from pyku import meta

    crs_varname = meta.get_crs_varname(ds)
    if crs_varname is None:
        raise ValueError("Could not identify a CRS variable in the Dataset.")

    attrs = ds[crs_varname].attrs
    try:
        return CRS.from_cf(attrs)
    except (KeyError, TypeError, ValueError):
        pass

    for attribute in ("crs_wkt", "spatial_ref", "proj4", "proj4_params"):
        definition = attrs.get(attribute)
        if definition is not None:
            try:
                return CRS.from_user_input(definition)
            except (TypeError, ValueError):
                continue

    raise ValueError(
        f"Could not construct a CRS from variable {crs_varname!r}."
    )


def _check_coordinate_units(
    ds: xr.Dataset,
    ref: xr.Dataset,
    x_name: str,
    y_name: str,
    x_name_ref: str,
    y_name_ref: str,
) -> None:
    """Require matching units for projection coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to align.
    ref : xarray.Dataset
        Reference Dataset.
    x_name, y_name : str
        Projection coordinate names in ``ds``.
    x_name_ref, y_name_ref : str
        Corresponding projection coordinate names in ``ref``.

    Raises
    ------
    ValueError
        If either pair of coordinate units differs.
    """
    for name, name_ref in (
        (x_name, x_name_ref),
        (y_name, y_name_ref),
    ):
        units = ds[name].attrs.get("units")
        reference_units = ref[name_ref].attrs.get("units")
        normalized_units = _normalize_coordinate_unit(units)
        normalized_reference_units = _normalize_coordinate_unit(reference_units)
        if normalized_units != normalized_reference_units:
            raise ValueError(
                "Projection coordinate units are incompatible: "
                f"{name!r} uses {units!r}, while {name_ref!r} uses "
                f"{reference_units!r}."
            )


def _normalize_coordinate_unit(units: object) -> str | None:
    """Normalize configured unit spellings to their canonical units.

    Parameters
    ----------
    units : object
        Unit value from a coordinate's attributes.

    Returns
    -------
    str or None
        Canonical unit spelling, or the normalized original value if it is
        not configured. Missing or empty values return None.
    """
    if not units:
        return None

    normalized_units = str(units).strip().lower()
    for coordinate_name in PYKU_RESOURCES.get_keys("coordinates"):
        coordinate = PYKU_RESOURCES.get_value(
            "coordinates",
            coordinate_name,
        )
        canonical_unit = coordinate["attrs"].get("units")
        if canonical_unit is None:
            continue
        canonical_unit = str(canonical_unit).strip().lower()
        unit_aliases = coordinate.get("unit_aliases", [])
        normalized_aliases = {
            str(alias).strip().lower() for alias in unit_aliases
        }
        if (
            normalized_units == canonical_unit
            or normalized_units in normalized_aliases
        ):
            return canonical_unit

    return normalized_units


def _wrap_longitude_degrees(longitudes: Any) -> Any:
    """Wrap longitude values to the interval ``[-180, 180)``.

    Parameters
    ----------
    longitudes : xarray.DataArray or numpy.ndarray
        Longitude values in degrees.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Wrapped longitude values with the input type preserved.
    """

    return (longitudes + 180) % 360 - 180


def _check_geographic_coordinates_match(
    ds: xr.Dataset,
    ref: xr.Dataset,
    lat_name: str,
    lon_name: str,
    lat_name_ref: str,
    lon_name_ref: str,
) -> None:
    """Reject geographic coordinates that differ beyond alignment tolerance.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset being aligned.
    ref : xarray.Dataset
        Reference Dataset.
    lat_name, lon_name : str
        Geographic coordinate names in ``ds``.
    lat_name_ref, lon_name_ref : str
        Geographic coordinate names in ``ref``.

    Raises
    ------
    ValueError
        If geographic coordinates differ materially.
    """

    import numpy as np

    latitude_difference = ds[lat_name].values - ref[lat_name_ref].values
    longitude_difference = _wrap_longitude_degrees(
        ds[lon_name].values - ref[lon_name_ref].values
    )
    if (
        latitude_difference.shape != ref[lat_name_ref].shape
        or longitude_difference.shape != ref[lon_name_ref].shape
        or not np.allclose(
            latitude_difference,
            0,
            rtol=0,
            atol=1e-3,
            equal_nan=True,
        )
        or not np.allclose(
            longitude_difference,
            0,
            rtol=0,
            atol=1e-3,
            equal_nan=True,
        )
    ):
        raise ValueError(
            "Geographic coordinates differ materially; refusing to replace "
            "them during georeferencing alignment."
        )


def _existing_spatial_dimension(
    ds: xr.Dataset,
    coordinate_name: str | None,
    axis_name: str | None,
    fallback_names: tuple[str | None, ...],
    default_name: str,
) -> str:
    """Find the data dimension attached to an existing spatial coordinate.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset whose dimensions should be preserved.
    coordinate_name, axis_name : str or None
        Geographic and projected coordinate names to inspect.
    fallback_names : tuple of str or None
        Existing dimension names to try if neither coordinate is 1D.
    default_name : str
        Dimension name to use when no existing dimension matches.

    Returns
    -------
    str
        Existing or fallback spatial dimension name.
    """

    for name in (coordinate_name, axis_name):
        if name is not None and name in ds.coords and ds[name].ndim == 1:
            return ds[name].dims[0]

    return next(
        (
            name
            for name in fallback_names
            if name is not None and name in ds.sizes
        ),
        default_name,
    )


def _build_target_coordinates(
    ds: xr.Dataset,
    area_def: AreaDefinition,
    lat_name: str | None,
    lon_name: str | None,
    y_name: str | None,
    x_name: str | None,
) -> dict[str, tuple[tuple[str, ...], Any]]:
    """Build target coordinates while preserving data dimension names.

    Regular geographic grids use 1D latitude and longitude axes. Other grids
    use 1D projection axes and 2D geographic coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset whose data dimensions should be preserved.
    area_def : pyresample.geometry.AreaDefinition
        Target area definition.
    lat_name, lon_name, y_name, x_name : str or None
        Existing geographic and projected coordinate names.

    Returns
    -------
    dict
        Coordinate assignments keyed by coordinate variable name.
    """

    proj_type = getattr(area_def, "proj_dict", {}).get("proj", "").lower()
    geographic_aliases = {"longlat", "latlong", "latlon", "lonlat"}
    coords_to_assign: dict[str, tuple[tuple[str, ...], Any]] = {}

    if proj_type in geographic_aliases:
        xs, ys = area_def.get_proj_coords()
        latitude_name = lat_name or "lat"
        longitude_name = lon_name or "lon"
        y_dim = _existing_spatial_dimension(
            ds,
            latitude_name,
            y_name,
            (y_name, "y", latitude_name),
            latitude_name,
        )
        x_dim = _existing_spatial_dimension(
            ds,
            longitude_name,
            x_name,
            (x_name, "x", longitude_name),
            longitude_name,
        )
        coords_to_assign[latitude_name] = ((y_dim,), ys[:, 0])
        coords_to_assign[longitude_name] = ((x_dim,), xs[0, :])
    else:
        xs, ys = area_def.get_proj_coords()
        lons, lats = area_def.get_lonlats()
        y_coordinate = y_name or "y"
        x_coordinate = x_name or "x"
        latitude_name = lat_name or "lat"
        longitude_name = lon_name or "lon"
        if y_coordinate == latitude_name:
            y_coordinate = "y"
        if x_coordinate == longitude_name:
            x_coordinate = "x"
        y_dim = _existing_spatial_dimension(
            ds,
            y_name,
            y_name,
            (y_name, "y"),
            y_coordinate,
        )
        x_dim = _existing_spatial_dimension(
            ds,
            x_name,
            x_name,
            (x_name, "x"),
            x_coordinate,
        )

        coords_to_assign[y_coordinate] = ((y_dim,), ys[:, 0])
        coords_to_assign[x_coordinate] = ((x_dim,), xs[0, :])
        coords_to_assign[latitude_name] = ((y_dim, x_dim), lats)
        coords_to_assign[longitude_name] = ((y_dim, x_dim), lons)

    return coords_to_assign


def _remove_existing_georeferencing(
    ds: xr.Dataset,
    source_crs_varname: str | None,
    spatial_names: tuple[str | None, ...],
) -> xr.Dataset:
    """Remove old spatial metadata before installing target georeferencing.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to clean.
    source_crs_varname : str or None
        Name of the source CRS variable, including custom names.
    spatial_names : tuple of str or None
        Names of the source geographic and projected coordinates.

    Returns
    -------
    xarray.Dataset
        Dataset without old spatial variables or grid-mapping links.
    """

    configured_crs_names = set(
        PYKU_RESOURCES.get_value("metadata", "coordinate_reference_system")
    )
    if source_crs_varname is not None:
        configured_crs_names.add(source_crs_varname)

    spatial_vars = {name for name in spatial_names if name is not None}
    vars_to_drop = spatial_vars.union(configured_crs_names).intersection(
        ds.variables
    )
    if vars_to_drop:
        ds = ds.drop_vars(vars_to_drop)

    configured_bounds_names = (
        PYKU_RESOURCES.get_value("metadata", "spatial_bounds", default=[])
        + PYKU_RESOURCES.get_value("metadata", "longitude_bounds", default=[])
        + PYKU_RESOURCES.get_value("metadata", "latitude_bounds", default=[])
    )
    bounds_vars_to_drop = set(ds.variables).intersection(
        configured_bounds_names
    )
    if bounds_vars_to_drop:
        ds = ds.drop_vars(bounds_vars_to_drop)

    for name in ds.data_vars:
        attrs = dict(ds[name].attrs)
        attrs.pop("grid_mapping", None)
        ds[name].attrs = attrs
        ds[name].encoding.pop("grid_mapping", None)

    for name in ("grid", "grid_mapping", "CoordinateSystems", "esri_pe_string"):
        ds.attrs.pop(name, None)

    return ds


def align_georeferencing(
    ds: xr.Dataset,
    ref: xr.Dataset,
    tolerance: float | None = None,
) -> xr.Dataset:
    """Align one Dataset's georeferencing to a reference Dataset.

    The CRSs and projection-coordinate units must match. Geographic
    coordinates are checked before they are replaced with the reference
    coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to align.
    ref : xarray.Dataset
        Reference Dataset for alignment.
    tolerance : float, optional
        Absolute tolerance for projection coordinates. If None, a default
        is selected from the reference coordinate units.

    Returns
    -------
    xarray.Dataset
        Dataset with georeferencing aligned to ``ref``.

    Raises
    ------
    AssertionError
        If required projection or geographic coordinates are missing.
    ValueError
        If the CRSs, coordinate units, projection coordinates, or geographic
        coordinates are incompatible.
    NotImplementedError
        If a projected CRS or its coordinates use units other than meters.
    """

    import numpy as np

    from pyku import meta

    y_name, x_name = meta.get_projection_yx_varnames(ds)
    y_name_ref, x_name_ref = meta.get_projection_yx_varnames(ref)

    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)
    lat_name_ref, lon_name_ref = meta.get_geographic_latlon_varnames(ref)

    if y_name is None:
        raise AssertionError("No y projection coordinate in data")
    if x_name is None:
        raise AssertionError("No x projection coordinate in data")
    if lat_name is None:
        raise AssertionError("No geographic lat coordinate in data")
    if lon_name is None:
        raise AssertionError("No geographic lon coordinate in data")
    if y_name_ref is None:
        raise AssertionError("No y projection coordinate in reference")
    if x_name_ref is None:
        raise AssertionError("No x projection coordinate in reference")
    if lat_name_ref is None:
        raise AssertionError("No geographic lat coordinate in reference")
    if lon_name_ref is None:
        raise AssertionError("No geographic lon coordinate in reference")

    crs = _get_dataset_crs(ds)
    reference_crs = _get_dataset_crs(ref)
    if not crs.equals(reference_crs, ignore_axis_order=True):
        raise ValueError(
            "Cannot align georeferencing because the Dataset CRSs are "
            "not equivalent."
        )

    _check_coordinate_units(
        ds,
        ref,
        x_name,
        y_name,
        x_name_ref,
        y_name_ref,
    )

    if (
        ds[y_name].dims != ref[y_name_ref].dims
        or ds[x_name].dims != ref[x_name_ref].dims
        or ds[lat_name].dims != ref[lat_name_ref].dims
        or ds[lon_name].dims != ref[lon_name_ref].dims
    ):
        raise ValueError(
            "Spatial coordinate dimensions must match between the "
            "Dataset and reference."
        )

    for name, name_ref in (
        (lat_name, lat_name_ref),
        (lon_name, lon_name_ref),
    ):
        units = _normalize_coordinate_unit(ds[name].attrs.get("units"))
        reference_units = _normalize_coordinate_unit(
            ref[name_ref].attrs.get("units")
        )
        if units != reference_units or (
            units is not None and "degree" not in units
        ):
            raise ValueError(
                "Geographic coordinate units must be compatible degrees: "
                f"{name!r} uses {ds[name].attrs.get('units')!r}, while "
                f"{name_ref!r} uses {ref[name_ref].attrs.get('units')!r}."
            )

    if crs.is_projected:
        coordinate_units = (
            ds[x_name].attrs.get("units"),
            ds[y_name].attrs.get("units"),
            ref[x_name_ref].attrs.get("units"),
            ref[y_name_ref].attrs.get("units"),
        )
        axes_use_meters = len(crs.axis_info) >= 2 and all(
            axis.unit_conversion_factor == 1 for axis in crs.axis_info[:2]
        )
        if not axes_use_meters or any(
            _normalize_coordinate_unit(units) != "m"
            for units in coordinate_units
        ):
            raise NotImplementedError(
                "Alignment of projected coordinates is only supported in "
                "meters."
            )

    x_name_units_ref = _normalize_coordinate_unit(
        ref[x_name_ref].attrs.get("units")
    )
    y_name_units_ref = _normalize_coordinate_unit(
        ref[y_name_ref].attrs.get("units")
    )

    is_degree = (
        x_name_units_ref is not None
        and y_name_units_ref is not None
        and "degree" in x_name_units_ref
        and "degree" in y_name_units_ref
    )

    is_meter = (
        x_name_units_ref is not None
        and y_name_units_ref is not None
        and x_name_units_ref == "m"
        and y_name_units_ref == "m"
    )

    logger.debug(f"{is_degree=}")
    logger.debug(f"{is_meter=}")
    logger.debug(f"{tolerance=}")

    if tolerance is None and is_degree:
        tolerance = 1e-4

    if tolerance is None and is_meter:
        tolerance = 10

    if tolerance is None and is_meter is False and is_degree is False:
        tolerance = 1e-6
        logger.warning(
            f"Tolerance not set and cant read unit, using {tolerance=}"
        )

    ds = ds.reindex_like(
        ref[[y_name_ref, x_name_ref]],
        method="nearest",
        tolerance=tolerance,
        fill_value="outside_tolerance",
    )

    # The string fill value changes coordinate dtype when outside tolerance.

    dtype_is_float = ds[lat_name].dtype in [np.float32, np.float64] and ds[
        lon_name
    ].dtype in [np.float32, np.float64]

    if not dtype_is_float:
        raise ValueError(f"Values do not fall within tolerance of {tolerance}")

    _check_geographic_coordinates_match(
        ds,
        ref,
        lat_name,
        lon_name,
        lat_name_ref,
        lon_name_ref,
    )

    ds = ds.assign_coords(
        {
            lat_name: ref[lat_name_ref],
            lon_name: ref[lon_name_ref],
        }
    )

    return ds


def get_ny(ds):
    """Get the number of pixels in the y/latitude direction.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.

    Returns
    -------
    int
        Number of pixels in the y direction.

    Raises
    ------
    ValueError
        If the y projection coordinate has more than one dimension.

    Examples
    --------

        .. ipython::
           :okwarning:

           In [0]: pyku
              ...:
              ...: ds = pyku.resources.get_test_data('hyras-tas-monthly')
              ...:
              ...: ds.pyku.get_ny()
    """

    from pyku import meta

    y_name, _x_name = meta.get_projection_yx_varnames(ds)

    ys = ds.coords[y_name].to_numpy()

    if ys.ndim > 1:
        raise ValueError(
            f"Dimension of projection coordinates is {ys.ndim}, when 1 is "
            "expected"
        )

    return len(ys)


def get_nx(ds):
    """Get the number of pixels in the x/longitude direction.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.

    Returns
    -------
    int
        Number of pixels in the x direction.

    Raises
    ------
    ValueError
        If the x projection coordinate has more than one dimension.

    Examples
    --------
        .. ipython::
           :okwarning:

           In [0]: import pyku
              ...: ds = pyku.resources.get_test_data('hyras-tas-monthly')
              ...: ds.pyku.get_nx()
    """

    from pyku import meta

    _y_name, x_name = meta.get_projection_yx_varnames(ds)

    xs = ds.coords[x_name].to_numpy()

    if xs.ndim > 1:
        raise ValueError(
            f"Dimension of projection coordinates is {xs.ndim}, when 1 is "
            "expected"
        )

    return len(xs)


def _set_georeferencing_attrs(ds, area_def=None):
    """Set the dataset's CF or fallback georeferencing attributes.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to update. It must contain a ``regions`` data variable.
    area_def : pyresample.geometry.AreaDefinition, optional
        Area definition used when georeferencing must be added.

    Returns
    -------
    xarray.Dataset
        Dataset with georeferencing attributes and a CRS variable.

    Raises
    ------
    TypeError
        If ``area_def`` is not an ``AreaDefinition`` instance.
    """

    import numpy as np
    import pyresample

    import xarray as xr

    if area_def is not None and not isinstance(
        area_def, pyresample.AreaDefinition
    ):
        raise TypeError(
            "Expected an instance of AreaDefinition, but got "
            f"{type(area_def).__name__} instead."
        )

    if area_def is None:
        area_def = get_area_def(ds)

    areas_cf_definitions = get_areas_cf_definitions()
    area_id = area_def.area_id

    if area_id in list(areas_cf_definitions.keys()):
        ds["regions"].attrs["grid_mapping"] = "crs"

        cf_crs = xr.DataArray(
            np.array(1, dtype="int32"),
            name=areas_cf_definitions.get(area_id).get("crs_name"),
            attrs=areas_cf_definitions.get(area_id).get("crs_data"),
        )

        ds = xr.merge([ds, cf_crs])

    else:
        ds["regions"].attrs["grid_mapping"] = "crs"

        cf_crs = xr.DataArray(
            np.array(1, dtype="int32"),
            name="crs",
            attrs={
                "proj4": area_def.proj_str,
                "proj4_params": area_def.proj_str,
                "crs_wkt": area_def.crs_wkt,
                "spatial_ref": area_def.crs_wkt,
            },
        )

        ds = xr.merge([ds, cf_crs])

    return ds


def apply_georeferencing(
    ds: xr.Dataset,
    area_def: AreaDefinition | str | xr.Dataset,
) -> xr.Dataset:
    """Apply or force georeferencing on a dataset.

    This function is useful if data with known georeferencing is available,
    but the georeferencing is missing or incorrect.

    Parameters
    ----------
    ds : xarray.Dataset
        The input dataset.
    area_def : pyresample.geometry.AreaDefinition, str, or xarray.Dataset
        The target area definition, area string identifier, or a deprecated
        dataset from which an area definition can be derived.

    Returns
    -------
    xarray.Dataset
        New dataset with updated projection and geographical coordinates.

    Notes
    -----
    This function is not intended to be a core production function, but is used
    regularly in practice. Please use it with caution: input datasets should
    ideally arrive clean and correctly georeferenced, making this override
    unnecessary.

    Unstructured grids are not supported.

    Passing an :class:`xarray.Dataset` as ``area_def`` is deprecated. Pass an
    area definition or its string identifier instead.

    Examples
    --------
    Exemplary data are loaded and regridded to a default pyku projection.
    Then the georeferencing is broken for the example.

    .. ipython::
        :okwarning:

        In [0]: %%time
           ...: import pyku
           ...: # Get data and project to HYRAS 5km resolution grid
           ...: # -------------------------------------------------
           ...:
           ...: ds = pyku.resources.get_test_data('global_data')
           ...: ds = ds.pyku.project('HYR-LAEA-5')
           ...:
           ...: # Break georeferencing
           ...: # --------------------
           ...:
           ...: broken = ds.drop_vars(['crs', 'y', 'x'])
           ...: print("Broken dataset")
           ...: print(broken)

    The georeferencing is then repaired by applying the georeferencing
    to the broken data.

    .. ipython::
        :okwarning:

        In [1]: %%time
           ...: import pyku.geo as geo
           ...: repaired = geo.apply_georeferencing(broken, 'HYR-LAEA-5')
           ...: print(repaired)
    """

    import pyresample

    import xarray as xr
    from pyku import meta

    if not isinstance(ds, xr.Dataset):
        raise TypeError("ds must be an xarray.Dataset")

    if isinstance(area_def, xr.DataArray):
        raise TypeError(
            "area_def must be a pyresample.AreaDefinition, not DataArray"
        )

    if isinstance(area_def, xr.Dataset):
        logger.warning("Using a xr.Dataset for the area_def is deprecated")
        area_def = get_area_def(area_def)

    if isinstance(area_def, str):
        area_def = load_area_def(area_def)

    if not isinstance(area_def, pyresample.AreaDefinition):
        raise TypeError(
            "area_def must be a pyresample.AreaDefinition, string, or "
            "xarray.Dataset"
        )

    if meta.has_unstructured_geographic_coordinates(ds):
        raise NotImplementedError(
            "apply_georeferencing does not support unstructured grids"
        )

    source_crs_varname = meta.get_crs_varname(ds)

    in_lat_name, in_lon_name = meta.get_geographic_latlon_varnames(ds)
    in_y_name, in_x_name = meta.get_projection_yx_varnames(ds)

    ds_out = ds.copy()

    has_geographic_coords = all(
        name is not None and name in ds_out.coords
        for name in (in_lat_name, in_lon_name)
    )
    has_projection_coords = all(
        name is not None and name in ds_out.coords
        for name in (in_y_name, in_x_name)
    )

    # Keep data aligned to existing coordinates when complete. Missing or
    # partial coordinates are rebuilt below without relying on these helpers.
    if has_geographic_coords and has_projection_coords:
        ds_out = wrap_longitudes(ds_out)
    if has_projection_coords:
        ds_out = sort_georeferencing(ds_out)

    coords_to_assign = _build_target_coordinates(
        ds_out,
        area_def,
        in_lat_name,
        in_lon_name,
        in_y_name,
        in_x_name,
    )
    ds_out = _remove_existing_georeferencing(
        ds_out,
        source_crs_varname,
        (in_lat_name, in_lon_name, in_y_name, in_x_name),
    )
    ds_out = ds_out.assign_coords(coords_to_assign)

    ds_out, target_crs_varname = _add_cf_georeferencing(ds_out, area_def)

    y_name, x_name = meta.get_projection_yx_varnames(ds_out)
    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds_out)

    lat_attrs = PYKU_RESOURCES.get_value("coordinates", lat_name)["attrs"]
    lon_attrs = PYKU_RESOURCES.get_value("coordinates", lon_name)["attrs"]
    y_attrs = PYKU_RESOURCES.get_value("coordinates", y_name)["attrs"]
    x_attrs = PYKU_RESOURCES.get_value("coordinates", x_name)["attrs"]

    ds_out.coords[lat_name].attrs = lat_attrs
    ds_out.coords[lon_name].attrs = lon_attrs
    ds_out.coords[y_name].attrs = y_attrs
    ds_out.coords[x_name].attrs = x_attrs

    for var in meta.get_geodata_varnames(ds_out):
        ds_out[var].attrs["grid_mapping"] = target_crs_varname

    return ds_out


def get_georeferencing(ds: xr.Dataset) -> xr.Dataset:
    """Return the georeferencing coordinates from a dataset.

    The returned dataset contains projection coordinates x/y, geographical
    coordinates lat/lon.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.

    Returns
    -------
    xarray.Dataset
        Dataset containing the projection and geographic coordinates.

    Notes
    -----
    Accepted names for longitude, latitude, and projection coordinates are
    defined in pyku's ``etc/metadata.yaml`` file.

    Examples
    --------
    .. ipython::

       In [0]: import xarray as xr
          ...: import pyku.geo as geo
          ...: ds = xr.Dataset(
          ...:     coords={
          ...:         "y": [0.0, 1.0],
          ...:         "x": [10.0, 11.0],
          ...:         "lat": (("y", "x"), [[50.0, 50.0], [51.0, 51.0]]),
          ...:         "lon": (("y", "x"), [[10.0, 11.0], [10.0, 11.0]]),
          ...:     }
          ...: )
          ...: print(geo.get_georeferencing(ds))
    """

    import xarray as xr
    from pyku import meta

    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)
    y_name, x_name = meta.get_projection_yx_varnames(ds)

    da_lons = xr.DataArray(
        data=ds.coords[lon_name].to_numpy(),
        coords=dict(
            y=([y_name], ds[y_name].to_numpy()),
            x=([x_name], ds[x_name].to_numpy()),
        ),
        dims=[y_name, x_name],
        name=lon_name,
    )

    da_lats = xr.DataArray(
        data=ds[lat_name].to_numpy(),
        coords=dict(
            y=(
                [
                    y_name,
                ],
                ds[y_name].to_numpy(),
            ),
            x=(
                [
                    x_name,
                ],
                ds[x_name].to_numpy(),
            ),
        ),
        dims=[y_name, x_name],
        name=lat_name,
    )

    ds_georeferencing = xr.merge([da_lats, da_lons])
    ds_georeferencing.attrs = {}

    ds_georeferencing = ds_georeferencing.set_coords((lat_name, lon_name))

    ds_georeferencing[lat_name].attrs = ds[lat_name].attrs
    ds_georeferencing[lon_name].attrs = ds[lon_name].attrs
    ds_georeferencing[y_name].attrs = ds[y_name].attrs
    ds_georeferencing[x_name].attrs = ds[x_name].attrs

    return ds_georeferencing


def _copy_georeferencing_metadata_and_crs(
    ds: xr.Dataset,
    ref: xr.Dataset,
    variables: Sequence[str],
) -> xr.Dataset:
    """Copy georeferencing metadata and CRS information from a reference.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset receiving the georeferencing metadata.
    ref : xarray.Dataset
        Dataset providing coordinate attributes and the CRS variable.
    variables : collections.abc.Sequence[str]
        Output variables or coordinates that should reference the copied CRS
        through the ``grid_mapping`` attribute.

    Returns
    -------
    xarray.Dataset
        A copy of ``ds`` with coordinate attributes, the CRS variable, and
        ``grid_mapping`` attributes added where available.
    """

    from pyku import meta

    out = ds.copy()

    for coord in out.coords:
        if coord in ref.coords:
            out[coord].attrs = ref[coord].attrs.copy()

    crs_name = meta.get_crs_varname(ref)
    if crs_name is None or crs_name not in ref.data_vars:
        return out

    out = out.assign({crs_name: ref[crs_name]})

    for name in variables:
        if name in out:
            out[name].attrs["grid_mapping"] = crs_name

    return out


def get_yx(
    ds: xr.Dataset,
    dtype: Literal["ndarray", "xr.Dataset"] = "ndarray",
) -> tuple[np.ndarray, np.ndarray] | xr.Dataset:
    """Return the y and x projection coordinates in a dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.
    dtype : {'ndarray', 'xr.Dataset'}, default 'ndarray'
        Return two 2D NumPy arrays or an xarray Dataset.

    Returns
    -------
    tuple of numpy.ndarray or xarray.Dataset
        Two-dimensional y and x coordinates, or a Dataset containing them.

    Raises
    ------
    NotImplementedError
        If ``dtype`` is not supported.

    Examples
    --------
    .. ipython::

       In [0]: import xarray as xr
          ...: import pyku.geo as geo
          ...: ds = xr.Dataset(
          ...:     coords={"y": [1000.0, 0.0], "x": [0.0, 1000.0]}
          ...: )
          ...: print(geo.get_yx(ds))
    """

    import numpy as np

    import xarray as xr
    from pyku import meta

    y_name, x_name = meta.get_projection_yx_varnames(ds)

    ys = ds.coords[y_name].to_numpy()
    xs = ds.coords[x_name].to_numpy()

    nx = get_nx(ds)
    ny = get_ny(ds)

    ys2d = np.array([ys.transpose()] * nx).transpose()
    xs2d = np.array([xs] * ny)

    if dtype == "ndarray":
        return ys2d, xs2d

    elif dtype == "xr.Dataset":
        da_ys = xr.DataArray(
            data=ys2d,
            coords=dict(y=(["y"], ys), x=(["x"], xs)),
            dims=["y", "x"],
            name="y2D",
            attrs={"standard_name": "NA", "units": "NA"},
        )

        da_xs = xr.DataArray(
            data=xs2d,
            coords=dict(y=(["y"], ys), x=(["x"], xs)),
            dims=["y", "x"],
            name="x2D",
            attrs={"standard_name": "NA", "units": "NA"},
        )

        ds_y_x = xr.merge([da_ys, da_xs])
        ds_y_x.attrs = {}

        ds_y_x = ds_y_x.set_coords(("x2D", "y2D"))

        return ds_y_x

    else:
        message = f"dtype {dtype} not implemented"
        raise NotImplementedError(message)


def get_yx_area_extent(
    ds: xr.Dataset,
) -> tuple[float, float, float, float]:
    """Get the area extent in projection coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset containing projection coordinates.

    Returns
    -------
    tuple of float
        Extent as ``(lower_left_x, lower_left_y, upper_right_x,
        upper_right_y)``.

    Examples
    --------
    .. ipython::

       In [0]: import xarray as xr
          ...: import pyku.geo as geo
          ...: ds = xr.Dataset(
          ...:     coords={"y": [1000.0, 0.0], "x": [0.0, 1000.0]}
          ...: )
          ...: ds["y"].attrs = {
          ...:     "standard_name": "projection_y_coordinate",
          ...:     "units": "m",
          ...:     "axis": "Y",
          ...: }
          ...: ds["x"].attrs = {
          ...:     "standard_name": "projection_x_coordinate",
          ...:     "units": "m",
          ...:     "axis": "X",
          ...: }
          ...: print(geo.get_yx_area_extent(ds))
    """

    import pyresample.utils

    from pyku import meta

    y_varname, x_varname = meta.get_projection_yx_varnames(ds)

    # These pyresample CF helpers provide the axis-aware extent calculation
    # needed here, but are private APIs.

    area_extent = pyresample.utils.cf._get_area_extent_from_cf_axis(
        pyresample.utils.cf._load_cf_axis_info(ds, x_varname),
        pyresample.utils.cf._load_cf_axis_info(ds, y_varname),
    )

    lower_left_x, lower_left_y, upper_right_x, upper_right_y = area_extent

    return lower_left_x, lower_left_y, upper_right_x, upper_right_y


def get_lonlats(ds, dtype="ndarray"):
    """Return longitude and latitude coordinates in a dataset.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        Input data containing geographic coordinates or an area definition.
    dtype : {'ndarray', 'xr.Dataset'}, default 'ndarray'
        Return NumPy arrays or an xarray Dataset.

    Returns
    -------
    tuple of numpy.ndarray or xarray.Dataset
        Longitude and latitude arrays, or a Dataset containing the
        coordinates. If the coordinates cannot be found, returns
        ``(None, None)``.

    Raises
    ------
    TypeError
        If ``ds`` or ``dtype`` has an unsupported type or value.
    ValueError
        If geographic coordinate arrays have incompatible dimensions.

    Examples
    --------
        .. ipython::
           :okwarning:

           In [0]: import pyku
              ...:
              ...: ds = pyku.resources.get_test_data('hyras-tas-monthly')
              ...:
              ...: ds.pyku.get_lonlats()
    """

    import numpy as np

    import xarray as xr
    from pyku import meta

    is_dataset_or_dataarray = isinstance(ds, (xr.Dataset, xr.DataArray))

    if not is_dataset_or_dataarray:
        raise TypeError(f"Not a Dataset or DataArray {type(ds)}")

    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)

    if lat_name is None and lon_name is None:
        logger.warning("Dataset has no longitudes or latitudes data")

        try:
            logger.warning(
                "Determining longitudes and latitudes data from area definition"
            )

            lons, lats = get_area_def(ds).get_lonlats()

            return lons, lats

        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None, None

    lons = ds.coords[lon_name].to_numpy()
    lats = ds.coords[lat_name].to_numpy()

    if ds[lon_name].attrs.get("units") == "radian":
        logger.warning("longitude unit conversion from radians to degrees")
        lons = np.degrees(lons)

    if ds[lat_name].attrs.get("units") == "radian":
        logger.warning("latitude unit conversion from radians to degrees")
        lats = np.degrees(lats)

    if meta.has_projection_coordinates(ds):
        y_name, x_name = meta.get_projection_yx_varnames(ds)

        xs = ds.coords[x_name].to_numpy()
        ys = ds.coords[y_name].to_numpy()

        if y_name == lat_name and x_name == lon_name:
            if lats.ndim == 1 and lons.ndim == 1:
                nlons = get_nx(ds)
                nlats = get_ny(ds)

                lats = np.array([lats.transpose()] * nlons).transpose()
                lons = np.array([lons] * nlats)

            elif (lats.ndim == 1) != (lons.ndim == 1):
                raise ValueError(
                    "lon and lat do not have the same number of dimensions. "
                    f"latitudes have dimension {lats.ndim}, whereas "
                    f"longitudes have dimensions {lons.ndim}"
                )

            elif xs is None or ys is None:
                raise RuntimeError(
                    "Bug. This edge case in get_lonlats should not be possible"
                )

    if dtype == "ndarray":
        return lons, lats

    elif dtype == "xr.Dataset":
        da_lons = xr.DataArray(
            data=lons,
            coords=dict(y=(["y"], ys), x=(["x"], xs)),
            dims=["y", "x"],
            name="lon",
            attrs={"standard_name": "longitude", "units": "degrees_east"},
        )

        da_lats = xr.DataArray(
            data=lats,
            coords=dict(
                y=(
                    [
                        "y",
                    ],
                    ys,
                ),
                x=(
                    [
                        "x",
                    ],
                    xs,
                ),
            ),
            dims=["y", "x"],
            name="lat",
            attrs={"standard_name": "latitude", "units": "degrees_north"},
        )

        ds_lat_lon = xr.merge([da_lats, da_lons])
        ds_lat_lon.attrs = {}

        ds_lat_lon = ds_lat_lon.set_coords(("lat", "lon"))

        return ds_lat_lon

    else:
        raise TypeError(
            f"dtype should be 'xr.Dataset' or 'xr.DataArray', not {dtype}"
        )


def set_latlon_bounds(ds):
    """Determine and set bounds for geographic coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset containing latitude and longitude coordinates.

    Returns
    -------
    xarray.Dataset
        Dataset with bounds for its geographic coordinates.

    Examples
    --------
        .. ipython::
           :okwarning:

           In [0]: import pyku
              ...: ds = pyku.resources.get_test_data('hyras-tas-monthly')
              ...: ds.pyku.set_latlon_bounds()
    """

    import cf_xarray  # noqa: F401, this library defines the cf namespace

    from pyku import meta

    ds_out = ds.copy()

    lat_bnds_varname, lon_bnds_varname = meta.get_latlon_bounds_varnames(ds)

    if (lat_bnds_varname is None) != (lon_bnds_varname is None):
        raise AssertionError(
            "latitude and longitude bounds must both either exitst, or both "
            "be absent"
        )

    if lat_bnds_varname is not None and lon_bnds_varname is not None:
        return ds

    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds_out)

    ds_out = ds_out.cf.add_bounds([lat_name, lon_name])

    return ds_out


def _get_true_scale_location(
    area_def: AreaDefinition,
) -> tuple[float, float]:
    """Return the longitude and latitude used for true-scale pixel area.

    Parameters
    ----------
    area_def : pyresample.geometry.AreaDefinition
        Area whose projection defines the true-scale location.

    Returns
    -------
    tuple of float
        Longitude and latitude, in degrees.

    Notes
    -----
    Projection-specific parameters are used in their existing precedence
    order to preserve the locations used by ``get_area_at_true_scale``.
    """
    import pyproj

    proj_dict = area_def.proj_dict

    if proj_dict.get("proj") == "longlat":
        return 0.0, 0.0

    if (
        proj_dict.get("proj") == "ob_tran"
        and proj_dict.get("o_proj") == "longlat"
    ):
        inverse_transformer = pyproj.Transformer.from_crs(
            area_def.proj_str,
            "EPSG:4326",
            always_xy=True,
        )
        longitude, latitude = inverse_transformer.transform(0, 0)
        return float(longitude), float(latitude)

    for latitude_parameter in ("lat_ts", "lat_1", "lat_0"):
        if latitude_parameter in proj_dict and "lon_0" in proj_dict:
            return (
                float(proj_dict["lon_0"]),
                float(proj_dict[latitude_parameter]),
            )

    raise NotImplementedError(
        "Grid cell area at true scale could not be determined for "
        f"for projection {area_def.proj_str}"
    )


def get_area_at_true_scale(ds: xr.Dataset) -> float:
    """Get the area of a single pixel at true scale.

    Given the dataset resolution
    and area definition, the area of a pixel centered at true scale is
    determined.

    Parameters
    ----------
    ds : xarray.Dataset
        Georeferenced dataset.

    Returns
    -------
    float
        Area at true scale.

    Examples
    --------

        .. ipython::
           :okwarning:

           In [0]: import xarray
              ...: import pyku.geo as geo
              ...: ds = pyku.resources.get_test_data('hyras')
              ...: geo.get_area_at_true_scale(ds)
    """

    import numpy as np
    import pyproj
    from pyproj import Geod

    from pyku import meta

    geod = Geod(ellps="WGS84")

    area_def = get_area_def(ds)

    y_name, x_name = meta.get_projection_yx_varnames(ds)

    true_scale_lon, true_scale_lat = _get_true_scale_location(area_def)

    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326", area_def.proj_str, always_xy=True
    )

    inverse_transformer = pyproj.Transformer.from_crs(
        area_def.proj_str, "EPSG:4326", always_xy=True
    )

    dy = np.diff(ds[y_name].values)
    dx = np.diff(ds[x_name].values)

    # Check projection coordinates are regularly distributed for sanity

    # The spacing between y projection coordinates and x projection
    # coordinates is expected to be the same within a tight tolerance. the
    # acceptable tolerance is set depending on the units, either degrees or
    # meters.

    x_name_units_ref = ds[x_name].attrs.get("units")
    y_name_units_ref = ds[y_name].attrs.get("units")

    # Check if projection y/x varname is in degree
    is_degree = (
        x_name_units_ref is not None
        and y_name_units_ref is not None
        and x_name_units_ref.lower().find("degree") != -1
        and y_name_units_ref.lower().find("degree") != -1
    )

    # Check if projection y/x varname is in meters
    is_meter = (
        x_name_units_ref is not None
        and y_name_units_ref is not None
        and x_name_units_ref.lower() == "m"
        and y_name_units_ref.lower() == "m"
    )

    # Set tolerance to defaults depending on unit
    if is_degree:
        tolerance = 1e-4
    elif is_meter:
        tolerance = 10
    else:
        raise ValueError(
            "The projection coordinates are not evenly spaced. See "
            "https://gitlab.dwd.de/ku/libraries/pyku/-/issues/195"
        )

    # Check if values fall within tolerance
    is_close_dy = np.isclose(dy, dy[0], atol=tolerance)
    is_close_dx = np.isclose(dx, dx[0], atol=tolerance)

    # Check if all values fall within tolerance
    dy_all_same = bool(np.all(is_close_dy))
    dx_all_same = bool(np.all(is_close_dx))

    if dy_all_same is False:
        raise ValueError("Not all dys are the same")

    if dx_all_same is False:
        raise ValueError("Not all dxs are the same")

    dy = dy[0]
    dx = dx[0]

    true_scale_x, true_scale_y = transformer.transform(
        true_scale_lon, true_scale_lat
    )

    # Determine size of 'virtual' pixel at true scale

    # We have calculated the area of each pixels. Now we need to know the
    # area at true scale in order to obtain the proper scaling factor.
    # Hence we need to calculate the latitude and longitude of each corner
    # of a 'virtual' pixel centered at true scale. ll stands for lower
    # left, lr for lower right, ur for upper right and ul for upper left.

    ll = true_scale_x - dx / 2, true_scale_y - dy / 2
    lr = true_scale_x + dx / 2, true_scale_y - dy / 2
    ur = true_scale_x + dx / 2, true_scale_y + dy / 2
    ul = true_scale_x - dx / 2, true_scale_y + dy / 2

    ll = inverse_transformer.transform(*ll)
    lr = inverse_transformer.transform(*lr)
    ur = inverse_transformer.transform(*ur)
    ul = inverse_transformer.transform(*ul)

    true_scale_area, _ = geod.polygon_area_perimeter(
        [ll[0], lr[0], ur[0], ul[0]], [ll[1], lr[1], ur[1], ul[1]]
    )

    # Take the absolute value

    # This is necessary because the convention in pyresample is to read
    # from top to bottom, and the programmer was thinking from bottom to
    # top. Hence the orientation of the surface can be flipped.

    true_scale_area = abs(true_scale_area)

    return true_scale_area


def set_spatial_weights(
    ds: xr.Dataset,
    how: str = "area",
) -> xr.Dataset:
    """
    Set area weights for a dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing latitude ('lat') as a coordinate.
    how : str, default 'area'
        Calculate gridcell areas from latitude and longitude bounds with
        ``'area'``, or weight by cosine of latitude with ``'cos'``.

    Returns
    -------
    xarray.Dataset
        Dataset with an added 'weights' coordinate containing the calculated
        area weights.

    Examples
    --------

        .. ipython::
           :okwarning:

           @savefig geo_spatial_weights1.png scale=70
           In [0]: import xarray, pyku
              ...: ds = pyku.resources.get_test_data('global_data')
              ...: ds = ds.pyku.project('world_360x180')
              ...: ds = ds.pyku.set_spatial_weights(how='area')
              ...: ds = ds.reset_coords('weights')
              ...: ds.vis.one_map(var='weights')

        .. ipython::
           :okwarning:

           @savefig geo_spatial_weights2.png scale=70
           In [0]: %%time
              ...: import pyku
              ...: ds = pyku.resources.get_test_data('global_data')
              ...: ds = ds.pyku.project('EUR-44')
              ...: ds = ds.pyku.set_spatial_weights(how='area')
              ...: ds = ds.reset_coords('weights')
              ...: ds['weights'].attrs['grid_mapping'] = 'rotated_pole'
              ...: ds.vis.one_map(var='weights')
    """

    # Summary

    # The function has gotten a little longer than usual. The function has two
    # options: 'cos' and 'area'
    #
    # - When using a cosine with a regular grid, everything is straightforward.
    # - When using the area option, which should work for any geographic
    #   projection, this is more complicated.
    #
    # For the general case, the strategy is:
    # - Determine the grid cell boundaries
    # - Calculate the area for each grid cell. There there are two cases. If
    #   the projection is regular, the bounds are given for latitudes (upper,
    #   lower) and longitudes (left, right) separately. For an irregular grid,
    #   the bounds are given for
    #   each grid cell (lower left, lower right, upper right, upper left)
    # - Calculate the area at true scale, which depends on the projection type.
    #   Since the true scale can be located outside the map, a 'virtual' grid
    #   cell is constructed at true scale and its area calculated.

    import numpy as np
    from pyproj import Geod

    import xarray as xr
    from pyku import meta

    out_ds = ds.copy()

    if how not in ["area", "cos"]:
        raise ValueError("Parameter 'how' should be either 'area', or 'cos'")

    y_name, x_name = meta.get_projection_yx_varnames(ds)

    area_def = get_area_def(ds)

    if how == "area":
        if "lat_bounds" not in ds or "lon_bounds" not in ds:
            out_ds = set_latlon_bounds(ds)

        lat_bnds = out_ds["lat_bounds"]
        lon_bnds = out_ds["lon_bounds"]

        if "bounds" not in lat_bnds.dims or "bounds" not in lon_bnds.dims:
            raise ValueError("Latitude and longitude bounds need a bounds dim")

        # Generic cells have four bounds; regular lat/lon cells have two.
        bounds_size = lat_bnds.sizes["bounds"]

        if bounds_size == 2:
            corners_lat = xr.concat(
                [
                    lat_bnds.isel(bounds=0),
                    lat_bnds.isel(bounds=0),
                    lat_bnds.isel(bounds=1),
                    lat_bnds.isel(bounds=1),
                ],
                dim="corner",
            )

            corners_lon = xr.concat(
                [
                    lon_bnds.isel(bounds=0),
                    lon_bnds.isel(bounds=1),
                    lon_bnds.isel(bounds=1),
                    lon_bnds.isel(bounds=0),
                ],
                dim="corner",
            )

        elif bounds_size == 4:
            corners_lat = xr.concat(
                [
                    lat_bnds.isel(bounds=0),
                    lat_bnds.isel(bounds=1),
                    lat_bnds.isel(bounds=2),
                    lat_bnds.isel(bounds=3),
                ],
                dim="corner",
            )

            corners_lon = xr.concat(
                [
                    lon_bnds.isel(bounds=0),
                    lon_bnds.isel(bounds=1),
                    lon_bnds.isel(bounds=2),
                    lon_bnds.isel(bounds=3),
                ],
                dim="corner",
            )

        else:
            raise ValueError(f"bounds of size {bounds_size} not supported")

        wgs84_geod = Geod(ellps="WGS84")

        # Vectorized function to calculate the area of each grid cell

        # The dimensions of the object return is then lat, lon and not lon,
        # lat. This case is not checked for.

        def vectorized_area(
            lats: np.ndarray,
            lons: np.ndarray,
        ) -> Any:
            """Calculate the absolute geodesic area of one cell.

            Parameters
            ----------
            lats : numpy.ndarray
                Latitude values at cell corners, in degrees.
            lons : numpy.ndarray
                Longitude values at cell corners, in degrees.

            Returns
            -------
            float
                Absolute cell area in square meters.
            """
            signed_area_m2, _ = wgs84_geod.polygon_area_perimeter(lons, lats)
            return np.abs(signed_area_m2)

        grid_cell_area = xr.apply_ufunc(
            vectorized_area,
            corners_lat,
            corners_lon,
            input_core_dims=[["corner"], ["corner"]],
            vectorize=True,
            keep_attrs=True,
        )

        true_scale_area = get_area_at_true_scale(ds)

        out_ds.coords["weights"] = grid_cell_area / true_scale_area

    elif how == "cos":
        if area_def.proj_dict["proj"] not in ["eqc", "longlat"]:
            raise ValueError(
                "Latitudinal weighting by cosinus can only be applied to "
                "regular grids! Please use weighting by 'area'!"
            )

        _longitudes, latitudes = get_lonlats(ds, dtype="ndarray")

        weights = np.cos(np.deg2rad(latitudes))

        out_ds.coords["weights"] = ([y_name, x_name], weights)

    return _copy_georeferencing_metadata_and_crs(
        out_ds,
        ds,
        variables=["weights"],
    )


def are_longitudes_wrapped(ds: xr.Dataset) -> bool:
    """Check whether all dataset longitudes are in ``[-180, 180)``.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing geographic longitude values.

    Returns
    -------
    bool
        Whether every longitude is greater than or equal to -180 and less
        than 180.

    Raises
    ------
    AssertionError
        If the dataset has no geographic longitude coordinate.

    Examples
    --------

        .. ipython::
           :okwarning:

           In [0]: import pyku
              ...: ds = pyku.resources.get_test_data('global_data')
              ...: ds.pyku.are_longitudes_wrapped()
    """

    from pyku import meta

    _lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)

    if lon_name is None:
        raise AssertionError("No geographic longitudes in dataset!")

    longitudes = ds[lon_name].values
    return bool(((longitudes >= -180) & (longitudes < 180)).all())


def wrap_longitudes(ds: xr.Dataset) -> xr.Dataset:
    """Wrap longitudes to ``[-180, 180)`` and sort by increasing longitude.

    The input Dataset is not modified.

    Parameters
    ----------
    ds : xarray.Dataset
        Input data containing geographic and projection coordinates.

    Returns
    -------
    xarray.Dataset
        Dataset with wrapped longitudes and increasing longitude order.

    Examples
    --------
    .. ipython::
       :okwarning:

       In [0]: import pyku
          ...: ds = pyku.resources.get_test_data('global_data')
          ...: ds.pyku.wrap_longitudes()
    """

    import xarray as xr
    from pyku import meta

    if not meta.has_geographic_coordinates(
        ds
    ) or not meta.has_projection_coordinates(ds):
        raise AssertionError(
            "Dataset must contain both geographic and projection coordinates!"
        )

    _lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)
    _y_name, x_name = meta.get_projection_yx_varnames(ds)

    ds_out = ds
    with xr.set_options(keep_attrs=True):
        if lon_name is not None:
            ds_out = ds_out.assign_coords(
                {lon_name: _wrap_longitude_degrees(ds_out[lon_name])}
            )
        if x_name is not None:
            ds_out = ds_out.sortby(x_name)

    return ds_out


def round_spatial_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Round spatial coordinate values to fix floating-point precision
    misalignments.

    Automatically detects projection (x/y, rlon/rlat) and geographic (lon/lat)
    coordinates and rounds their values to an appropriate number of decimal
    places based on their unit attributes (6 decimals for degrees, 2 decimals
    for meters). This prevents spurious coordinate mismatches caused by
    float32/float64 representation differences during dataset operations.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset containing spatial coordinates to round.

    Returns
    -------
    xarray.Dataset
        A copy of the input dataset with rounded coordinate values.

    Examples
    --------
    .. ipython:: python

        import pyku

        ds = pyku.resources.get_test_data("global_data")
        ds_proj = ds.pyku.project("HYR-LAEA-5")

        # Unrounded coordinate value with floating-point drift
        ds_proj.lon.values[0][0]

        # Cleaned coordinate value after rounding
        ds_rounded = ds_proj.pyku.round_spatial_coordinates()
        ds_rounded.lon.values[0][0]
    """

    import numpy as np

    from pyku import meta

    ds_out = ds.copy()

    y_name, x_name = meta.get_projection_yx_varnames(ds)
    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)

    if meta.has_projection_coordinates(ds):
        x_name_units = (ds[x_name].attrs.get("units") or "").lower()
        y_name_units = (ds[y_name].attrs.get("units") or "").lower()

        is_degree = "degree" in x_name_units and "degree" in y_name_units

        is_meter = x_name_units == "m" and y_name_units == "m"

        logger.debug(f"{is_degree=}")
        logger.debug(f"{is_meter=}")

        if is_degree:
            decimals = 6
        elif is_meter:
            decimals = 2
        else:
            decimals = 6
            logger.warning(f"Cannot read unit, using {decimals=} decimals")

        ds_out = ds_out.assign_coords(
            {
                y_name: (
                    ds_out[y_name].dims,
                    np.round(ds_out[y_name].values, decimals=decimals),
                    ds_out[y_name].attrs,
                ),
                x_name: (
                    ds_out[x_name].dims,
                    np.round(ds_out[x_name].values, decimals=decimals),
                    ds_out[x_name].attrs,
                ),
            }
        )

    if meta.has_geographic_coordinates(ds):
        lat_units = (ds[lat_name].attrs.get("units") or "").lower()
        lon_units = (ds[lon_name].attrs.get("units") or "").lower()

        is_degree = "degree" in lon_units and "degree" in lat_units

        if not is_degree:
            logger.warning(
                f"Geographic coordinates ('{lat_name}', '{lon_name}') do not "
                f"have explicit 'degree' units. (got lat='{lat_units}', "
                f"lon='{lon_units}'). Assuming degrees for rounding."
            )

        ds_out = ds_out.assign_coords(
            {
                lat_name: (
                    ds_out[lat_name].dims,
                    np.round(ds_out[lat_name].values, decimals=6),
                    ds_out[lat_name].attrs,
                ),
                lon_name: (
                    ds_out[lon_name].dims,
                    np.round(ds_out[lon_name].values, decimals=6),
                    ds_out[lon_name].attrs,
                ),
            }
        )

    return ds_out


def is_georeferencing_sorted(ds):
    """Check whether georeferencing coordinates have standard axis ordering.

    The x coordinates (longitude/easting) must increase from left to right,
    and the y coordinates (latitude/northing) must increase from bottom to
    top.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing projection coordinates.

    Returns
    -------
    bool
        Whether coordinates have the ordering described above.

    Raises
    ------
    AssertionError
        If projection coordinates are missing.

    Examples
    --------
    .. ipython::
       :okwarning:

       In [0]: import pyku
          ...: ds = pyku.resources.get_test_data('model_data')
          ...: ds.pyku.is_georeferencing_sorted()
    """

    from pyku import meta

    if not meta.has_projection_coordinates(ds):
        raise AssertionError("Dataset must have projection coordinates!")

    y_name, x_name = meta.get_projection_yx_varnames(ds)
    ds_copy = ds[[y_name, x_name]].copy()

    ds_copy = ds_copy.sortby(x_name, ascending=True)
    ds_copy = ds_copy.sortby(y_name, ascending=False)

    is_sorted = ds_copy[x_name].equals(ds[x_name]) and ds_copy[y_name].equals(
        ds[y_name]
    )

    return bool(is_sorted)


def are_yx_projection_coordinates_strictly_monotonic(ds):
    """Check whether both projection axes are strictly monotonic.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.

    Returns
    -------
    bool
        Whether both x and y coordinates are strictly increasing or strictly
        decreasing. Returns True for unstructured geographic coordinates.

    Examples
    --------
        .. ipython::
           :okwarning:

           In [0]: import pyku
              ...: ds = pyku.resources.get_test_data('model_data')
              ...: ds.pyku.are_yx_projection_coordinates_strictly_monotonic()
    """

    from pyku import meta

    # For unstructured geographic coordinates (e.g., ICON grid), monotonicity
    # is not applicable; returning True by default.

    if meta.has_unstructured_geographic_coordinates(ds):
        return True

    y_name, x_name = meta.get_projection_yx_varnames(ds)

    y_diffs = ds[y_name].diff(dim=y_name)
    x_diffs = ds[x_name].diff(dim=x_name)

    is_y_increasing = (y_diffs > 0).all()
    is_y_decreasing = (y_diffs < 0).all()

    is_x_increasing = (x_diffs > 0).all()
    is_x_decreasing = (x_diffs < 0).all()

    are_strictly_monotonic = bool(is_y_increasing or is_y_decreasing) and bool(
        is_x_increasing or is_x_decreasing
    )

    return are_strictly_monotonic


def sort_georeferencing(ds: xr.Dataset) -> xr.Dataset:
    """Sort georeferencing coordinates from left to right and top to bottom.

    While Pyku can handle any arranging of the data, following this recommended
    structure ensures a more standardized data layout, reducing the likelihood
    of encountering edge cases.

    Parameters
    ----------
    ds : xarray.Dataset
        Input data containing projection coordinates.

    Returns
    -------
    xarray.Dataset
        Data with x increasing and y decreasing.

    Raises
    ------
    AssertionError
        If projection coordinates are missing.

    Examples
    --------
        .. ipython::
           :okwarning:

           @savefig geo_sort_georeferencing.png width=5in scale=70
           In [0]: import matplotlib.pyplot as plt
              ...: import pyku
              ...:
              ...: plt.close('all')
              ...:
              ...: # Get coordinate reference system of original data
              ...: # ------------------------------------------------
              ...:
              ...: ccrs_original = (
              ...:     pyku.resources.get_test_data('model_data')
              ...:     .pyku.get_area_def()
              ...:     .to_cartopy_crs()
              ...: )
              ...:
              ...: # Get coordinate reference system of sorted data
              ...: # ----------------------------------------------
              ...:
              ...: ccrs_sorted = (
              ...:     pyku.resources.get_test_data('model_data')
              ...:     .pyku.sort_georeferencing()
              ...:     .pyku.get_area_def()
              ...:     .to_cartopy_crs()
              ...: )
              ...:
              ...: # Plot side-by-side
              ...: # -----------------
              ...:
              ...: plt.figure(figsize=(10, 5))
              ...:
              ...: ax1 = plt.subplot(2, 2, 1, projection=ccrs_original)
              ...: ax1.set_title('original')
              ...: ax1.set_global()
              ...: ax1.coastlines('auto')
              ...: ax1.gridlines()
              ...:
              ...: ax2 = plt.subplot(2, 1, 1, projection=ccrs_sorted)
              ...: ax2.set_title('sorted')
              ...: ax2.set_global()
              ...: ax2.coastlines('auto')
              ...: ax2.gridlines()
    """

    from pyku import meta

    if not meta.has_projection_coordinates(ds):
        raise AssertionError("Data must have projection coordinates!")

    y_name, x_name = meta.get_projection_yx_varnames(ds)

    ds_copy = ds.copy()

    ds_copy = ds_copy.sortby(x_name, ascending=True)
    ds_copy = ds_copy.sortby(y_name, ascending=False)

    return ds_copy


def _get_area_def_from_crs_cf(
    ds: xr.Dataset,
) -> AreaDefinition | None:
    """Get an area definition from CF metadata.

    If the Dataset has one identifiable CRS but no ``grid_mapping`` link, a
    temporary mapping is added to georeferenced variables for area loading.
    The input Dataset is not modified.

    Parameters
    ----------
    ds : xarray.Dataset
        Input Dataset.

    Returns
    -------
    pyresample.geometry.AreaDefinition or None
        Area definition when the metadata can be interpreted, otherwise None.

    Notes
    -----
    This function could distinguish between pure CF metadata and CF metadata
    that uses a WKT definition.
    """

    import pyresample.utils
    from pyproj.exceptions import CRSError

    from pyku import meta

    try:
        crs_varname = meta.get_crs_varname(ds)
        ds_for_cf = ds
        if crs_varname is not None:
            ds_for_cf = ds.copy(deep=False)
            for name in meta.get_geodata_varnames(ds):
                attrs = dict(ds_for_cf[name].attrs)
                attrs["grid_mapping"] = crs_varname
                ds_for_cf[name].attrs = attrs
                ds_for_cf[name].encoding.pop("grid_mapping", None)

        area_def, _cf_info = pyresample.utils.load_cf_area(ds_for_cf)
        return area_def

    except (
        AttributeError,
        CRSError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return None


def _get_area_def_from_global_attrs(
    ds: xr.Dataset,
) -> AreaDefinition | None:
    """Get an area definition from deprecated global attributes.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing ``proj_str`` and ``area_extent`` global
        attributes.

    Returns
    -------
    pyresample.geometry.AreaDefinition or None
        Area definition when both attributes are available, otherwise None.
    """

    from pyresample.geometry import AreaDefinition

    from pyku import meta

    proj_str = ds.attrs.get("proj_str", None)
    area_extent = ds.attrs.get("area_extent", None)

    area_def = None

    if proj_str is not None and area_extent is not None:
        logger.warning("Trying to load custom projection global attrs")

        y_varname, x_varname = meta.get_projection_yx_varnames(ds)

        area_def = AreaDefinition(
            area_id="on-the-fly-area_id",
            description="on-the-fly-description",
            proj_id="on-the-fly-id",
            projection=proj_str,
            height=len(ds[y_varname]),
            width=len(ds[x_varname]),
            area_extent=area_extent,
        )

    return area_def


def _get_area_def_from_crs_proj_str(
    ds: xr.Dataset,
) -> AreaDefinition | None:
    """Get an area definition from a PROJ string in the CRS metadata.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing CRS metadata and one-dimensional projection axes.

    Returns
    -------
    pyresample.geometry.AreaDefinition or None
        Area definition when its CRS and extent can be read, otherwise None.
    """

    from pyproj.exceptions import CRSError
    from pyresample.geometry import AreaDefinition

    from pyku import meta

    try:
        crs_varname = meta.get_crs_varname(ds)

        proj4 = ds[crs_varname].attrs.get("proj4", None)
        proj4_params = ds[crs_varname].attrs.get("proj4_params", None)

        proj_str = proj4_params or proj4
        if proj_str is None:
            return None

        y_varname, x_varname = meta.get_projection_yx_varnames(ds)

        area_extent = get_yx_area_extent(ds)

        area_def = AreaDefinition(
            area_id="on-the-fly-area_id",
            description="on-the-fly-description",
            proj_id="on-the-fly-id",
            projection=proj_str,
            height=len(ds[y_varname]),
            width=len(ds[x_varname]),
            area_extent=area_extent,
        )

        return area_def

    except (
        AttributeError,
        CRSError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return None


def _normalize_projection_dimensions_for_area(
    ds: xr.Dataset,
) -> xr.Dataset:
    """Normalize a temporary view to indexed projection axes.

    Coordinates attached to differently named dimensions are swapped to their
    own dimensions. Regular geographic axes are used when projection
    coordinates are unavailable.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset whose projection coordinates may use different backing
        dimensions.

    Returns
    -------
    xarray.Dataset
        A shallow view with one-dimensional projection axes attached to
        dimensions bearing their coordinate names.
    """

    from pyku import meta

    y_name, x_name = meta.get_projection_yx_varnames(ds)
    dimensions_to_swap = {}
    for coordinate_name in (y_name, x_name):
        if coordinate_name is None or coordinate_name not in ds.coords:
            continue

        coordinate = ds[coordinate_name]
        if coordinate.ndim != 1:
            continue

        dimension_name = coordinate.dims[0]
        if dimension_name != coordinate_name and coordinate_name not in ds.dims:
            dimensions_to_swap[dimension_name] = coordinate_name

    if dimensions_to_swap:
        ds = ds.swap_dims(dimensions_to_swap)
        # Source labels no longer describe the normalized projection axes.
        ds = ds.drop_vars(
            [
                dimension_name
                for dimension_name in dimensions_to_swap
                if dimension_name in ds.coords
            ]
        )

    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds)
    axis_coordinates = {}
    for axis_name, geographic_name in (
        (y_name, lat_name),
        (x_name, lon_name),
    ):
        if (
            axis_name is None
            or axis_name in ds.coords
            or geographic_name is None
            or geographic_name not in ds.coords
        ):
            continue

        geographic_coordinate = ds[geographic_name]
        if geographic_coordinate.ndim == 1:
            axis_coordinates[axis_name] = geographic_coordinate

    if axis_coordinates:
        ds = ds.assign_coords(axis_coordinates)

    return ds


def get_area_def(ds: xr.Dataset) -> AreaDefinition:
    """Get a pyresample area definition from dataset georeferencing.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing projection coordinates and CRS metadata.

    Returns
    -------
    pyresample.geometry.AreaDefinition
        Area definition derived from the dataset.

    Raises
    ------
    ValueError
        If no area definition can be derived.

    Examples
    --------
        .. ipython::
           :okwarning:

           In [0]: import xarray, pyku
              ...: ds = pyku.resources.get_test_data('model_data')
              ...: print(ds.pyku.get_area_def())
    """

    ds_for_area = _normalize_projection_dimensions_for_area(ds)

    if not are_yx_projection_coordinates_strictly_monotonic(ds_for_area):
        logger.warning(
            "Non-monotonic projection coordinates detected. "
            "The calculated area extent may be incorrect."
        )

    area_def = _get_area_def_from_crs_cf(ds_for_area)
    if area_def is not None:
        return area_def

    area_def = _get_area_def_from_crs_proj_str(ds_for_area)
    if area_def is not None:
        return area_def

    area_def = _get_area_def_from_global_attrs(ds_for_area)
    if area_def is not None:
        return area_def

    raise ValueError("Could not read area definition")


def _select_projection_axis_extent(
    ds: xr.Dataset,
    coordinate_name: str,
    lower_bound: float,
    upper_bound: float,
) -> xr.Dataset:
    """Select an inclusive extent along one projection coordinate.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to select from.
    coordinate_name : str
        Name of a one-dimensional projection coordinate.
    lower_bound, upper_bound : float
        Inclusive minimum and maximum coordinate values.

    Returns
    -------
    xarray.Dataset
        Selected data. Unordered axes are sorted ascending first.
    """

    import numpy as np

    coordinate = ds[coordinate_name]
    if coordinate.ndim != 1:
        raise ValueError(
            f"Projection coordinate {coordinate_name!r} must be 1D"
        )

    dimension_name = coordinate.dims[0]
    values = coordinate.values
    ascending_values = np.sort(values)
    descending_values = ascending_values[::-1]
    is_ascending = np.array_equal(values, ascending_values)
    is_descending = np.array_equal(values, descending_values)

    if not is_ascending and not is_descending:
        logger.warning(
            f"Reordering projection coordinate {coordinate_name} "
            "in ascending order"
        )
        ds = ds.sortby(coordinate_name, ascending=True)
        values = ds[coordinate_name].values

    selected_indices = np.flatnonzero(
        (values >= lower_bound) & (values <= upper_bound)
    )
    return ds.isel({dimension_name: selected_indices})


def select_area_extent(
    ds: xr.Dataset,
    lower_left_lat: float | None = None,
    lower_left_lon: float | None = None,
    upper_right_lat: float | None = None,
    upper_right_lon: float | None = None,
) -> xr.Dataset:
    """Select an area extent specified in geographic coordinates.

    The extent is defined by the latitude
    and longitude of the lower-left and upper-right corners.

    Since only indexed coordinates can be selected in xarray, and these are
    typically the y and x projection coordinates rather than geographic
    latitudes and longitudes, this function allows selection based on
    geographic coordinates, which are generally not indexed.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset with projection coordinates and georeferencing.
    lower_left_lat : float, optional
        Latitude of the lower-left corner. Defaults to the dataset extent.
    lower_left_lon : float, optional
        Longitude of the lower-left corner. Defaults to the dataset extent.
    upper_right_lat : float, optional
        Latitude of the upper-right corner. Defaults to the dataset extent.
    upper_right_lon : float, optional
        Longitude of the upper-right corner. Defaults to the dataset extent.

    Returns
    -------
    xarray.Dataset
        Data within the selected projected extent.

    Examples
    --------
        .. ipython::
           :okwarning:

           In [0]: import pyku
              ...: ds = pyku.resources.get_test_data('hyras')
              ...: print(ds.pyku.get_area_def())
              ...:
              ...: ds = ds.pyku.select_area_extent(
              ...:     lower_left_lat=48.0,
              ...:     lower_left_lon=5.0,
              ...:     upper_right_lat=51.0,
              ...:     upper_right_lon=15.0,
              ...: )
              ...:
              ...: ds.isel(time=0).vis.one_map(var='tas')
    """

    import pyproj

    from pyku import meta

    ds_copy = ds.copy()
    ds_for_area = _normalize_projection_dimensions_for_area(ds_copy)
    if meta.has_projection_coordinates(ds_for_area):
        ds_for_area = sort_georeferencing(ds_for_area)

    (
        data_lower_left_lon,
        data_lower_left_lat,
        data_upper_right_lon,
        data_upper_right_lat,
    ) = get_area_def(ds_for_area).area_extent_ll

    if lower_left_lat is None:
        lower_left_lat = data_lower_left_lat
    if lower_left_lon is None:
        lower_left_lon = data_lower_left_lon
    if upper_right_lat is None:
        upper_right_lat = data_upper_right_lat
    if upper_right_lon is None:
        upper_right_lon = data_upper_right_lon

    original_area_def = get_area_def(ds_for_area)

    latlon_to_xy = pyproj.Transformer.from_crs(
        "EPSG:4326", original_area_def.proj_str, always_xy=True
    )

    lower_left_x, lower_left_y = latlon_to_xy.transform(
        lower_left_lon, lower_left_lat
    )

    upper_right_x, upper_right_y = latlon_to_xy.transform(
        upper_right_lon, upper_right_lat
    )

    y_varname, x_varname = meta.get_projection_yx_varnames(ds_copy)
    lat_name, lon_name = meta.get_geographic_latlon_varnames(ds_copy)
    y_selection_coordinate = (
        y_varname if y_varname in ds_copy.coords else lat_name
    )
    x_selection_coordinate = (
        x_varname if x_varname in ds_copy.coords else lon_name
    )

    ds_copy = _select_projection_axis_extent(
        ds_copy,
        x_selection_coordinate,
        lower_left_x,
        upper_right_x,
    )
    ds_copy = _select_projection_axis_extent(
        ds_copy,
        y_selection_coordinate,
        lower_left_y,
        upper_right_y,
    )

    return ds_copy


def select_neighborhood(ds, lat, lon, roi=10000, neighbours=1000, crop=False):
    """Select grid cells within a radius of a geographic point.

    At most ``neighbours`` cells within the radius of influence are retained.
    If fewer cells fall within the radius, only those cells are selected.

    Parameters
    ----------
    ds : xarray.Dataset
        Input georeferenced dataset.
    lat : float
        Geographic latitude of the query point, in degrees.
    lon : float
        Geographic longitude of the query point, in degrees.
    roi : float, default 10000
        Radius of influence, in meters.
    neighbours : int, default 1000
        Maximum number of neighboring cells to select.
    crop : bool, default False
        If True, remove rows and columns containing no selected cells.

    Returns
    -------
    xarray.Dataset
        Copy of the input data with unselected geodata masked, and optionally
        cropped to the selected neighborhood.

    Examples
    --------
        .. ipython::
           :okwarning:

           @savefig geo_select_neighborhood.png scale=70
           In [0]: import pyku
              ...: ds = pyku.resources.get_test_data('hyras')
              ...: selection = ds.pyku.select_neighborhood(
              ...:     lat=51,
              ...:     lon=10,
              ...:     roi=50000,
              ...:     neighbours=1000,
              ...:     crop=False
              ...: )
              ...: selection.vis.mean_map(var='tas')
    """

    import numpy as np
    import pandas as pd
    from pyresample import geometry, kd_tree

    from pyku import meta

    source_area_def = ds.pyku.get_area_def()

    target_area_def = geometry.SwathDefinition(
        lons=[lon],
        lats=[lat],
    )

    _vii, _voi, index_array, distance_array = kd_tree.get_neighbour_info(
        source_area_def,
        target_area_def,
        radius_of_influence=roi,
        neighbours=neighbours,
    )

    # Determine the number of elements within radius of influence

    # The number of elements can be lower than the number of neighbours
    # requested if there are not enough pixels within the radius of influence.

    nelements = len(distance_array[np.isfinite(distance_array)])

    # Get the 2D numpy arrays of y/x projection coordinates

    ys, xs = ds.pyku.get_yx()

    # Edge case

    # When querying the index array for multiple points (e.g., 5 nearest
    # neighbors), the result is typically a 2D array like [[28419, 28420,
    # 28660, 28659, 28179]]. However, when querying a single point, the result
    # is a 1D array like [28419]. This requires handling to account for this
    # edge case.

    if index_array.ndim == 1:
        index_array = index_array[np.newaxis, :]

    ys = ys.flatten()[index_array[0][0:nelements]]
    xs = xs.flatten()[index_array[0][0:nelements]]

    y_name, x_name = meta.get_projection_yx_varnames(ds)
    coords = list(zip(xs, ys, strict=True))
    coords = pd.DataFrame(coords, columns=[x_name, y_name])

    flag = (
        coords.assign(flag=1)
        .set_index([x_name, y_name])
        .flag.to_xarray()
        .fillna(0)
    )

    # Reindex based on the y/x projection coordinates of the original data

    flag = flag.reindex({x_name: ds[x_name], y_name: ds[y_name]}, fill_value=0)

    ds_copy = ds.copy()
    for varname in meta.get_geodata_varnames(ds_copy):
        ds_copy[varname] = ds_copy[varname].where(flag)

    if crop:
        ds_copy = ds_copy.dropna(dim=x_name, how="all")
        ds_copy = ds_copy.dropna(dim=y_name, how="all")

    return ds_copy


def _resampling_nearest_from_swath_to_grid(
    in_arr, source_swath, target_grid, roi, chunks, use_dask=True
):
    """Resample swath data to a grid using nearest neighbors.

    Parameters
    ----------
    in_arr : dask.array.Array
        Input data with its leading dimension representing blocks.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_grid : pyresample.geometry.AreaDefinition
        Target grid geometry.
    roi : float
        Radius of influence, in meters.
    chunks : tuple
        Output chunk sizes passed to ``dask.array.map_blocks``.
    use_dask : bool, default True
        If True, return a lazily resampled Dask array; otherwise compute it.

    Returns
    -------
    dask.array.Array or numpy.ndarray
        Resampled data.
    """

    import dask
    import numpy as np
    from pyresample import kd_tree

    logger.warning("Experimental function")

    valid_input_index, valid_output_index, index_array, _distance_array = (
        kd_tree.get_neighbour_info(source_swath, target_grid, roi, neighbours=1)
    )

    def block_resampling(arr):
        """Resample each leading-axis block to the target grid.

        Parameters
        ----------
        arr : numpy.ndarray
            Input array whose first axis indexes blocks.

        Returns
        -------
        numpy.ndarray
            Resampled blocks stacked along the leading axis.
        """

        results = []

        for idx in range(arr.shape[0]):
            cut_arr = arr[idx]

            out_arr = kd_tree.get_sample_from_neighbour_info(
                "nn",
                target_grid.shape,
                cut_arr,
                valid_input_index,
                valid_output_index,
                index_array,
                fill_value=np.nan,
            )

            results.append(out_arr)

        return np.stack(results, axis=0)

    if use_dask is True:
        out_arr = dask.array.map_blocks(
            block_resampling, in_arr, chunks=chunks, dtype=in_arr.dtype
        )

    else:
        out_arr = block_resampling(in_arr.compute())

    return out_arr


def _resampling_idw_from_swath_to_swath(
    in_arr,
    source_swath,
    target_swath,
    roi,
    chunks,
    use_dask=True,
    power_parameter=None,
    neighbours=None,
):
    """Resample swath data with inverse-distance weighting.

    Parameters
    ----------
    in_arr : dask.array.Array
        Input data with its leading dimension representing blocks.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_swath : pyresample.geometry.SwathDefinition
        Target swath geometry.
    roi : float
        Radius of influence, in meters.
    chunks : tuple
        Output chunk sizes passed to ``dask.array.map_blocks``.
    use_dask : bool, default True
        If True, return a lazily resampled Dask array; otherwise compute it.
    power_parameter : float, optional
        Exponent used in inverse-distance weights.
    neighbours : int, optional
        Number of neighbors used for each target point. Defaults to 8.

    Returns
    -------
    dask.array.Array or numpy.ndarray
        Resampled data.
    """

    import dask
    import numpy as np
    from pyresample import kd_tree

    if neighbours is None:
        neighbours = 8

    def block_resampling(arr):
        """Apply inverse-distance resampling to one data block.

        Parameters
        ----------
        arr : numpy.ndarray
            Input array whose first axis indexes blocks.

        Returns
        -------
        numpy.ndarray
            Resampled blocks stacked along the leading axis.
        """

        def wf(r):
            """Compute inverse-distance weights for neighbor distances.

            Parameters
            ----------
            r : numpy.ndarray
                Distances from target points to source neighbors.

            Returns
            -------
            numpy.ndarray
                Inverse-distance weights with zero distances protected.
            """
            # Avoid division by zero by setting a mask
            return np.where(r < 1e-15, 1e15, 1.0 / (r**power_parameter))

        wfs = [wf for idx in range(arr.shape[0])]

        arr = np.moveaxis(arr, 0, -1)

        out_arr = kd_tree.resample_custom(
            source_swath,
            arr,
            target_swath,
            radius_of_influence=roi,
            weight_funcs=wfs,
            neighbours=neighbours,
        )

        out_arr = np.moveaxis(out_arr, -1, 0)

        return out_arr

    if use_dask is True:
        out_arr = dask.array.map_blocks(
            block_resampling, in_arr, chunks=chunks, dtype=in_arr.dtype
        )

    else:
        out_arr = block_resampling(in_arr.compute())

    return out_arr


def _resampling_nearest_from_swath_to_swath(
    in_arr, source_swath, target_swath, roi, chunks, use_dask=True
):
    """Resample swath data to a target swath using nearest neighbors.

    Parameters
    ----------
    in_arr : dask.array.Array
        Input data with its leading dimension representing blocks.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_swath : pyresample.geometry.SwathDefinition
        Target swath geometry.
    roi : float
        Radius of influence, in meters.
    chunks : tuple
        Output chunk sizes passed to ``dask.array.map_blocks``.
    use_dask : bool, default True
        If True, return a lazily resampled Dask array; otherwise compute it.

    Returns
    -------
    dask.array.Array or numpy.ndarray
        Resampled data.
    """

    import dask
    import numpy as np
    from pyresample import kd_tree

    valid_input_index, valid_output_index, index_array, _distance_array = (
        kd_tree.get_neighbour_info(
            source_swath, target_swath, roi, neighbours=1
        )
    )

    def block_resampling(arr):
        """Resample one data block to the target swath.

        Parameters
        ----------
        arr : numpy.ndarray
            Input array whose first axis indexes blocks.

        Returns
        -------
        numpy.ndarray
            Resampled block with the leading axis restored.
        """

        arr = np.moveaxis(arr, 0, -1)

        out_arr = kd_tree.get_sample_from_neighbour_info(
            "nn",
            target_swath.shape,
            arr,
            valid_input_index,
            valid_output_index,
            index_array,
            fill_value=np.nan,
        )

        out_arr = np.moveaxis(out_arr, -1, 0)

        return out_arr

    if use_dask is True:
        out_arr = dask.array.map_blocks(
            block_resampling, in_arr, chunks=chunks, dtype=in_arr.dtype
        )

    else:
        out_arr = block_resampling(in_arr.compute())

    return out_arr


def _resampling_nearest_from_swath_to_swath_legacy(
    in_arr, source_swath, target_swath, roi, chunks, use_dask=True
):
    """Resample swath data with the legacy nearest-neighbor interface.

    Parameters
    ----------
    in_arr : dask.array.Array
        Input data with its leading dimension representing blocks.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_swath : pyresample.geometry.SwathDefinition
        Target swath geometry.
    roi : float
        Radius of influence, in meters.
    chunks : tuple
        Output chunk sizes passed to ``dask.array.map_blocks``.
    use_dask : bool, default True
        If True, return a lazily resampled Dask array; otherwise compute it.

    Returns
    -------
    dask.array.Array or numpy.ndarray
        Resampled data.
    """

    import dask
    import numpy as np
    from pyresample.image import ImageContainerNearest
    from pyresample.utils import generate_nearest_neighbour_linesample_arrays

    row_indices, col_indices = generate_nearest_neighbour_linesample_arrays(
        source_swath, target_swath, radius_of_influence=roi
    )

    def block_resampling(arr):
        """Apply legacy nearest-neighbor resampling to each block.

        Parameters
        ----------
        arr : numpy.ndarray
            Input array whose first axis indexes blocks.

        Returns
        -------
        numpy.ndarray
            Resampled blocks stacked along the leading axis.
        """

        results = []

        for idx in range(arr.shape[0]):
            img_con = ImageContainerNearest(
                arr[idx],
                source_swath,
                fill_value=None,
                radius_of_influence=roi,
            )

            out_arr = img_con.get_array_from_linesample(
                row_indices, col_indices
            )

            results.append(out_arr)

        return np.stack(results, axis=0)

    if use_dask is True:
        out_arr = dask.array.map_blocks(
            block_resampling, in_arr, chunks=chunks, dtype=in_arr.dtype
        )

    else:
        out_arr = block_resampling(in_arr.compute())

    return out_arr


def _resampling_bilinear_from_swath_to_swath_legacy(
    in_arr, source_swath, target_swath, roi, chunks, use_dask=True
):
    """Resample swath data with the legacy bilinear interface.

    Parameters
    ----------
    in_arr : dask.array.Array
        Input data with its leading dimension representing blocks.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_swath : pyresample.geometry.SwathDefinition
        Target swath geometry.
    roi : float
        Radius of influence, in meters.
    chunks : tuple
        Output chunk sizes passed to ``dask.array.map_blocks``.
    use_dask : bool, default True
        If True, return a lazily resampled Dask array; otherwise compute it.

    Returns
    -------
    dask.array.Array or numpy.ndarray
        Resampled data.
    """

    import dask
    import numpy as np
    from pyresample.image import ImageContainerBilinear
    from pyresample.utils import generate_nearest_neighbour_linesample_arrays

    logger.warning("Using legacy bilinear resampling from swath to swath")

    row_indices, col_indices = generate_nearest_neighbour_linesample_arrays(
        source_swath, target_swath, radius_of_influence=roi
    )

    def block_resampling(arr):
        """Apply legacy bilinear resampling to each data block.

        Parameters
        ----------
        arr : numpy.ndarray
            Input array whose first axis indexes blocks.

        Returns
        -------
        numpy.ndarray
            Resampled blocks stacked along the leading axis.
        """

        results = []

        for idx in range(arr.shape[0]):
            cut_arr = arr[idx]

            img_con = ImageContainerBilinear(
                cut_arr,
                source_swath,
                fill_value=None,
                radius_of_influence=roi,
            )

            out_arr = img_con.get_array_from_linesample(
                row_indices, col_indices
            )

            results.append(out_arr)

        return np.stack(results, axis=0)

    if use_dask is True:
        out_arr = dask.array.map_blocks(
            block_resampling, in_arr, chunks=chunks, dtype=in_arr.dtype
        )

    else:
        out_arr = block_resampling(in_arr.compute())

    return out_arr


def _resampling_bilinear_from_swath_to_grid(
    in_da, source_swath, target_grid, roi, neighbours=None
):
    """Resample a swath DataArray to a grid using bilinear interpolation.

    Parameters
    ----------
    in_da : xarray.DataArray
        Input data with projection-coordinate dimensions.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_grid : pyresample.geometry.AreaDefinition
        Target grid geometry.
    roi : float
        Radius of influence, in meters.
    neighbours : int, optional
        Number of neighbors used by the bilinear resampler. Defaults to 32.

    Returns
    -------
    xarray.DataArray
        Resampled data.

    Notes
    -----
    The pyresample xarray implementation handles block resampling internally.
    """

    from pyresample.bilinear import XArrayBilinearResampler

    from pyku import meta

    if neighbours is None:
        neighbours = 32

    # The function XArrayBilinearResampler only needs y and x projection
    # coordinates dimension name but these shall be named 'y' and 'x'

    y_name, x_name = meta.get_projection_yx_varnames(in_da)

    if y_name is None:
        logger.warning("Could not find y projection coordinates")

    if x_name is None:
        logger.warning("Could not find x projection coordinates")

    in_da = in_da.rename({y_name: "y", x_name: "x"})

    resampler = XArrayBilinearResampler(
        source_swath, target_grid, roi, neighbours=neighbours, reduce_data=False
    )

    result = resampler.resample(in_da, fill_value=None)

    return result


def _resampling_bilinear_from_swath_to_grid_legacy(
    in_arr, source_swath, target_grid, roi, chunks, use_dask=True
):
    """Resample swath data to a grid with legacy bilinear interpolation.

    Parameters
    ----------
    in_arr : dask.array.Array
        Input data with its leading dimension representing blocks.
    source_swath : pyresample.geometry.SwathDefinition
        Source swath geometry.
    target_grid : pyresample.geometry.AreaDefinition
        Target grid geometry.
    roi : float
        Radius of influence, in meters.
    chunks : tuple
        Output chunk sizes passed to ``dask.array.map_blocks``.
    use_dask : bool, default True
        If True, return a lazily resampled Dask array; otherwise compute it.

    Returns
    -------
    dask.array.Array or numpy.ndarray
        Resampled data.
    """

    import dask
    import numpy as np
    from pyresample.image import ImageContainerBilinear

    def block_resampling(arr):
        """Apply legacy bilinear resampling to one data block.

        Parameters
        ----------
        arr : numpy.ndarray
            Input array whose first axis indexes blocks.

        Returns
        -------
        numpy.ndarray
            Resampled block with the leading axis restored.
        """

        arr = np.nan_to_num(arr)
        arr = np.moveaxis(arr, 0, -1)

        img_con = ImageContainerBilinear(
            arr,
            source_swath,
            fill_value=None,
            radius_of_influence=roi,
        )

        out_arr = img_con.resample(target_grid).image_data

        out_arr = np.moveaxis(out_arr, -1, 0)

        return out_arr

    if use_dask is True:
        out_arr = dask.array.map_blocks(
            block_resampling, in_arr, chunks=chunks, dtype=in_arr.dtype
        )

    else:
        out_arr = block_resampling(in_arr.compute())

    return out_arr


def _add_cf_georeferencing(
    ds: xr.Dataset,
    area_def: AreaDefinition,
) -> tuple[xr.Dataset, str]:
    """Add CF-compliant or fallback georeferencing metadata to a dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset to enrich with coordinate reference system (CRS)
        metadata.
    area_def : pyresample.geometry.AreaDefinition
        Target area definition supplying projection and geometry information.

    Returns
    -------
    tuple[xarray.Dataset, str]
        Dataset with attached CRS coordinate and updated spatial attributes,
        and the name of the installed CRS variable.

    Notes
    -----
    CF-compliant georeferencing is only included if the area ID of the
    projection is predefined in the pyku configuration files.
    """

    import numpy as np

    import xarray as xr
    from pyku import drs

    areas_cf_definitions = get_areas_cf_definitions()
    area_id = area_def.area_id

    if area_id in areas_cf_definitions:
        cf_def = areas_cf_definitions[area_id]
        crs_varname = cf_def["crs_name"]

        cf_crs = xr.DataArray(
            np.array(1, dtype="int32"),
            name=crs_varname,
            attrs=cf_def.get("crs_data"),
        )

        x_name = cf_def.get("x_coordinate", "x")
        y_name = cf_def.get("y_coordinate", "y")

        rename_dict = {}
        if "x" in ds.coords and x_name != "x":
            rename_dict["x"] = x_name
        if "y" in ds.coords and y_name != "y":
            rename_dict["y"] = y_name

        if rename_dict:
            ds = ds.rename(rename_dict)

        ds = drs._to_cmor_attrs_coords(ds)

        ds = ds.assign(**{crs_varname: cf_crs})

        ds.attrs["CORDEX_domain"] = cf_def.get("CORDEX_domain", "undefined")

    else:
        logger.warning("No CF-conform georeferencing available.")
        crs_varname = "crs"

        default_crs = xr.DataArray(
            np.array(1, dtype="int32"),
            name="crs",
            attrs={
                "proj_str": area_def.proj_str,
                "proj4_string": area_def.proj4_string,
                "proj4": area_def.proj4_string,
                "proj4_params": area_def.proj4_string,
                "crs_wkt": area_def.crs_wkt,
                "spatial_ref": area_def.crs_wkt,
            },
        )

        ds = ds.assign(crs=default_crs)

    return ds, crs_varname


def _get_target_grid_coordinates(
    area_def: AreaDefinition,
) -> tuple[Any, Any, Any, Any]:
    """Build target projection axes and corresponding geographic coordinates.

    Parameters
    ----------
    area_def : pyresample.geometry.AreaDefinition
        Target grid geometry.

    Returns
    -------
    tuple of numpy.ndarray
        One-dimensional y and x axes followed by two-dimensional longitude
        and latitude arrays.
    """

    from pyproj import CRS, Transformer

    epsg4326 = CRS("EPSG:4326")
    transformer = Transformer.from_crs(
        area_def.proj_str,
        epsg4326,
        always_xy=True,
    )
    out_x, out_y = area_def.get_proj_coords()
    out_lons, out_lats = transformer.transform(out_x, out_y)

    return out_y[:, 0], out_x[0], out_lons, out_lats


def _get_source_spatial_dimensions(
    ds: xr.Dataset,
) -> tuple[str, ...]:
    """Return source dimensions in the order used by its swath coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Normalized source dataset.

    Returns
    -------
    tuple of str
        Backing dimensions in swath order.
    """

    from pyku import meta

    y_name, x_name = meta.get_projection_yx_varnames(ds)
    if (
        y_name is not None
        and x_name is not None
        and y_name in ds.coords
        and x_name in ds.coords
        and ds[y_name].ndim == 1
        and ds[x_name].ndim == 1
    ):
        return ds[y_name].dims + ds[x_name].dims

    lat_name, _ = meta.get_geographic_latlon_varnames(ds)
    if lat_name is not None and lat_name in ds.coords:
        return ds[lat_name].dims

    return ()


def _resample_projected_variable(
    in_da: xr.DataArray,
    source_spatial_dimensions: tuple[str, ...],
    source_swath: Any,
    target_swath: Any,
    target_grid: AreaDefinition,
    target_shape: tuple[int, int],
    roi: float,
    method: str,
    use_dask: bool,
    power_parameter: float | None,
    neighbours: int | None,
    xesmf_module: Any | None,
    xesmf_target: xr.Dataset | None,
) -> Any:
    """Resample one geodata variable with its selected backend.

    Parameters
    ----------
    in_da : xarray.DataArray
        Spatial input variable.
    source_spatial_dimensions : tuple of str
        Source dimensions in swath order.
    source_swath : pyresample.geometry.SwathDefinition
        Source geographic geometry.
    target_swath : pyresample.geometry.SwathDefinition
        Target geographic geometry.
    target_grid : pyresample.geometry.AreaDefinition
        Target projected grid.
    target_shape : tuple of int
        Target grid shape as ``(ny, nx)``.
    roi : float
        Radius of influence, in meters.
    method : str
        Validated pyku resampling method name.
    use_dask : bool
        Whether to retain lazy Dask resampling where supported.
    power_parameter : float or None
        Inverse-distance weighting exponent.
    neighbours : int or None
        Number of neighbors requested by the selected resampler.
    xesmf_module : module or None
        Imported xESMF module, or None when the optional dependency is absent.
    xesmf_target : xarray.Dataset or None
        Target grid prepared once for an xESMF projection call.

    Returns
    -------
    Any
        Resampled data reshaped to the original non-spatial dimensions and
        target grid dimensions.
    """

    import dask.array as dk
    import numpy as np

    out_ny, out_nx = target_shape
    in_shape = in_da.shape
    spatial_ndim = len(source_spatial_dimensions)
    output_shape = (*in_shape[:-spatial_ndim], out_ny, out_nx)

    if isinstance(in_da.data, np.ndarray):
        in_arr = dk.from_array(in_da.data)
    else:
        in_arr = in_da.data

    if spatial_ndim == 1:
        in_arr = in_arr.reshape(-1, in_shape[-1])
    else:
        in_arr = in_arr.reshape(-1, in_shape[-2], in_shape[-1])

    if method in {
        "pyresample_bilinear",
        "pyresample_bilinear_swath_to_grid",
    }:
        out_da = _resampling_bilinear_from_swath_to_grid(
            in_da,
            source_swath=source_swath,
            target_grid=target_grid,
            roi=roi,
            neighbours=neighbours,
        )
        out_arr = out_da.data
    elif method == "pyresample_nearest_neighbor":
        out_arr = _resampling_nearest_from_swath_to_swath(
            in_arr,
            source_swath=source_swath,
            target_swath=target_swath,
            roi=roi,
            chunks=(in_arr.chunks[0], (out_ny,), (out_nx,)),
            use_dask=use_dask,
        )
    elif method == "pyresample_idw":
        out_arr = _resampling_idw_from_swath_to_swath(
            in_arr,
            source_swath=source_swath,
            target_swath=target_swath,
            roi=roi,
            chunks=(in_arr.chunks[0], (out_ny,), (out_nx,)),
            use_dask=use_dask,
            power_parameter=power_parameter,
            neighbours=neighbours,
        )
    elif method in {
        "esmf_bilinear",
        "esmf_conservative",
        "esmf_conservative_normed",
        "esmf_patch",
        "esmf_nearest_s2d",
        "esmf_nearest_d2s",
    }:
        backend_method = {
            "esmf_bilinear": "bilinear",
            "esmf_conservative": "conservative",
            "esmf_conservative_normed": "conservative_normed",
            "esmf_patch": "patch",
            "esmf_nearest_s2d": "nearest_s2d",
            "esmf_nearest_d2s": "nearest_d2s",
        }[method]

        if xesmf_module is None:
            raise ImportError(
                "xesmf and esmpy for conservative resampling are not "
                "installed by default. ESMF binaries must first be "
                "compiled and installed first! For installation "
                "instructions, see the pyku documentation. "
            )

        if xesmf_target is None:
            raise RuntimeError("xESMF target grid was not prepared")
        data_in_regridder_format = set_latlon_bounds(in_da.to_dataset())

        regridder = xesmf_module.Regridder(
            data_in_regridder_format,
            xesmf_target,
            method=backend_method,
        )
        out_da = regridder(data_in_regridder_format, keep_attrs=True)[
            in_da.name
        ]
        out_arr = out_da.data
    elif method == "pyresample_bilinear_swath_to_grid":
        out_da = _resampling_bilinear_from_swath_to_grid(
            in_da,
            source_swath=source_swath,
            target_grid=target_grid,
            roi=roi,
        )
        if use_dask is not True:
            logger.warning("use_dask=False not implemented and ignored")
        out_arr = out_da.data
    elif method == "pyresample_bilinear_swath_to_grid_legacy":
        out_arr = _resampling_bilinear_from_swath_to_grid_legacy(
            in_arr,
            source_swath=source_swath,
            target_grid=target_grid,
            roi=roi,
            chunks=(in_arr.chunks[0], (out_ny,), (out_nx,)),
            use_dask=use_dask,
        )
    elif method == "pyresample_bilinear_swath_to_swath_legacy":
        out_arr = _resampling_bilinear_from_swath_to_swath_legacy(
            in_arr,
            source_swath=source_swath,
            target_swath=target_swath,
            roi=roi,
            chunks=(in_arr.chunks[0], (out_ny,), (out_nx,)),
            use_dask=use_dask,
        )
    elif method == "pyresample_nearest_neighbor_legacy":
        out_arr = _resampling_nearest_from_swath_to_swath_legacy(
            in_arr,
            source_swath=source_swath,
            target_swath=target_swath,
            roi=roi,
            chunks=(in_arr.chunks[0], (out_ny,), (out_nx,)),
            use_dask=use_dask,
        )
    else:
        raise NotImplementedError(
            f"Method {method} not implemented. 'nearest_neighbor'",
            "'bilinear' and 'idw' are available.",
        )

    return out_arr.reshape(output_shape)


def _build_projected_data_array(
    in_da: xr.DataArray,
    in_ds: xr.Dataset,
    source_spatial_dimensions: tuple[str, ...],
    out_arr: Any,
    out_area_def: AreaDefinition,
    out_y: Any,
    out_x: Any,
    out_lons: Any,
    out_lats: Any,
    areas_cf_definitions: dict[str, Any],
) -> xr.DataArray:
    """Rebuild a resampled variable with target coordinates and metadata.

    Parameters
    ----------
    in_da : xarray.DataArray
        Original variable, providing its non-spatial coordinates and attrs.
    in_ds : xarray.Dataset
        Source dataset, used to identify spatial coordinates and dimensions.
    source_spatial_dimensions : tuple of str
        Source dimensions in swath order.
    out_arr : array-like
        Resampled values.
    out_area_def : pyresample.geometry.AreaDefinition
        Target grid geometry.
    out_y, out_x : array-like
        One-dimensional target projection axes.
    out_lons, out_lats : array-like
        Two-dimensional target longitude and latitude coordinates.
    areas_cf_definitions : dict
        CF definitions used to choose target coordinate names.

    Returns
    -------
    xarray.DataArray
        Resampled variable with its target grid coordinates and metadata.
    """

    import copy

    import xarray as xr
    from pyku import meta

    out_coords = dict(in_da.coords)
    for element in meta.get_geographic_latlon_varnames(in_ds):
        out_coords.pop(element, None)
    for element in meta.get_projection_yx_varnames(in_ds):
        out_coords.pop(element, None)
    for element in meta.get_spatial_vertices_varnames(in_ds):
        out_coords.pop(element, None)
    out_coords.pop("nlat", None)
    out_coords.pop("nlon", None)

    source_spatial_coordinate_dimensions = set()
    for coordinate_name in (
        *meta.get_geographic_latlon_varnames(in_ds),
        *meta.get_projection_yx_varnames(in_ds),
        *meta.get_spatial_vertices_varnames(in_ds),
    ):
        if coordinate_name is not None and coordinate_name in in_ds:
            source_spatial_coordinate_dimensions.update(
                in_ds[coordinate_name].dims
            )

    out_coords = {
        name: coordinate
        for name, coordinate in out_coords.items()
        if not source_spatial_coordinate_dimensions.intersection(
            coordinate.dims
        )
    }

    out_coords["y"] = (["y"], out_y)
    out_coords["x"] = (["x"], out_x)
    out_coords["lat"] = (["y", "x"], out_lats)
    out_coords["lon"] = (["y", "x"], out_lons)

    out_attrs = copy.deepcopy(in_da.attrs)
    for attr_name in (
        "grid",
        "grid_mapping",
        "CoordinateSystems",
        "esri_pe_string",
    ):
        out_attrs.pop(attr_name, None)

    out_area_id = out_area_def.area_id
    if out_area_id in areas_cf_definitions:
        out_attrs["grid_mapping"] = areas_cf_definitions[out_area_id][
            "crs_name"
        ]

    source_spatial_dimensions = set(source_spatial_dimensions)
    out_dims = tuple(
        dimension
        for dimension in in_da.dims
        if dimension not in source_spatial_dimensions
    ) + ("y", "x")

    out_da = xr.DataArray(
        name=in_da.name,
        data=out_arr,
        dims=out_dims,
        coords=out_coords,
        attrs=out_attrs,
    )

    if out_area_id in areas_cf_definitions:
        cf_def = areas_cf_definitions[out_area_id]
        y_name = cf_def.get("y_coordinate", "y")
        x_name = cf_def.get("x_coordinate", "x")
        rename_dict = {}
        if y_name != "y":
            rename_dict["y"] = y_name
        if x_name != "x":
            rename_dict["x"] = x_name
        if rename_dict:
            out_da = out_da.rename(rename_dict)

    y_name, x_name = meta.get_projection_yx_varnames(out_da)
    lat_name, lon_name = meta.get_geographic_latlon_varnames(out_da)
    for coord_name in (lat_name, lon_name, y_name, x_name):
        out_da.coords[coord_name].attrs = PYKU_RESOURCES.get_value(
            "coordinates",
            coord_name,
        )["attrs"]

    return out_da


def project(
    ds: xr.Dataset,
    area_def: AreaDefinition | str | xr.Dataset | None = None,
    roi: float = 1e6,
    method: str = "nearest_neighbor",
    use_dask: bool = True,
    area_file: str | PathLike[str] | None = None,
    keep_mask: bool = False,
    power_parameter: float | None = None,
    neighbours: int | None = None,
) -> xr.Dataset:
    """Project a dataset to a target projection.

    Parameters
    ----------
    ds : xarray.Dataset
        Input georeferenced dataset.
    area_def : pyresample.geometry.AreaDefinition or str
        Target area definition or standard area name. A value must be
        supplied; the default ``None`` is not a valid target.
    roi : float, default 1e6
        Radius of influence for neighbor calculations, in meters. A value at
        least five times the data resolution can help avoid gaps; smaller
        values may improve speed.
    method : str, default 'nearest_neighbor'
        Resampling method. Short names are ``nearest_neighbor``, ``bilinear``,
        ``idw``, and ``conservative``. Explicit backend method names are
        ``pyresample_nearest_neighbor``, ``pyresample_bilinear``,
        ``pyresample_idw``, ``esmf_bilinear``, ``esmf_conservative``,
        ``esmf_conservative_normed``, ``esmf_patch``, ``esmf_nearest_s2d``,
        ``esmf_nearest_d2s``, ``pyresample_bilinear_swath_to_grid``,
        ``pyresample_bilinear_swath_to_grid_legacy``,
        ``pyresample_bilinear_swath_to_swath_legacy``, and
        ``pyresample_nearest_neighbor_legacy``. IDW requires
        ``power_parameter``.
    area_file : str, path-like, or None, default None
        Area configuration file used when ``area_def`` is a standard area
        name.
    use_dask : bool, default True
        Whether to use Dask for block resampling where supported.
    keep_mask : bool, default False
        Preserve and apply the source mask when projecting to an area larger
        than the original. Without a mask, nearest-neighbor methods can fill
        target cells outside the source footprint with the nearest value.
    power_parameter : float or None, default None
        Exponent for inverse-distance weighting. A starting value can be 2.5;
        ignored by other interpolation methods.
    neighbours : int or None, default None
        Number of neighbors considered for each target point. The default
        depends on the interpolation method.

    Returns
    -------
    xarray.Dataset
        Dataset projected to the target area.

    Examples
    --------

        .. ipython::
           :okwarning:

           @savefig geo_project_standard.png width=4in scale=70
           In [0]: import pyku
              ...:
              ...: # Select first timestep and wrap longitudes of global data
              ...: ds = (
              ...:     pyku.resources.get_test_data('global_data')
              ...:     .isel(time=0)
              ...: )
              ...:
              ...: # Project to HYRAS grid
              ...: projected = ds.pyku.project(area_def='EUR-44')
              ...:
              ...: # Plot
              ...: projected.vis.one_map(var='tas')

        .. ipython::
           :okwarning:

           @savefig geo_project_bilinear.png width=4in scale=70
           In [0]: import pyku
              ...:
              ...: # Select first timestep and wrap longitudes of global data
              ...: ds = (
              ...:     pyku.resources.get_test_data('global_data')
              ...:     .isel(time=0)
              ...: )
              ...:
              ...: # Project to HYRAS grid
              ...: projected = ds.pyku.project(
              ...:    area_def='HYR-LAEA-5',
              ...:    method='bilinear'
              ...: )
              ...:
              ...: # Plot
              ...: projected.vis.one_map(var='tas')

        .. ipython::
           :okwarning:

           @savefig geo_project_idw.png width=4in scale=70
           In [0]: import pyku
              ...:
              ...: # Select first timestep and wrap longitudes of global data
              ...: ds = (
              ...:    pyku.resources.get_test_data('global_data')
              ...:    .isel(time=0)
              ...: )
              ...:
              ...: # Project to HYRAS grid
              ...: projected = ds.pyku.project(
              ...:    area_def='DWD_RADOLAN_900x900',
              ...:    method='idw',
              ...:    roi=500000,
              ...:    power_parameter=1
              ...: )
              ...:
              ...: # Plot
              ...: projected.vis.one_map(var='tas')
    """

    # Swath resampling is preferred, but grid resampling remains available for
    # methods that need it.

    import pyresample
    from pyresample import geometry

    import xarray as xr
    from pyku import features, mask, meta

    try:
        import xesmf as xesmf_module
    except ImportError:
        xesmf_module = None

    in_ds = _normalize_projection_dimensions_for_area(ds.copy())
    out_area_def = area_def

    valid_methods = [
        "pyresample_nearest_neighbor",
        "pyresample_bilinear",
        "pyresample_idw",
        "esmf_bilinear",
        "esmf_conservative",
        "esmf_conservative_normed",
        "esmf_patch",
        "esmf_nearest_s2d",
        "esmf_nearest_d2s",
        "pyresample_bilinear_swath_to_grid",
        "pyresample_bilinear_swath_to_grid_legacy",
        "pyresample_bilinear_swath_to_swath_legacy",
        "pyresample_nearest_neighbor_legacy",
    ]

    default_methods = ["nearest_neighbor", "bilinear", "idw", "conservative"]

    if method == "nearest_neighbor":
        method = "pyresample_nearest_neighbor"
    if method == "bilinear":
        method = "pyresample_bilinear"
    if method == "idw":
        method = "pyresample_idw"
    if method == "conservative":
        method = "esmf_conservative"

    # Get target area definition

    # Validate projection and retrieve area definition. If out_area_def is a
    # string, it is matched against current and deprecated names in the pyku
    # configuration. Returns a pyresample.AreaDefinition object.

    if isinstance(out_area_def, str):
        valid_areas = list_standard_areas()

        if out_area_def in DEPRECATED_PROJECTIONS:
            new_name = DEPRECATED_PROJECTIONS[out_area_def]
            raise ValueError(
                f"Projection '{out_area_def}' is deprecated and has been "
                f"removed. Please use '{new_name}' instead."
            )

        if out_area_def not in valid_areas:
            raise ValueError(
                f"Invalid projection: '{out_area_def}'. "
                "Must be one of the predefined pyku areas: "
                f"{', '.join(valid_areas)}"
            )

        out_area_def = load_area_def(out_area_def, area_file)

    elif isinstance(out_area_def, pyresample.AreaDefinition):
        pass
    else:
        raise TypeError("Could not determine area definition")

    if method not in valid_methods:
        raise ValueError(
            f"Method {method} not implemented. Use one of the default "
            f"methods {default_methods}, or one of the implemented methods "
            f"{valid_methods}"
        )

    if not are_yx_projection_coordinates_strictly_monotonic(in_ds):
        logger.warning(
            "Non-monotonic projection coordinates detected. "
            "The calculated area extent may be incorrect."
        )

    if meta.has_geographic_coordinates(in_ds) and not are_longitudes_wrapped(
        in_ds
    ):
        logger.info(
            "Longitudes are not within the range [-180,+180). Consider "
            "wrapping longitudes using ds.pyku.wrap_longitudes()."
        )

    if isinstance(out_area_def, xr.Dataset):
        raise DeprecationWarning(
            "Passing a xarray Dataset is deprecated. Use "
            "ds.pyku.get_area_def() to extract the area definition instead"
        )

    if isinstance(out_area_def, xr.DataArray):
        raise DeprecationWarning(
            "Passing a xarray DataArray is deprecated. Use "
            "ds.pyku.get_area_def() to extract the area definition instead"
        )

    if method == "pyresample_idw" and power_parameter is None:
        raise AssertionError(
            "`power_parameter` must be passed for IDW resampling"
        )

    if (
        method == "pyresample_bilinear"
        and out_area_def.proj_dict.get("proj") == "ob_tran"
    ):
        raise NotImplementedError(
            "Rotated lat/lon is not supported for the default "
            "bilinear method from the pyresample library. As an "
            "alternative, use pyresample with method='nearest_neighbor"
            " or ESMF with method='esmf_bilinear'. Installing the "
            "optional ESMF regridder requires manual steps"
        )

    if meta.has_ordered_dimensions_and_coordinates(in_ds) is False:
        logger.info(
            "Pyku recommends ordering dimensions and coordinates as follows: "
            "time, other dimensions, y projection coordinate, and x "
            "projection coordinate. You can reorder them using "
            "ds.pyku.reorder_dimensions_and_coordinates()."
        )

    if (
        method
        not in [
            "pyresample_bilinear",
            "pyresample_bilinear_swath_to_grid",
            "pyresample_idw",
        ]
        and neighbours is not None
    ):
        raise NotImplementedError(
            f"Parameter neighbours is not implemented for method {method}"
        )

    # Prepare source and target grids for the per-variable resampling step.
    out_y, out_x, out_lons, out_lats = _get_target_grid_coordinates(
        out_area_def
    )
    out_ny = len(out_y)
    out_nx = len(out_x)

    in_lons, in_lats = get_lonlats(in_ds)
    source_spatial_dimensions = _get_source_spatial_dimensions(in_ds)
    lat_name, lon_name = meta.get_geographic_latlon_varnames(in_ds)
    if len(source_spatial_dimensions) > 1:
        for coordinate_name, values in (
            (lon_name, in_lons),
            (lat_name, in_lats),
        ):
            if coordinate_name is None or coordinate_name not in in_ds:
                continue

            coordinate_dimensions = in_ds[coordinate_name].dims
            if len(coordinate_dimensions) == values.ndim and set(
                coordinate_dimensions
            ) == set(source_spatial_dimensions):
                dimension_order = tuple(
                    coordinate_dimensions.index(dimension)
                    for dimension in source_spatial_dimensions
                )
                if coordinate_name == lon_name:
                    in_lons = in_lons.transpose(dimension_order)
                else:
                    in_lats = in_lats.transpose(dimension_order)

    xesmf_target = None
    if method.startswith("esmf_") and xesmf_module is not None:
        xesmf_target = xr.Dataset(
            coords={
                "y": (["y"], out_y, {}),
                "x": (["x"], out_x, {}),
                "lat": (["y", "x"], out_lats, {}),
                "lon": (["y", "x"], out_lons, {}),
            }
        )
        xesmf_target = set_latlon_bounds(xesmf_target)

    # Resampling requires complete source swaths in their geometry's order.
    if source_spatial_dimensions:
        in_ds = in_ds.chunk(dict.fromkeys(source_spatial_dimensions, -1))

    swath_in = geometry.SwathDefinition(lons=in_lons, lats=in_lats)
    swath_out = geometry.SwathDefinition(lons=out_lons, lats=out_lats)

    out_da_list = []
    spatial_varnames = set(meta.get_spatial_varnames(in_ds))
    geodata_varnames = set(meta.get_geodata_varnames(in_ds))
    areas_cf_definitions = get_areas_cf_definitions()

    for varname, in_da in in_ds.data_vars.items():
        if varname in spatial_varnames:
            continue
        if varname not in geodata_varnames:
            out_da_list.append(in_da)
            continue

        non_spatial_dimensions = tuple(
            dimension
            for dimension in in_da.dims
            if dimension not in source_spatial_dimensions
        )
        ordered_in_da = in_da.transpose(
            *non_spatial_dimensions,
            *source_spatial_dimensions,
        )
        out_arr = _resample_projected_variable(
            ordered_in_da,
            source_spatial_dimensions,
            source_swath=swath_in,
            target_swath=swath_out,
            target_grid=out_area_def,
            target_shape=(out_ny, out_nx),
            roi=roi,
            method=method,
            use_dask=use_dask,
            power_parameter=power_parameter,
            neighbours=neighbours,
            xesmf_module=xesmf_module,
            xesmf_target=xesmf_target,
        )
        out_da = _build_projected_data_array(
            in_da,
            in_ds,
            source_spatial_dimensions,
            out_arr,
            out_area_def,
            out_y,
            out_x,
            out_lons,
            out_lats,
            areas_cf_definitions,
        )
        out_da_list.append(out_da)

    out_ds = xr.merge(out_da_list, compat="no_conflicts")

    # Add CF-conform georeferencing

    out_ds.attrs = in_ds.attrs

    # Apply target projection metadata after copying the input attributes so
    # that values such as CORDEX_domain describe the output grid.
    out_ds, target_crs_varname = _add_cf_georeferencing(
        out_ds,
        out_area_def,
    )

    for var in meta.get_geodata_varnames(out_ds):
        out_ds[var].attrs["grid_mapping"] = target_crs_varname

    # Apply the original mask

    # In some situation, the nearest neighbour is calculated outside the
    # original mask. This is a feature and not a bug, but mostly not the wanted
    # feature.

    if keep_mask is True:
        polygon_mask = features.polygonize(in_ds)
        out_ds = mask.apply_mask(out_ds, polygon_mask)

    return out_ds
