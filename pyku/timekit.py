#!/usr/bin/env python3

"""
Functions for dealing with time
"""

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import xarray as xr
from pyku import logger


def _bounds_for_end_labels(
    time_labels: Sequence[Any],
    frequency: str,
    calendar: str,
    use_cftime: bool,
) -> tuple[list[Any], list[Any]]:
    """Return interval edges for bins whose labels mark interval ends."""

    lower: list[Any] = []
    upper: list[Any] = []

    import numpy as np

    for label in time_labels:
        bin_ends = xr.date_range(
            calendar=calendar,
            end=label,
            freq=frequency,
            periods=2,
            use_cftime=use_cftime,
        )
        one_day = (
            np.timedelta64(1, "D")
            if isinstance(label, np.datetime64)
            else timedelta(days=1)
        )
        lower.append(bin_ends[0] + one_day)
        upper.append(bin_ends[1] + one_day)

    return lower, upper


def _bounds_for_start_labels(
    time_labels: Sequence[Any],
    frequency: str,
    calendar: str,
    use_cftime: bool,
) -> list[list[Any]]:
    """Return interval edges for labels that mark interval starts."""

    bounds: list[list[Any]] = []
    for label in time_labels:
        interval = xr.date_range(
            calendar=calendar,
            start=label,
            freq=frequency,
            periods=2,
            use_cftime=use_cftime,
        )
        bounds.append([interval[0], interval[1]])

    return bounds


def _convert_time_bounds(
    bounds: Sequence[Sequence[Any]],
    calendar: str,
    align_on: str | None,
    use_cftime: bool,
) -> list[list[Any]]:
    """Convert each time-bound pair while preserving its row position."""

    import pandas as pd

    converted_bounds: list[list[Any]] = []
    for row in bounds:
        converted_row = []
        for value in row:
            if calendar == "noleap":
                endpoint = value
                if not hasattr(endpoint, "month"):
                    endpoint = pd.Timestamp(endpoint)
                if endpoint.month == 2 and endpoint.day == 29:
                    value = endpoint.replace(month=3, day=1)

            endpoint = xr.DataArray(
                [0],
                dims=["time"],
                coords={"time": [value]},
            ).convert_calendar(
                calendar,
                missing=None,
                align_on=align_on,
                use_cftime=use_cftime,
            )
            if endpoint.time.size != 1:
                raise ValueError(
                    f"Could not convert time bound {value!r} to {calendar}"
                )
            converted_row.append(endpoint.time.values[0])
        converted_bounds.append(converted_row)

    return converted_bounds


def date_range(*args, **kwargs):
    """
    This function is deprecated as its functionality has been integrated into
    the :func:`xarray.date_range` function, which follows the same conventions.
    """

    import xarray as xr

    logger.warning(
        "This function is deprecated as its functionality has been integrated "
        "into the `xarra.date_range` function, which follows the same "
        "conventions."
    )

    return xr.date_range(*args, **kwargs)


def resample_datetimes(
    ds: xr.Dataset,
    how: str | None = None,
    frequency: str | None = None,
    complete: bool = False,
    data_frequency: str | None = None,
) -> xr.Dataset:
    """Resample along the time dimension.

    During resampling, the time labels are set to the lower time bound when
    applicable. This differs from the CMOR convention, which sets labels to
    the middle of the time bounds. Use
    :func:`pyku.timekit.set_time_labels_from_time_bounds()` with
    ``how='middle'`` to reset the labels.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.
    how : str, optional
        Resampling method: ``mean``, ``max``, ``min``, or ``sum``.
    frequency : str, optional
        Output frequency, e.g. ``1H``, ``1D``, or ``2MS``.
    complete : bool, default False
        Filter groups with incomplete datetimes when True.
    data_frequency : str, optional
        Source data frequency. If omitted, infer it from the dataset. When
        supplied, it is also used to check completeness.

    Notes
    -----
    Use ``YS`` for yearly, ``MS`` for monthly, and ``QS-DEC`` for seasonal
    output. ``2QS-MAY`` produces two half-year periods per year.

    Returns
    -------
    xarray.Dataset
        Dataset resampled along the time dimension.

    Examples
    --------
    .. ipython::
       :okwarning:

       In [0]: %%time
          ...: import pyku
          ...:
          ...: ds = pyku.resources.get_test_data('low-res-hourly-tas-data')
          ...:
          ...: ds = ds.pyku.resample_datetimes(frequency='1D', how='mean')
    """

    from metpy.units import units
    from pandas.tseries.frequencies import to_offset
    from pandas.tseries.offsets import MonthEnd, QuarterEnd, Week, YearEnd

    import pyku.meta as meta

    # Check function inputs
    # ---------------------

    if how is None or frequency is None:
        raise Exception(f"Invalid input how: {how}, frequency {frequency}")

    # Get data frequency
    # ------------------

    if data_frequency is None:
        data_frequency = meta.get_frequency(ds, dtype="freqstr")
    data_frequency_offset = to_offset(data_frequency)
    use_cftime = isinstance(ds.indexes["time"], xr.CFTimeIndex)

    # Edge case
    # ---------

    if to_offset(frequency) == data_frequency_offset and how != "sum":
        logger.debug("Dataset already at resampling frequency. Doing nothing")
        return ds

    # Determine the type of CMOR outputs
    # ----------------------------------

    is_1hourly_output = to_offset(frequency) == to_offset("1h")
    is_3hourly_output = to_offset(frequency) == to_offset("3h")
    is_6hourly_output = to_offset(frequency) == to_offset("6h")
    is_12hourly_output = to_offset(frequency) == to_offset("12h")
    is_daily_output = to_offset(frequency) == to_offset("1D")
    is_monthly_output = to_offset(frequency) == to_offset("1MS")
    is_seasonal_output = to_offset(frequency) == to_offset("QS-DEC")
    is_yearly_output = to_offset(frequency) == to_offset("1YS")

    # Filter data for incomplete datetimes
    # ------------------------------------

    # Make sure there is no missing data. For example, if a month has one
    # missing day, the whole month is taken out from the dataset

    if complete is True:
        if meta.get_time_bounds(ds) is None:
            ds = ds.assign(
                {
                    "time_bnds": (
                        ["time", "bnds"],
                        _bounds_for_start_labels(
                            ds.time.values,
                            data_frequency,
                            ds.time.dt.calendar,
                            use_cftime,
                        ),
                    )
                }
            )
            ds.coords["time"].attrs["bounds"] = "time_bnds"

        ds = filter_incomplete_datetimes(
            ds,
            frequency=frequency,
            data_frequency=data_frequency,
        )

    # Keep attributes accross operations
    # ----------------------------------

    xr.set_options(keep_attrs=True)

    # Get spatial variables
    # ---------------------

    # Some variables (e.g. crs, rotated_pole) cannot be resampled and are
    # therefore removed during resampling.

    geodata_varnames = meta.get_geodata_varnames(ds)
    time_dependent_varnames = meta.get_time_dependent_varnames(ds)
    time_bounds_varname = meta.get_time_bounds_varname(ds)

    time_bounds_varnames = (
        {time_bounds_varname} if time_bounds_varname is not None else set()
    )

    other_time_dependent_varnames = [
        varname
        for varname in time_dependent_varnames
        if varname not in geodata_varnames
        and varname not in time_bounds_varnames
    ]

    other_varnames = [
        varname
        for varname in ds.data_vars
        if varname not in geodata_varnames
        and varname not in time_dependent_varnames
        and varname not in time_bounds_varnames
    ]

    ds_out = ds.drop_vars(other_varnames)

    # Add time bounds to dataset if not already available
    # ---------------------------------------------------

    if meta.get_time_bounds(ds_out) is None:
        ds_out = set_time_bounds_from_time_labels(
            ds_out,
            frequency=data_frequency,
        )

    output_bounds_name = time_bounds_varname or "time_bnds"
    time_bnds_lower = meta.get_time_bounds(ds_out, which="lower")
    intervals = meta.get_time_intervals(ds_out)
    if intervals is not None:
        intervals = intervals.assign_coords(time=time_bnds_lower)
    if output_bounds_name in ds_out.variables:
        ds_out = ds_out.drop_vars(output_bounds_name)
    ds_out = ds_out.assign_coords({"time": time_bnds_lower})
    ds_out.coords["time"].attrs["bounds"] = output_bounds_name

    time_presence = None
    if complete:
        time_presence = (
            xr.ones_like(ds_out.coords["time"], dtype=bool)
            .resample(time=frequency)
            .count()
            .fillna(0)
            .astype(bool)
        )

    # Resample
    # --------

    if how in ["mean"]:
        ds_out = ds_out.resample(time=frequency).mean()

    elif how in ["min", "minimum"]:
        ds_out = ds_out.resample(time=frequency).min()

    elif how in ["max", "maximum"]:
        ds_out = ds_out.resample(time=frequency).max()

    elif how in ["sum"]:
        # Loop over all geodata and integrate
        # -----------------------------------

        for var in meta.get_geodata_varnames(ds_out):
            # Get time intervals, quantify
            # ----------------------------

            da = ds_out[var].metpy.quantify()

            # If the value is in 1/second, integrate over time
            # ------------------------------------------------

            dimensionality = da.metpy.unit_array.dimensionality

            if intervals is not None and (
                "[time]" in dict(dimensionality)
                and dimensionality["[time]"] == -1
            ):
                da = da * intervals.interval * units.seconds

            # Dequantify, rename, replace old var with new variable
            # -----------------------------------------------------

            da = da.metpy.dequantify().rename(var)
            ds_out = xr.merge(
                [ds_out.drop_vars(var), da], compat="no_conflicts"
            )

        ds_out = ds_out.resample(time=frequency).sum(min_count=1)

    else:
        raise Exception(f"{how} is not defined")

    if time_presence is not None:
        ds_out = ds_out.where(time_presence, drop=True)

    # Sanity check
    # ------------

    for varname in geodata_varnames + other_time_dependent_varnames:
        if "time" not in ds[varname].dims:
            message = (
                f"{varname} has no dependence on time and cannot be resampled"
            )
            raise Exception(message)

    # After resampling, apply cell_methods
    # ------------------------------------

    # The 'cell_methods' variable attribute is set automatically only for clear
    # cases. There should be a bit of work to improve the handling of the
    # 'cell_methods' variable attribute generality. In the meantime, a warning
    # is thrown.

    for varname in geodata_varnames + other_time_dependent_varnames:
        cell_methods = ds[varname].attrs.get("cell_methods")
        dimensionality = ds[varname].metpy.unit_array.dimensionality

        output_cell_methods = None

        if how in ["mean"]:
            if cell_methods is not None:
                is_daily_input = to_offset(data_frequency) == to_offset("1D")

                if (
                    "[time]" in dict(dimensionality)
                    and dimensionality["[time]"] == -1
                ):
                    output_cell_methods = "time: mean"

                elif cell_methods in ["time: point"]:
                    output_cell_methods = "time: mean"

                elif (
                    cell_methods in ["time: maximum"]
                    and is_daily_input
                    and is_monthly_output
                ):
                    output_cell_methods = (
                        "time: maximum within days time: mean over days"
                    )

                elif (
                    cell_methods in ["time: minimum"]
                    and is_daily_input
                    and is_monthly_output
                ):
                    output_cell_methods = (
                        "time: minimum within days time: mean over days"
                    )

                elif (
                    cell_methods in ["time: sum"]
                    and is_daily_input
                    and is_monthly_output
                ):
                    output_cell_methods = (
                        "time: sum within days time: mean over days"
                    )

        elif how in ["min", "minimum"]:
            message = f"{varname}: min not implemented"
            logger.warning(message)

        elif how in ["max", "maximum"]:
            message = f"{varname}: max not implemented"
            logger.warning(message)

        elif how in ["sum"]:
            output_cell_methods = "time: sum"

    if output_cell_methods is not None:
        message = f"{varname}: Setting 'cell_methods' to {output_cell_methods}."
        logger.info(message)

        ds_out[varname].attrs["cell_methods"] = output_cell_methods

    else:
        if ds_out.attrs.get("cell_methods") is not None:
            del ds_out.attrs["cell_methods"]
            message = (
                f"{varname}: Removing 'cell_methods' attribute after resampling"
            )
            logger.info(message)

        message = f"{varname}: 'cell_methods' was not set automatically"
        logger.warning(message)

    # After resampling datetimes, add other variables back to dataset
    # ---------------------------------------------------------------

    ds_out = xr.merge([ds_out, ds[other_varnames]], compat="no_conflicts")
    if output_bounds_name in ds_out.variables:
        ds_out = ds_out.drop_vars(output_bounds_name)

    # Determine lower and upper bounds
    # --------------------------------

    time_labels = ds_out.coords["time"].values
    output_offset = to_offset(frequency)

    if isinstance(output_offset, (MonthEnd, QuarterEnd, Week, YearEnd)):
        time_bnds_lower, time_bnds_upper = _bounds_for_end_labels(
            time_labels,
            frequency,
            ds.time.dt.calendar,
            use_cftime,
        )
        ds_out = ds_out.assign_coords({"time": time_bnds_lower})
    else:
        # Resampled output labels mark the starts of their intervals.
        time_bnds_lower = time_labels
        time_bnds = _bounds_for_start_labels(
            time_bnds_lower,
            frequency,
            ds.time.dt.calendar,
            use_cftime,
        )
        time_bnds_upper = [bounds[1] for bounds in time_bnds]

    # Determine lower and higher time bounds
    # --------------------------------------

    time_bnds = [
        [ts_left, ts_right]
        for ts_left, ts_right in zip(
            time_bnds_lower, time_bnds_upper, strict=True
        )
    ]

    # Assign time bounds to dataset
    # -----------------------------

    ds_out = ds_out.assign({output_bounds_name: (["time", "bnds"], time_bnds)})
    ds_out.coords["time"].attrs["bounds"] = output_bounds_name

    if is_1hourly_output:
        ds_out.attrs["frequency"] = "1hr"

    elif is_3hourly_output:
        ds_out.attrs["frequency"] = "3hr"

    elif is_6hourly_output:
        ds_out.attrs["frequency"] = "6hr"

    elif is_12hourly_output:
        ds_out.attrs["frequency"] = "12hr"

    elif is_daily_output:
        ds_out.attrs["frequency"] = "day"

    elif is_monthly_output:
        ds_out.attrs["frequency"] = "mon"

    elif is_seasonal_output:
        ds_out.attrs["frequency"] = "sem"

    elif is_yearly_output:
        ds_out.attrs["frequency"] = "year"

    else:
        message = f"frequency {frequency} not a CMOR standard."
        logger.warning(message)

        ds_out.attrs["frequency"] = to_offset(frequency).freqstr

    return ds_out


def to_gregorian_calendar(
    ds: xr.Dataset,
    add_missing: bool = False,
) -> xr.Dataset:
    """
    Process the calendar

    Arguments:

        ds (:class:`xarray.Dataset`): The input dataset.

        add_missing (bool): If set to True, NaN slices are created for any
            missing datetimes during the conversion process. Defaults to False.
            This option is useful when it is important to maintain a consistent
            time frequency across the dataset.

    Returns:
        :class:`xarray.Dataset`: ataset with time labels set in the gregorian
        calender.

    Example:
        .. ipython::
           :okwarning:

           In [0]: import xarray, pyku
              ...: ds = pyku.resources.get_test_data('cftime_data')
              ...: ds.pyku.to_gregorian_calendar()
    """

    import numpy as np

    import xarray as xr
    from pyku import meta

    # Set the aling_on option to year for 306_day calendar
    # ----------------------------------------------------

    if ds.time.dt.calendar == "360_day":
        align_on = "year"
    else:
        align_on = None

    # Prepare copy
    # ------------

    ds_out = ds.copy()

    if ds.time.dt.calendar == "proleptic_gregorian":
        logger.info(
            "Dataset already with a proleptic_gregorian calendar. "
            "Doing nothing."
        )
        return ds

    # Check the calendar convert to gegorian
    # --------------------------------------

    if ds.time.dt.calendar in ["noleap", "360_day"]:
        ds_out = ds.convert_calendar(
            "proleptic_gregorian",
            missing=np.nan if add_missing else None,
            align_on=align_on,
            use_cftime=False,
        )

    # Do the same for time_bnds if it is present in the dataset
    # ---------------------------------------------------------

    time_bounds_varname = meta.get_time_bounds_varname(ds)

    if time_bounds_varname is not None:
        time_bounds = ds[time_bounds_varname]
        if add_missing and ds.time.dt.calendar in ["noleap", "360_day"]:

            def as_numpy_timedelta(offset: Any) -> np.timedelta64:
                if isinstance(offset, np.timedelta64):
                    return offset.astype("timedelta64[ns]")
                return np.timedelta64(
                    round(offset.total_seconds() * 1_000_000_000),
                    "ns",
                )

            converted_source_times = ds.time.convert_calendar(
                "proleptic_gregorian",
                missing=None,
                align_on=align_on,
                use_cftime=False,
            ).time.values
            output_indices = ds_out.indexes["time"].get_indexer(
                converted_source_times
            )
            if np.any(output_indices < 0):
                raise ValueError(
                    "Could not match converted source time labels to output "
                    "time labels"
                )
            source_indices: list[int | None] = [
                None for _ in ds_out.time.values
            ]
            converted_bounds: list[list[Any] | None] = [
                None for _ in ds_out.time.values
            ]
            endpoint_bounds = _convert_time_bounds(
                time_bounds.values,
                "proleptic_gregorian",
                align_on,
                use_cftime=False,
            )
            for source_index, output_index in enumerate(output_indices):
                output_index = int(output_index)
                source_indices[output_index] = source_index
                converted_bounds[output_index] = endpoint_bounds[source_index]

            inserted_groups: list[list[int]] = []
            for output_index, bounds_row in enumerate(converted_bounds):
                if bounds_row is not None:
                    continue
                if (
                    not inserted_groups
                    or output_index != inserted_groups[-1][-1] + 1
                ):
                    inserted_groups.append([])
                inserted_groups[-1].append(output_index)

            for inserted_group in inserted_groups:
                first = inserted_group[0]
                last = inserted_group[-1]
                if first == 0 or last + 1 == len(converted_bounds):
                    inserted_labels = [
                        ds_out.time.values[index] for index in inserted_group
                    ]
                    raise ValueError(
                        "Cannot determine bounds for inserted time labels "
                        f"{inserted_labels!r}"
                    )

                template_source = source_indices[first - 1]
                assert template_source is not None
                source_label = ds.time.values[template_source]
                lower_offset = (
                    time_bounds.values[template_source][0] - source_label
                )
                upper_offset = (
                    time_bounds.values[template_source][1] - source_label
                )
                for output_index in inserted_group:
                    target_label = ds_out.time.values[output_index]
                    converted_bounds[output_index] = [
                        target_label + as_numpy_timedelta(lower_offset),
                        target_label + as_numpy_timedelta(upper_offset),
                    ]

            inserted_bounds = [
                converted_bounds[output_index]
                for group in inserted_groups
                for output_index in group
            ]
            for output_index, source_index in enumerate(source_indices):
                if source_index is None:
                    continue
                source_bounds = converted_bounds[output_index]
                assert source_bounds is not None
                overlaps_inserted_bounds = any(
                    source_bounds[0] < inserted_row[1]
                    and source_bounds[1] > inserted_row[0]
                    for inserted_row in inserted_bounds
                    if inserted_row is not None
                )
                if not overlaps_inserted_bounds:
                    continue

                source_label = ds.time.values[source_index]
                target_label = converted_source_times[source_index]
                lower_offset = (
                    time_bounds.values[source_index][0] - source_label
                )
                upper_offset = (
                    time_bounds.values[source_index][1] - source_label
                )
                converted_bounds[output_index] = [
                    target_label + as_numpy_timedelta(lower_offset),
                    target_label + as_numpy_timedelta(upper_offset),
                ]
        else:
            converted_bounds = _convert_time_bounds(
                time_bounds.values,
                "proleptic_gregorian",
                align_on,
                use_cftime=False,
            )
        converted_bounds = xr.DataArray(
            converted_bounds,
            dims=time_bounds.dims,
            attrs=time_bounds.attrs,
        )
        if time_bounds_varname in ds_out.coords:
            ds_out = ds_out.assign_coords(
                {time_bounds_varname: converted_bounds}
            )
        else:
            ds_out[time_bounds_varname] = converted_bounds
        ds_out.time.attrs["bounds"] = time_bounds_varname

    return ds_out


def to_calendar(
    ds: xr.Dataset,
    calendar: str | None = None,
    add_missing: bool = False,
) -> xr.Dataset:
    """
    Process the calendar

    Arguments:

        ds (:class:`xarray.Dataset`): The input dataset.

        calendar (str): The output calendar {noleap, 360_day}.

        add_missing (bool): If set to True, NaN slices are created for any
            missing datetimes during the conversion process. Defaults to False.
            This option is useful when it is important to maintain a consistent
            time frequency across the dataset.

    Returns:
        :class:`xarray.Dataset`:
            Dataset with time labels set in the gregorian calender

    Example:
        .. ipython::

           In [0]: %%time
              ...: import pyku
              ...: ds = pyku.resources.get_test_data('hyras')
              ...: ds.pyku.to_calendar(calendar='noleap')
    """

    import xarray as xr
    from pyku import meta

    # Prepare copy
    # ------------

    ds_out = ds.copy()

    data_calendar = ds.time.dt.calendar

    # Check the calendar convert to gegorian
    # --------------------------------------

    if calendar in ["noleap"] and data_calendar in ["proleptic_gregorian"]:
        ds_out = ds.convert_calendar("noleap", missing=None, use_cftime=True)

    elif calendar in ["360_day"] and data_calendar in ["proleptic_gregorian"]:
        ds_out = ds.convert_calendar(
            "360_day", missing=None, use_cftime=True, align_on="year"
        )

    else:
        message = (
            f"convertion from {data_calendar} to {calendar} not implemented"
        )
        raise Exception(message)

    # Do the same for time_bnds if it is present in the dataset
    # ---------------------------------------------------------

    time_bounds_varname = meta.get_time_bounds_varname(ds)

    if time_bounds_varname is not None:
        time_bounds = ds_out[time_bounds_varname]
        align_on = "year" if calendar == "360_day" else None
        converted_values = _convert_time_bounds(
            time_bounds.values,
            calendar,
            align_on,
            use_cftime=True,
        )
        converted_bounds = xr.DataArray(
            converted_values,
            dims=time_bounds.dims,
            attrs=time_bounds.attrs,
        )
        if time_bounds_varname in ds_out.coords:
            ds_out = ds_out.assign_coords(
                {time_bounds_varname: converted_bounds}
            )
        else:
            ds_out[time_bounds_varname] = converted_bounds
        ds_out.time.attrs["bounds"] = time_bounds_varname

    return ds_out


def select_common_datetimes(ds1, ds2):
    """
    Select the datetimes common to both datasets.

    Aruments:
        ds1 (:class:`xarray.Dataset`): The first dataset.
        ds2 (:class:`xarray.Dataset`): The second dataset.

    Returns:
        :class:`xarray.Dataset`:
            Tuple of :class:`xarray.Dataset` with common datetimes. If either
            dat_mod or dat_obs is None, the function just returns the inputs.
    """

    if ds1 is None or ds2 is None:
        return ds1, ds2

    # Drop entries with no data
    # -------------------------

    ds1 = ds1.dropna("time", how="all")
    ds2 = ds2.dropna("time", how="all")

    # Available model datetimes
    # -------------------------

    ds1_times = list(ds1.coords["time"].values)

    # Available observation datetimes
    # -------------------------------

    ds2_times = list(ds2.coords["time"].values)

    # Find intersection of model and observation datetimes
    # ----------------------------------------------------

    intersection = sorted(list(set(ds1_times) & set(ds2_times)))

    if len(intersection) == 0:
        message = (
            "No common datetimes between the dataset found. The first 3 time "
            f"labels of the first dataset are {ds1.time.values[0:3]} and the "
            "first 3 time labels of the second dataset are "
            f"{ds2.time.values[0:3]}"
        )
        logger.warning(message)

    # Select common datetimes
    # -----------------------

    return ds1.sel(time=intersection), ds2.sel(time=intersection)


def filter_incomplete_datetimes(
    ds: xr.Dataset,
    frequency: str | None = None,
    freq_resampled: str | None = None,
    data_frequency: str | None = None,
) -> xr.Dataset:
    """Filter dataset for incomplete time intervals.

    Use case 1
    ----------
    When analyzing hourly data to calculate daily averages, it is crucial to
    address incomplete data. If the dataset begins at 2010-04-07T01:00 instead
    of 2010-04-07T00:00, exclude the entire day of 2010-04-07.

    Use case 2
    ----------
    When analyzing hourly data to compute daily averages, account for missing
    hourly timestamps. For example, if any hourly data is missing from
    2010-04-07, exclude that entire day.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.
    frequency : str, optional
        Resampling frequency, such as ``1H`` or ``1D``.
    freq_resampled : str, optional
        Deprecated alias for ``frequency``.
    data_frequency : str, optional
        Expected source-data frequency. If omitted, infer it from the dataset.

    Returns
    -------
    xarray.Dataset
        Dataset filtered to complete intervals.

    References
    ----------
    https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html
    """

    import xarray as xr
    import numpy as np
    import pyku.meta as meta

    if freq_resampled is not None and frequency is not None:
        raise Exception(
            "Use parameter 'frequency' and set 'freq_resampled to None'"
        )

    if freq_resampled is not None:
        logger.warning(
            "'freq_resampled' is deprecated.  Please use 'frequency'"
        )

    if frequency is not None:
        freq_resampled = frequency

    # Sanity checks
    # -------------

    assert freq_resampled is not None, "Parameter frequency is mandatory!"
    assert isinstance(ds, xr.Dataset), "ds not a xarray Dataset!"

    # Get the frequency of the data
    # -----------------------------

    if data_frequency is None:
        data_frequency = meta.get_frequency(ds, dtype="freqstr")

    # Resample data to frequency of analysis
    # --------------------------------------

    resampled = ds.resample(time=freq_resampled)

    # Gather datetimes of groups with complete data in list
    # -----------------------------------------------------

    datetimes = []

    # Loop over all groups
    # --------------------

    # The approach involves iterating through each group, determining the
    # expected number of datetimes if the data were complete, and then
    # comparing it to the actual number of datetimes.

    for _, elem in resampled:
        # Calculate datetimes between min and max at frequency
        # ----------------------------------------------------

        ts_range = xr.date_range(
            calendar=ds.time.dt.calendar,
            start=np.min(elem.coords["time"].values),
            end=np.max(elem.coords["time"].values),
            freq=data_frequency,
            use_cftime=isinstance(ds.indexes["time"], xr.CFTimeIndex),
        )

        # Create an empty DataArray without data for resampling
        # -----------------------------------------------------

        time_da = xr.DataArray(None, dims=("time",), coords={"time": ts_range})

        # Resample to frequency. Time label is lower (left) or upper (right)
        # ------------------------------------------------------------------

        resampled_left = time_da.resample(
            time=freq_resampled, label="left"
        ).sum()

        resampled_right = time_da.resample(
            time=freq_resampled, label="right"
        ).sum()

        # Sanity checks
        # -------------

        # There should be one and only one time label. If not this is a Bug.

        assert len(resampled_left.time) == 1, "pyku Bug: contact a maintainer"
        assert len(resampled_right.time) == 1, "pyku Bug: contact a maintainer"

        # Create datetime range
        # ---------------------

        ts_range = xr.date_range(
            calendar=ds.time.dt.calendar,
            start=resampled_left.time.values[0],
            end=resampled_right.time.values[0],
            freq=data_frequency,
            inclusive="left",
            use_cftime=isinstance(ds.indexes["time"], xr.CFTimeIndex),
        )

        # Compare number of datetimes in group to expectation for complete data
        # ---------------------------------------------------------------------

        count = len(ts_range)

        # If the count matches, data are complete and add to list
        # -------------------------------------------------------

        if len(elem.coords["time"]) == count:
            datetimes.append(elem.coords["time"].values)

    # Concatenate datetimes of all complete groups
    # --------------------------------------------

    datetimes = np.concatenate(datetimes)

    # Selecte datetimes of complete datasets and return
    # -------------------------------------------------

    return ds.sel(time=datetimes)


def set_time_labels_from_time_bounds(ds, how="lower"):
    """
    Set time labels to lower bound, middle of bounds, or upper bound.

    Arguments:
        ds (:class:`xarray.Dataset`): The input dataset.
        how (str): 'lower', 'middle', 'upper'

    Returns:
        :class:`xarray.Dataset`:
            Dataset with time labels set to the lower bound of the time bounds.

    Note:
        The CMOR standard is to use the middle of the bounds

    Example:
        .. ipython::

           In [0]: import xarray, pyku
              ...: ds = pyku.resources.get_test_data('hyras-tas-monthly')
              ...: ds.pyku.set_time_labels_from_time_bounds(how='lower')
    """

    import pyku.meta as meta

    # Sanity checks
    # -------------

    list_of_time_point_variables = []

    for var in meta.get_geodata_varnames(ds):
        if ds[var].attrs.get("cell_methods", None) in ["time: point"]:
            list_of_time_point_variables.append(var)

    if len(list_of_time_point_variables) != 0:
        message = (
            f"Variables {list_of_time_point_variables} have attribute "
            "`cell_methods=time:point`. This means that the variable should "
            "not have time bounds, and therefore the time labels should not "
            "be set from the time bounds. To override, you can remove the "
            "`cell_methods` attribute."
        )
        raise Exception(message)

    # Get time bounds
    # ---------------

    time_bnds = meta.get_time_bounds(ds)

    if time_bnds is None:
        return ds

    if how == "lower":
        times = [lower for lower, upper in time_bnds]

    elif how == "middle":
        times = [lower + (upper - lower) / 2.0 for lower, upper in time_bnds]

    elif how == "upper":
        times = [upper for lower, upper in time_bnds]

    else:
        message = (
            f"Parameter 'how' shall be 'lower', 'middle', or 'upper', not {how}"
        )
        raise Exception(message)

    # Assign time bounds to dataset
    # -----------------------------

    ds = ds.assign(time=times)

    return ds


def set_time_bounds_from_time_labels(
    ds: xr.Dataset,
    offset: str | None = None,
    frequency: str | None = None,
) -> xr.Dataset:
    """Infer time bounds from time labels.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset.
    offset : str, optional
        Offset used to adjust the inferred time bounds. For example, shift a
        noon label by ``-12h`` to make the bounds start at midnight.
    frequency : str, optional
        Source data frequency. If omitted, infer it from the dataset.

    Returns
    -------
    xarray.Dataset
        Dataset including time bounds.

    Examples
    --------
    .. ipython::
       :okwarning:

       In [0]: import pyku
          ...: ds = pyku.resources.get_test_data('hostrada')
          ...: ds.pyku.set_time_bounds_from_time_labels()
    """

    from pandas.tseries.frequencies import to_offset

    import pyku.meta as meta

    # Sanity checks
    # -------------

    if not isinstance(ds, xr.Dataset):
        raise TypeError(
            "Expected an instance of AreaDefinition, but got "
            f"{type(ds).__name__} instead."
        )

    if "time" not in list(dict(ds.sizes).keys()):
        raise KeyError("No 'time' dimension in dataset.")

    # Keep attributes accross operations
    # ----------------------------------

    xr.set_options(keep_attrs=True)

    # Get the time bounds name
    # ------------------------

    time_bounds_varname = meta.get_time_bounds_varname(ds)

    # Sanity checks
    # -------------

    if time_bounds_varname is not None:
        raise KeyError("time bounds already in dataset")

    # Get the data frequency
    # ----------------------

    if frequency is None:
        frequency = meta.get_frequency(ds, dtype="freqstr")

    import numpy as np

    first_datetime = ds.coords["time"].values[0]
    expected_start = first_datetime
    if offset is not None:
        expected_start = expected_start + to_offset(offset)

    expected_time_bounds = xr.date_range(
        start=expected_start,
        freq=frequency,
        periods=len(ds.coords["time"]),
        calendar=ds.time.dt.calendar,
        use_cftime=isinstance(ds.indexes["time"], xr.CFTimeIndex),
    )
    if offset is not None:
        expected_time_labels = expected_time_bounds - to_offset(offset)
    else:
        expected_time_labels = expected_time_bounds
    if not np.array_equal(ds.coords["time"].values, expected_time_labels):
        raise ValueError(
            "Time labels do not match the specified frequency; check for "
            "missing or irregular timestamps."
        )

    # Get the first time label
    # ------------------------

    first_datetime = ds.coords["time"].values[0]

    # Add offset as needed
    # --------------------

    idealized_calendars = [
        "noleap",
        "365_day",
        "360_day",
        "366_day",
        "all_leap",
    ]

    if offset is not None and ds.time.dt.calendar in idealized_calendars:
        raise Exception(
            f"calendar {ds.time.dt.calendar} is not implemented when used "
            "together with parameter 'offset'."
        )

    if offset is not None:
        first_datetime = first_datetime + to_offset(offset)

    # Determine lower and upper bounds
    # --------------------------------

    time_bnds_lower = xr.date_range(
        start=first_datetime,
        freq=frequency,
        periods=len(ds.coords["time"].data),
        calendar=ds.time.dt.calendar,
        use_cftime=isinstance(ds.indexes["time"], xr.CFTimeIndex),
    )

    time_bnds_upper = xr.date_range(
        start=time_bnds_lower[0],
        freq=frequency,
        periods=len(ds.coords["time"].data) + 1,
        calendar=ds.time.dt.calendar,
        use_cftime=isinstance(ds.indexes["time"], xr.CFTimeIndex),
    )[1:]

    # Determine lower and higher time bounds
    # --------------------------------------

    time_bnds = [
        [ts_left, ts_right]
        for ts_left, ts_right in zip(
            time_bnds_lower, time_bnds_upper, strict=True
        )
    ]

    # Create DataArray with time bounds and merge
    # -------------------------------------------

    da = xr.DataArray(
        name="time_bnds", data=time_bnds, dims=["time", "bnds"], attrs={}
    )

    # Merge time bounds to dataset
    # ----------------------------

    # Why is there a join=override here?

    ds = xr.merge([ds, da], join="override")
    ds.coords["time"].attrs["bounds"] = "time_bnds"

    return ds


def split_by_datetimes(ds):
    """
    Subset a dataset by datetime according to the CMOR convention.

    This function partitions large datasets into smaller, manageable segments
    following the Climate Model Output Rewriter (CMOR) convention. It generates
    subsets of the dataset organized by specified time intervals, such as
    yearly, 5-year, 10-year, or 100-year periods. By using a generator, this
    function optimizes memory usage by loading only the required data into
    memory as needed.

    If the frequency cannot be inferred from the data or the dataset is large,
    an hourly frequency is assumed, and files are split into one-year segments.
    For smaller datasets, the original dataset is returned without
    modifications.

    Arguments:
        dataset (:class:`xarray.Dataset`): The input dataset containing
            time-based data to be split.

    Yields:
        :class:`xarray.Dataset`: Subsets of the input dataset, grouped by
        appropriate time intervals based on the temporal resolution of the
        data.
    """

    import itertools

    import numpy as np
    from pandas.tseries.frequencies import to_offset

    from pyku import meta

    # Edge case
    # ---------

    if "time" not in ds.sizes.keys() or len(ds.time) < 2:
        yield ds
        return

    # Get data frequency
    # ------------------

    # The goal is to determine the frequency and split the files following the
    # COMR convention. Hourly files are split into one-year segments, daily and
    # 12-hourly files into five-year segments, and monthly files into ten-year
    # segments. Other frequencies are handled similarly based on available
    # guidelines. If the frequency cannot be inferred from the data or the
    # dataset is large, an hourly frequency is assumed, and files are split
    # into one-year segments. For smaller datasets, the original dataset is
    # returned without modifications.

    try:
        data_frequency = meta.get_frequency(ds, dtype="freqstr")

    except Exception:
        logger.warning(
            "Unable to determine the frequency from the dataset. This might "
            "be due to missing timestamps. Please check your data for gaps."
        )
        if ds.nbytes / (1024**3) > 4:
            logger.warning(
                "The dataset is large. Assuming an hourly or higher "
                "frequency, the file will be split into yearly files for "
                "better manageability."
            )
            data_frequency = "1h"
        else:
            yield ds
            return

    # Split data into groups of 1 year, if 1-hourly, 3-hourly or 6-hourly
    # -------------------------------------------------------------------

    if to_offset(data_frequency) in [
        to_offset("h"),
        to_offset("3h"),
        to_offset("6h"),
    ]:
        years, _ = zip(*ds.groupby("time.year"), strict=False)
        groups = np.array(
            [
                list(g)
                for k, g in itertools.groupby(years, lambda i: (i - 1) // 1)
            ],
            dtype=object,
        )

    # Split data into groups of 5 years, if daily
    # --------------------------------------------

    elif to_offset(data_frequency) in [to_offset("12h"), to_offset("1D")]:
        years, _ = zip(*ds.groupby("time.year"), strict=False)
        groups = np.array(
            [
                list(g)
                for k, g in itertools.groupby(years, lambda i: (i - 1) // 5)
            ],
            dtype=object,
        )

    # Split data into groups of 10 years, if monthly or seasonal
    # ----------------------------------------------------------

    elif to_offset(data_frequency) in [
        to_offset("1MS"),
        to_offset("1ME"),
        to_offset("QS-DEC"),
    ]:
        years, _ = zip(*ds.groupby("time.year"), strict=False)
        groups = np.array(
            [
                list(g)
                for k, g in itertools.groupby(years, lambda i: (i - 1) // 10)
            ],
            dtype=object,
        )

    # Split data into groups of 100 years, if yearly
    # ----------------------------------------------

    elif to_offset(data_frequency) == to_offset("1YS"):
        years, _ = zip(*ds.groupby("time.year"), strict=False)
        groups = np.array(
            [
                list(g)
                for k, g in itertools.groupby(years, lambda i: (i - 1) // 100)
            ],
            dtype=object,
        )

    # If no data frequency detected, split in 5 groups and raise warning
    # ------------------------------------------------------------------

    else:
        years, _ = zip(*ds.groupby("time.year"), strict=False)
        groups = np.array(
            [
                list(g)
                for k, g in itertools.groupby(years, lambda i: (i - 1) // 5)
            ],
            dtype=object,
        )

        logger.warning("No data frequency detected!")
        logger.warning("Splitting data into groups of 5 years!")

    for group in groups:
        yield ds.sel(time=slice(f"{min(group)}", f"{max(group)}"))


def add_missing_time_labels(ds, frequency=None):
    """
    Add missing time labels to the dataset, filling corresponding data
    slices with NaN.

    This function ensures that all expected time labels, based on the specified
    frequency, are present in the dataset. Missing time labels are inserted
    along with data slices filled entirely with NaN values.

    Arguments:
        ds (:class:`xarray.Dataset`): The input dataset.
        frequency (str, mandatory): The frequency string defining the expected
            time intervals (e.g., "1H" for hourly, "1D" for daily).

    Returns:
        :class:`xarray.Dataset`: The dataset with missing time labels added,
        where corresponding slices are filled with NaN values.
    """

    import pandas as pd

    from pyku import meta

    if frequency is None:
        raise Exception("Parameter 'frequency' is mandatory")

    expected_times = pd.date_range(
        start=ds.time.data[0], end=ds.time.data[-1], freq=frequency
    )

    if meta.has_time_bounds(ds):
        logger.warning(
            "Time bounds detected in the dataset. Dropping them as support "
            "for this feature is not yet implemented."
        )
        time_bounds_varname = meta.get_time_bounds_varname(ds)
        ds = ds.drop_vars(time_bounds_varname)

    ds = ds.reindex(time=expected_times)

    return ds
