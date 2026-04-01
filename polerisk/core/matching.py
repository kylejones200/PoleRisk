"""
Core functionality for matching in-situ and satellite soil moisture data.

This module provides functions for matching in-situ soil moisture measurements
with satellite-derived soil moisture data from AMSR2 LPRM.

Now uses Polars for all DataFrame operations.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import polars as pl
from polars import DataFrame, LazyFrame

from ..utils.time_utils import utc2local
from .._types import Frame, LFrame

# Constants for time window filtering
MINUTES_PER_HOUR = 60
MORNING_WINDOW_START_MINUTES = 30  # 00:30
MORNING_WINDOW_END_MINUTES = 150  # 02:30
MISSING_DATA_VALUE = -9999


def _read_insitu_data(in_situ_path: Path) -> Frame:
    """
    Read and preprocess in-situ soil moisture data from a file.

    Args:
        in_situ_path: Path to the in-situ data file.

    Returns:
        A Polars DataFrame containing the processed in-situ data.

    Raises:
        FileNotFoundError: If the specified in_situ_path does not exist.
    """
    column_names = [
        "utc_date",
        "utc_time",
        "d3",
        "d4",
        "d5",
        "d6",
        "d7",
        "lat",
        "lon",
        "d10",
        "d11",
        "d12",
        "sm",
        "f1",
        "f2",
    ]

    try:
        # Use Polars to read whitespace-delimited file
        lf = pl.scan_csv(
            str(in_situ_path),
            separator=r"\s+",
            has_header=False,
            new_columns=column_names,
            null_values=[
                str(MISSING_DATA_VALUE),
                f"{MISSING_DATA_VALUE}.0",
            ],
            try_parse_dates=False,  # We'll parse dates manually
        )

        # Convert date and time to datetime using Polars expressions
        df = lf.with_columns(
            pl.concat_str([
                pl.col("utc_date"),
                pl.lit(" "),
                pl.col("utc_time")
            ]).str.strptime(pl.Datetime, "%Y%m%d %H:%M").alias("datetime_utc")
        ).collect()

        return df

    except Exception as e:
        logging.error(f"Error reading in-situ data from {in_situ_path}: {e}")
        raise


def _convert_to_local_time(
    data: Frame,
) -> Tuple[List[str], List[str], List[float], Frame]:
    """
    Convert UTC times to local times and filter valid soil moisture measurements.

    Uses Polars expressions for better performance.

    Args:
        data: Polars DataFrame containing in-situ measurements.

    Returns:
        A tuple containing:
            - local_dates: List of local dates in 'YYYYMMDD' format
            - local_times: List of local times in 'HH:MM' format
            - local_sm: List of soil moisture values
            - valid_data: Filtered Polars DataFrame with valid rows (for later lookup)
    """
    logger = logging.getLogger(__name__)

    # Filter out rows with missing critical data using Polars expressions
    valid_data = data.filter(
        pl.col("lat").is_not_null() &
        pl.col("lon").is_not_null() &
        pl.col("sm").is_not_null()
    )

    if valid_data.height == 0:
        logger.warning("No valid rows found in input data")
        return [], [], [], valid_data

    # Convert to local time - need to iterate for utc2local function
    # This is a boundary where we need Python function calls
    local_dates = []
    local_times = []
    local_sm = []

    for row in valid_data.iter_rows(named=True):
        try:
            lon = row["lon"]
            utc_date = str(row["utc_date"])
            utc_time = str(row["utc_time"])
            sm = float(row["sm"])

            # Convert to local time
            local_date, local_time = utc2local(lon, utc_date, utc_time)

            local_dates.append(local_date)
            local_times.append(local_time)
            local_sm.append(sm)

        except Exception as e:
            logger.warning(f"Error processing row: {e}")
            continue

    return local_dates, local_times, local_sm, valid_data


def _get_morning_measurements(
    times: List[str], sm_values: List[float], date: str
) -> Tuple[List[float], List[str]]:
    """
    Extract soil moisture measurements within the morning time window (00:30-02:30).

    Uses vectorized operations for better performance.

    Args:
        times: List of time strings in 'HH:MM' format
        sm_values: List of soil moisture values
        date: Date string for logging

    Returns:
        A tuple containing:
            - morning_sm: Soil moisture values within the morning window
            - morning_times: Corresponding times within the morning window
    """
    logger = logging.getLogger(__name__)

    if not times or not sm_values:
        logger.warning(f"No data provided for date {date}")
        return [], []

    # Vectorized time parsing and filtering
    minutes_list = []
    valid_indices = []

    for idx, time in enumerate(times):
        try:
            hour, minute = map(int, time.split(":"))
            minutes_since_midnight = hour * MINUTES_PER_HOUR + minute
            minutes_list.append(minutes_since_midnight)
            valid_indices.append(idx)
        except (ValueError, AttributeError) as e:
            logger.warning(f"Error parsing time {time}: {e}")
            continue

    if not minutes_list:
        logger.warning(f"No valid times found for date {date}")
        return [], []

    # Vectorized filtering using numpy
    minutes_array = np.array(minutes_list)
    valid_sm_array = np.array([sm_values[i] for i in valid_indices])
    valid_times_array = np.array([times[i] for i in valid_indices])

    morning_mask = (minutes_array >= MORNING_WINDOW_START_MINUTES) & (
        minutes_array <= MORNING_WINDOW_END_MINUTES
    )

    morning_sm = valid_sm_array[morning_mask].tolist()
    morning_times = valid_times_array[morning_mask].tolist()

    if not morning_sm:
        logger.warning(f"No morning measurements found for date {date}")

    return morning_sm, morning_times


def match_insitu_with_lprm(
    in_situ_path: Path,
    lat_lprm: Optional[np.ndarray] = None,
    lon_lprm: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Match in-situ soil moisture measurements with satellite data.

    This is the main function that coordinates the entire processing pipeline.

    Args:
        in_situ_path: Path to the in-situ data file.
        lat_lprm: 1D array of latitude values from the LPRM grid.
        lon_lprm: 1D array of longitude values from the LPRM grid.

    Returns:
        A tuple containing three numpy arrays:
            - in_situ_series: Array of in-situ soil moisture values
            - satellite_series: Array of corresponding satellite soil moisture values
            - result_dates: Array of dates corresponding to the measurements
    """
    from . import get_lprm_des  # Import here to avoid circular imports

    # Read and preprocess in-situ data
    in_situ_data = _read_insitu_data(in_situ_path)

    # Convert to local time (also returns valid_data for row lookup)
    local_dates, local_times, local_sm, valid_data = _convert_to_local_time(in_situ_data)

    # Group by date
    unique_dates = sorted(set(local_dates))

    # Convert to numpy arrays for vectorized operations (much faster)
    local_dates_array = np.array(local_dates)
    local_times_array = np.array(local_times, dtype=object)
    local_sm_array = np.array(local_sm)

    # Initialize result arrays with pre-allocated size for better performance
    max_results = len(unique_dates)
    in_situ_series = []
    satellite_series = []
    result_dates = []

    no_morning_data_dates = []
    missing_satellite_dates = []

    # Process each date using vectorized filtering
    for date in unique_dates:
        try:
            # Vectorized date filtering (much faster than list comprehension)
            date_mask = local_dates_array == date
            times = local_times_array[date_mask].tolist()
            sm_values = local_sm_array[date_mask].tolist()

            # Get morning measurements (00:30-02:30)
            morning_sm, morning_times = _get_morning_measurements(
                times, sm_values, date
            )

            if not morning_sm:
                no_morning_data_dates.append(date)
                continue

            # Use the average of morning measurements
            avg_sm = np.mean(morning_sm)

            # Get corresponding satellite data
            # Find the first row in valid_data that matches this local date
            # We need to match by finding the index in local_dates array
            date_indices = [i for i, d in enumerate(local_dates) if d == date]
            if date_indices:
                # Use first matching index to get corresponding row from valid_data
                idx = date_indices[0]
                row = valid_data.row(idx, named=True)
                lat = row["lat"]
                lon = row["lon"]
            else:
                # Fallback: use first row of valid data
                first_row = valid_data.row(0, named=True)
                lat = first_row["lat"]
                lon = first_row["lon"]

            # Get satellite data
            sat_sm = get_lprm_des(date, lat, lon, lat_lprm, lon_lprm)

            if np.isnan(sat_sm):
                missing_satellite_dates.append(date)
                continue

            # Add to results
            in_situ_series.append(avg_sm)
            satellite_series.append(sat_sm)
            result_dates.append(date)

        except Exception as e:
            logging.error(f"Error processing date {date}: {e}")
            continue

    # Log processing summary
    _log_processing_summary(
        unique_dates, no_morning_data_dates, missing_satellite_dates, result_dates
    )

    return np.array(in_situ_series), np.array(satellite_series), result_dates


def _log_processing_summary(
    unique_dates: List[str],
    no_morning_data_dates: List[str],
    missing_satellite_dates: List[str],
    processed_dates: List[str],
) -> None:
    """
    Log a summary of the data processing results.

    Args:
        unique_dates: List of all unique dates in the dataset
        no_morning_data_dates: Dates with no valid morning measurements
        missing_satellite_dates: Dates with missing satellite data
        processed_dates: Dates that were successfully processed
    """
    total_dates = len(unique_dates)
    processed_count = len(processed_dates)
    no_morning_count = len(no_morning_data_dates)
    missing_sat_count = len(missing_satellite_dates)

    logging.info("=" * 80)
    logging.info("PROCESSING SUMMARY")
    logging.info("=" * 80)
    logging.info(f"Total dates in dataset: {total_dates}")
    logging.info(
        f"Successfully processed: {processed_count} ({processed_count/max(1, total_dates):.1%})"
    )
    logging.info(f"No morning data: {no_morning_count}")
    logging.info(f"Missing satellite data: {missing_sat_count}")
    logging.info("-" * 80)

    if no_morning_count > 0:
        logging.info("Dates with no morning data (00:30-02:30):")
        for date in no_morning_data_dates:
            logging.info(f"  {date}")

    if missing_sat_count > 0:
        logging.info("Dates with missing satellite data:")
        for date in missing_satellite_dates:
            logging.info("  %s", date)

    logging.info("=" * 80)
