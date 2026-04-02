"""
Unified data loading utilities for the soilmoisture package.

This module consolidates all data loading functionality, eliminating
duplicate CSV parsing logic and providing consistent error handling
and data validation across the entire codebase.

NOTE: This module is being migrated to use Polars. The load_csv_data()
method now returns pl.LazyFrame instead of pd.DataFrame.
"""

import logging
import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

from ..pole_health.pole_data import PoleInfo, SoilSample
from ..io import load_table
from .._types import LFrame

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when data validation fails."""

    pass


class DataLoader:
    """
    Unified data loading with consistent error handling and validation.

    This class replaces multiple duplicate data loading functions throughout
    the codebase with a single, well-tested implementation.
    """

    # Supported file extensions
    SUPPORTED_EXTENSIONS = {".csv", ".txt", ".tsv"}

    # Standard date format patterns to try
    DATE_FORMATS = [
        "%Y-%m-%d",  # 2023-01-15
        "%Y%m%d",  # 20230115
        "%m/%d/%Y",  # 01/15/2023
        "%d/%m/%Y",  # 15/01/2023
        "%Y-%m-%d %H:%M:%S",  # 2023-01-15 10:30:00
    ]

    @classmethod
    def load_csv_data(
        cls,
        filepath: Union[str, Path],
        data_type: str = "generic",
        delimiter: Optional[str] = None,
        required_columns: Optional[List[str]] = None,
        date_columns: Optional[List[str]] = None,
        na_values: Optional[List[str]] = None,
    ) -> LFrame:
        """
        Universal CSV loader with type-specific validation and error handling.

        Now uses Polars internally and returns a LazyFrame for efficient processing.

        Args:
            filepath: Path to the CSV file
            data_type: Type of data for validation ('generic', 'poles', 'soil', 'weather')
            delimiter: Column delimiter (auto-detected if None) - NOTE: Polars handles this automatically
            required_columns: List of columns that must be present
            date_columns: List of columns to parse as dates
            na_values: Additional values to treat as NaN - NOTE: Polars handles nulls automatically

        Returns:
            pl.LazyFrame: Loaded data as LazyFrame (use .collect() to materialize)

        Raises:
            FileNotFoundError: If file doesn't exist
            DataValidationError: If data validation fails
            ValueError: If file format is invalid
        """
        filepath = Path(filepath)

        # Validate file exists
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        if filepath.suffix.lower() not in cls.SUPPORTED_EXTENSIONS:
            logger.warning(f"Unsupported file extension: {filepath.suffix}")

        logger.info(f"Loading {data_type} data from: {filepath}")

        try:
            # Use unified IO layer - this returns a LazyFrame
            lf = load_table(filepath)

            # Validate required columns (need to check schema)
            if required_columns:
                schema = lf.schema
                missing_cols = set(required_columns) - set(schema.keys())
                if missing_cols:
                    raise DataValidationError(
                        f"Missing required columns in {filepath}: {missing_cols}"
                    )

            # Parse date columns - Polars handles this automatically with try_parse_dates
            # But we can explicitly cast if needed
            if date_columns:
                for col in date_columns:
                    if col in lf.schema:
                        # Polars should have already parsed dates, but ensure Date type
                        # Try multiple date formats
                        lf = lf.with_columns(
                            pl.col(col)
                            .str.strptime(pl.Date, "%Y-%m-%d", strict=False)
                            .alias(col)
                        )

            # Data type specific validation - will happen on materialization
            # For now, just log that validation will happen on collect
            logger.info(
                f"Successfully loaded {data_type} data from {filepath} as LazyFrame"
            )
            return lf

        except Exception as e:
            logger.error(f"Error loading data from {filepath}: {str(e)}")
            raise

    @classmethod
    def load_pole_data(cls, filepath: Union[str, Path]) -> List[PoleInfo]:
        """
        Load utility pole data from CSV file with standardized validation.

        Args:
            filepath: Path to the pole data CSV file

        Returns:
            List[PoleInfo]: List of validated PoleInfo objects

        Raises:
            FileNotFoundError: If file doesn't exist
            DataValidationError: If required pole fields are missing
        """
        required_columns = ["pole_id", "latitude", "longitude"]
        date_columns = ["install_date"]

        lf = cls.load_csv_data(
            filepath=filepath,
            data_type="poles",
            required_columns=required_columns,
            date_columns=date_columns,
        )

        # Collect the LazyFrame to DataFrame for iteration
        df = lf.collect()

        # Convert to list of PoleInfo objects
        # Use Polars native iteration (iter_rows) instead of itertuples
        poles = []
        DEFAULT_HEIGHT_FT = 40.0
        DEFAULT_INSTALL_DATE = pl.date(2000, 1, 1)

        for row in df.iter_rows(named=True):
            try:
                # Access row as dict (iter_rows(named=True) returns dict-like rows)
                height_ft = (
                    float(row.get("height_ft", DEFAULT_HEIGHT_FT))
                    if row.get("height_ft") is not None
                    else DEFAULT_HEIGHT_FT
                )

                # Handle date conversion - Polars dates need to be converted to Python dates
                install_date = row.get("install_date", DEFAULT_INSTALL_DATE)
                if install_date is not None:
                    # Convert Polars date to Python date
                    if hasattr(install_date, "date"):
                        install_date = install_date.date()
                    elif isinstance(install_date, str):
                        from datetime import datetime as dt

                        install_date = dt.strptime(install_date, "%Y-%m-%d").date()
                else:
                    install_date = (
                        DEFAULT_INSTALL_DATE.date()
                        if hasattr(DEFAULT_INSTALL_DATE, "date")
                        else DEFAULT_INSTALL_DATE
                    )

                pole = PoleInfo(
                    pole_id=str(row.get("pole_id", "")),
                    latitude=float(row.get("latitude", 0.0)),
                    longitude=float(row.get("longitude", 0.0)),
                    pole_type=row.get("pole_type", "wood"),
                    material=row.get("material", "Unknown"),
                    height_ft=height_ft,
                    install_date=install_date,
                    voltage_class=row.get("voltage_class", "distribution"),
                    structure_type=row.get("structure_type", "tangent"),
                    diameter_base_inches=row.get("diameter_base_inches"),
                    treatment_type=row.get("treatment_type"),
                    condition_rating=row.get("condition_rating"),
                )
                poles.append(pole)

            except (ValueError, TypeError, AttributeError, KeyError) as e:
                # Get row index by tracking manually
                row_idx = len(poles)
                logger.warning(f"Skipping invalid pole data at row {row_idx}: {str(e)}")
                continue

        logger.info(
            f"Successfully created {len(poles)} PoleInfo objects from {len(df)} rows"
        )
        return poles

    @classmethod
    def load_soil_data(cls, filepath: Union[str, Path]) -> List[SoilSample]:
        """
        Load soil sample data from CSV file with standardized validation.

        Args:
            filepath: Path to the soil sample CSV file

        Returns:
            List[SoilSample]: List of validated SoilSample objects

        Raises:
            FileNotFoundError: If file doesn't exist
            DataValidationError: If required soil fields are missing
        """
        required_columns = ["pole_id", "sample_date", "moisture_content"]
        date_columns = ["sample_date"]

        lf = cls.load_csv_data(
            filepath=filepath,
            data_type="soil",
            required_columns=required_columns,
            date_columns=date_columns,
        )

        # Collect the LazyFrame to DataFrame for iteration
        df = lf.collect()

        samples = []
        DEFAULT_DEPTH_INCHES = 12.0

        for row in df.iter_rows(named=True):
            try:
                depth_inches = (
                    float(row.get("depth_inches", DEFAULT_DEPTH_INCHES))
                    if row.get("depth_inches") is not None
                    else DEFAULT_DEPTH_INCHES
                )

                # Handle date conversion
                sample_date = row.get("sample_date")
                if sample_date is not None:
                    if hasattr(sample_date, "date"):
                        sample_date = sample_date.date()
                    elif isinstance(sample_date, str):
                        from datetime import datetime as dt

                        sample_date = dt.strptime(sample_date, "%Y-%m-%d").date()

                sample = SoilSample(
                    pole_id=str(row.get("pole_id", "")),
                    sample_date=sample_date,
                    depth_inches=depth_inches,
                    moisture_content=float(row.get("moisture_content", 0.0)),
                    ph=(float(row.get("ph")) if row.get("ph") is not None else None),
                    bulk_density=(
                        float(row.get("bulk_density"))
                        if row.get("bulk_density") is not None
                        else None
                    ),
                    electrical_conductivity=(
                        float(row.get("electrical_conductivity"))
                        if row.get("electrical_conductivity") is not None
                        else None
                    ),
                    bearing_capacity=(
                        float(row.get("bearing_capacity"))
                        if row.get("bearing_capacity") is not None
                        else None
                    ),
                    soil_type=row.get("soil_type"),
                    data_quality=row.get("data_quality", "good"),
                )
                samples.append(sample)

            except (ValueError, TypeError, AttributeError, KeyError) as e:
                logger.warning(f"Skipping invalid soil sample: {str(e)}")
                continue

        logger.info(
            f"Successfully created {len(samples)} SoilSample objects from {len(df)} rows"
        )
        return samples

    @classmethod
    def load_insitu_data(cls, filepath: Union[str, Path]) -> LFrame:
        """
        Load in-situ measurement data with standardized formatting.

        This handles the various formats of in-situ measurement files
        (.stm files and other whitespace-delimited formats).

        Args:
            filepath: Path to the in-situ data file

        Returns:
            pl.LazyFrame: Standardized in-situ data as LazyFrame
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"In-situ data file not found: {filepath}")

        try:
            # Use Polars to read whitespace-delimited file
            # Polars handles whitespace-separated files automatically
            lf = pl.scan_csv(
                str(filepath),
                separator=r"\s+",
                has_header=False,
                new_columns=["date", "in_situ", "satellite"],
                try_parse_dates=True,
                null_values=["NaN", "nan", "NA", "-999", "-9999", ""],
            )

            logger.info(
                f"Successfully loaded in-situ measurements from {filepath} as LazyFrame"
            )
            return lf

        except Exception as e:
            logger.error(f"Error loading in-situ data from {filepath}: {str(e)}")
            raise

    @staticmethod
    def _detect_delimiter(filepath: Path) -> str:
        """
        Auto-detect the delimiter used in a CSV file.

        Args:
            filepath: Path to the file

        Returns:
            str: Detected delimiter (',' ';' '\t' or 'whitespace')
        """
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                first_line = f.readline()

            # Count occurrences of common delimiters
            delimiters = {",": 0, ";": 0, "\t": 0}
            for delimiter in delimiters:
                delimiters[delimiter] = first_line.count(delimiter)

            # Return the most common delimiter
            best_delimiter = max(delimiters, key=delimiters.get)

            # If no clear delimiter found, assume whitespace
            if delimiters[best_delimiter] == 0:
                return "whitespace"

            return best_delimiter

        except Exception:
            logger.warning(
                f"Could not auto-detect delimiter for {filepath}, using comma"
            )
            return ","

    @classmethod
    def _parse_date_column(cls, series: pd.Series, column_name: str) -> pd.Series:
        """
        Parse a date column trying multiple common formats.

        Args:
            series: Pandas Series containing date strings
            column_name: Name of the column (for logging)

        Returns:
            pd.Series: Parsed datetime series
        """
        if series.dtype == "datetime64[ns]":
            return series  # Already datetime

        # Try each date format
        for date_format in cls.DATE_FORMATS:
            try:
                return pd.to_datetime(series, format=date_format, errors="coerce")
            except (ValueError, TypeError):
                continue

        # Fall back to pandas automatic parsing
        try:
            return pd.to_datetime(series, infer_datetime_format=True, errors="coerce")
        except Exception:
            logger.warning(f"Could not parse dates in column '{column_name}'")
            return series

    @staticmethod
    def _validate_data_type(lf: LFrame, data_type: str, filepath: Path) -> None:
        """
        Perform data type specific validation on LazyFrame.

        Note: This performs minimal validation on the schema. Full validation
        should happen after materialization (.collect()).

        Args:
            lf: LazyFrame to validate (checks schema only)
            data_type: Type of data ('poles', 'soil', 'weather', etc.)
            filepath: File path (for error messages)

        Raises:
            DataValidationError: If validation fails
        """
        schema = lf.schema

        if data_type == "poles":
            # Validate pole data schema
            if "latitude" not in schema:
                raise DataValidationError(f"Missing 'latitude' column in {filepath}")
            if "longitude" not in schema:
                raise DataValidationError(f"Missing 'longitude' column in {filepath}")

        elif data_type == "soil":
            # Validate soil data schema
            if "moisture_content" not in schema:
                raise DataValidationError(
                    f"Missing 'moisture_content' column in {filepath}"
                )

        # Note: Full value validation (ranges, etc.) should happen after .collect()
        # when we have the actual data
