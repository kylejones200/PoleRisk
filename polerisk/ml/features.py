"""
Feature engineering utilities for soil moisture analysis.

Now uses Polars for all DataFrame operations. Conversions to NumPy happen
at the boundary for scikit-learn models.
"""

import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta

from .._types import Frame, LFrame

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Advanced feature engineering for soil moisture data.
    """

    def __init__(self):
        self.seasonal_stats = {}
        self.is_fitted = False

    def fit(self, df: Frame) -> "FeatureEngineer":
        """
        Fit the feature engineer to learn seasonal patterns and statistics.

        Args:
            df: Polars DataFrame with date and soil moisture columns

        Returns:
            Self for method chaining
        """
        # Ensure we have a DataFrame (not LazyFrame)
        if isinstance(df, pl.LazyFrame):
            df = df.collect()

        if "date" not in df.columns:
            raise ValueError("DataFrame must have a 'date' column")

        # Extract month using Polars
        df = df.with_columns(pl.col("date").dt.month().alias("month"))

        # Learn seasonal patterns using Polars group_by
        for col in ["in_situ", "satellite"]:
            if col in df.columns:
                monthly_stats = df.group_by("month").agg(
                    [pl.col(col).mean().alias("mean"), pl.col(col).std().alias("std")]
                )

                # Convert to dict for lookup
                self.seasonal_stats[f"{col}_monthly_mean"] = {
                    row["month"]: row["mean"]
                    for row in monthly_stats.iter_rows(named=True)
                }
                self.seasonal_stats[f"{col}_monthly_std"] = {
                    row["month"]: row["std"]
                    for row in monthly_stats.iter_rows(named=True)
                }

        self.is_fitted = True
        return self

    def transform(self, df: Frame) -> Frame:
        """
        Transform the DataFrame by adding engineered features.

        Args:
            df: Input Polars DataFrame or LazyFrame

        Returns:
            Polars DataFrame with additional features
        """
        # Ensure we have a DataFrame
        if isinstance(df, pl.LazyFrame):
            features = df.collect()
        else:
            features = df.clone()

        # Temporal features
        features = create_temporal_features(features)

        # Statistical features
        features = self._create_statistical_features(features)

        # Seasonal features (if fitted)
        if self.is_fitted:
            features = self._create_seasonal_features(features)

        # Weather proxy features
        features = self._create_weather_proxy_features(features)

        return features

    def fit_transform(self, df: Frame) -> Frame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)

    def _create_statistical_features(self, df: Frame) -> Frame:
        """Create statistical features like moving averages and differences."""
        features = df.clone()
        exprs = []

        for col in ["satellite", "in_situ"]:
            if col in features.columns:
                # Moving averages using Polars rolling operations
                for window in [3, 7, 14, 30]:
                    exprs.append(
                        pl.col(col)
                        .rolling_mean(window_size=window, center=True)
                        .alias(f"{col}_ma_{window}")
                    )

                # Moving standard deviations
                for window in [7, 14]:
                    exprs.append(
                        pl.col(col)
                        .rolling_std(window_size=window, center=True)
                        .alias(f"{col}_std_{window}")
                    )

                # Lag features
                for lag in [1, 3, 7]:
                    exprs.append(pl.col(col).shift(lag).alias(f"{col}_lag_{lag}"))

                # Differences
                exprs.append(pl.col(col).diff(1).alias(f"{col}_diff_1"))
                exprs.append(pl.col(col).diff(7).alias(f"{col}_diff_7"))

                # Rate of change
                exprs.append(
                    ((pl.col(col) / pl.col(col).shift(3)) - 1)
                    * (100).alias(f"{col}_roc_3")
                )
                exprs.append(
                    ((pl.col(col) / pl.col(col).shift(7)) - 1)
                    * (100).alias(f"{col}_roc_7")
                )

        if exprs:
            features = features.with_columns(exprs)

        return features

    def _create_seasonal_features(self, df: Frame) -> Frame:
        """Create seasonal anomaly features."""
        if not self.is_fitted:
            return df

        features = df.clone()
        exprs = []

        if "date" in features.columns:
            # Ensure month column exists
            if "month" not in features.columns:
                features = features.with_columns(
                    pl.col("date").dt.month().alias("month")
                )

            # Seasonal anomalies using Polars map_elements
            for col in ["in_situ", "satellite"]:
                if (
                    col in features.columns
                    and f"{col}_monthly_mean" in self.seasonal_stats
                ):
                    mean_dict = self.seasonal_stats[f"{col}_monthly_mean"]
                    std_dict = self.seasonal_stats[f"{col}_monthly_std"]

                    exprs.append(
                        pl.col("month")
                        .map_elements(
                            lambda m: mean_dict.get(m, None), return_dtype=pl.Float64
                        )
                        .alias(f"{col}_monthly_mean")
                    )
                    exprs.append(
                        pl.col("month")
                        .map_elements(
                            lambda m: std_dict.get(m, None), return_dtype=pl.Float64
                        )
                        .alias(f"{col}_monthly_std")
                    )
                    exprs.append(
                        (
                            (pl.col(col) - pl.col(f"{col}_monthly_mean"))
                            / pl.col(f"{col}_monthly_std")
                        ).alias(f"{col}_seasonal_anomaly")
                    )

        if exprs:
            features = features.with_columns(exprs)

        return features

    def _create_weather_proxy_features(self, df: Frame) -> Frame:
        """Create proxy features for weather patterns."""
        features = df.clone()
        exprs = []

        if "satellite" in features.columns:
            # Drying/wetting patterns
            exprs.append(
                (pl.col("satellite").diff() < 0).cast(pl.Int64).alias("is_drying")
            )
            exprs.append(
                (pl.col("satellite").diff() > 0).cast(pl.Int64).alias("is_wetting")
            )

            # Consecutive dry/wet days using Polars group_by_dynamic or manual grouping
            # For consecutive days, we need to use a different approach
            # Create a grouping key based on changes
            is_drying_col = pl.col("satellite").diff() < 0
            is_wetting_col = pl.col("satellite").diff() > 0

            # For consecutive counting, we'll use a simpler approach
            # This is a complex operation that might need iteration
            # For now, we'll create basic indicators
            exprs.append(is_drying_col.cast(pl.Int64).alias("is_drying"))
            exprs.append(is_wetting_col.cast(pl.Int64).alias("is_wetting"))

            # Extreme values indicators
            sat_valid = features.filter(pl.col("satellite").is_not_null())
            if sat_valid.height > 10:
                q90 = sat_valid["satellite"].quantile(0.9)
                q10 = sat_valid["satellite"].quantile(0.1)
                exprs.append(
                    (pl.col("satellite") > q90).cast(pl.Int64).alias("is_wet_extreme")
                )
                exprs.append(
                    (pl.col("satellite") < q10).cast(pl.Int64).alias("is_dry_extreme")
                )

        if exprs:
            features = features.with_columns(exprs)

        return features


def create_temporal_features(df: Frame) -> Frame:
    """
    Create temporal features from date column.

    Args:
        df: Polars DataFrame with 'date' column

    Returns:
        Polars DataFrame with additional temporal features
    """
    if "date" not in df.columns:
        return df

    # Ensure we have a DataFrame
    if isinstance(df, pl.LazyFrame):
        features = df.collect()
    else:
        features = df.clone()

    # Basic temporal features using Polars
    exprs = [
        pl.col("date").dt.year().alias("year"),
        pl.col("date").dt.month().alias("month"),
        pl.col("date").dt.day().alias("day"),
        pl.col("date").dt.ordinal_day().alias("day_of_year"),
        pl.col("date").dt.week().alias("week_of_year"),
        pl.col("date").dt.weekday().alias("day_of_week"),
    ]

    # Seasonal features using map_elements
    season_map = {
        12: 0,
        1: 0,
        2: 0,  # Winter
        3: 1,
        4: 1,
        5: 1,  # Spring
        6: 2,
        7: 2,
        8: 2,  # Summer
        9: 3,
        10: 3,
        11: 3,  # Fall
    }
    exprs.append(
        pl.col("month")
        .map_elements(lambda m: season_map.get(m, 0), return_dtype=pl.Int64)
        .alias("season")
    )

    # Cyclical encoding for better ML performance
    exprs.append(
        (pl.lit(2) * pl.lit(np.pi) * pl.col("month") / 12).sin().alias("month_sin")
    )
    exprs.append(
        (pl.lit(2) * pl.lit(np.pi) * pl.col("month") / 12).cos().alias("month_cos")
    )
    exprs.append(
        (pl.lit(2) * pl.lit(np.pi) * pl.col("day_of_year") / 365.25)
        .sin()
        .alias("day_of_year_sin")
    )
    exprs.append(
        (pl.lit(2) * pl.lit(np.pi) * pl.col("day_of_year") / 365.25)
        .cos()
        .alias("day_of_year_cos")
    )

    # Days since start of data
    min_date = features["date"].min()
    exprs.append((pl.col("date") - min_date).dt.total_days().alias("days_since_start"))

    features = features.with_columns(exprs)

    return features


def create_weather_features(
    df: Frame,
    temperature_col: Optional[str] = None,
    precipitation_col: Optional[str] = None,
    humidity_col: Optional[str] = None,
) -> Frame:
    """
    Create weather-related features if weather data is available.

    Args:
        df: Input Polars DataFrame
        temperature_col: Name of temperature column
        precipitation_col: Name of precipitation column
        humidity_col: Name of humidity column

    Returns:
        Polars DataFrame with weather-derived features
    """
    if isinstance(df, pl.LazyFrame):
        features = df.collect()
    else:
        features = df.clone()

    exprs = []

    # Temperature features
    if temperature_col and temperature_col in features.columns:
        temp_col = pl.col(temperature_col)

        # Temperature-based features
        exprs.append(temp_col.rolling_mean(window_size=3).alias("temp_ma_3"))
        exprs.append(temp_col.rolling_mean(window_size=7).alias("temp_ma_7"))
        exprs.append(
            (
                temp_col.rolling_max(window_size=7)
                - temp_col.rolling_min(window_size=7)
            ).alias("temp_range_7")
        )

        # Growing degree days (assuming base temp of 10°C)
        exprs.append(((temp_col - 10).clip(lower_bound=0)).cum_sum().alias("gdd"))

        # Freezing days
        exprs.append((temp_col < 0).cast(pl.Int64).alias("is_freezing"))

    # Precipitation features
    if precipitation_col and precipitation_col in features.columns:
        precip_col = pl.col(precipitation_col)

        # Cumulative precipitation
        exprs.append(precip_col.rolling_sum(window_size=7).alias("precip_cumsum_7"))
        exprs.append(precip_col.rolling_sum(window_size=14).alias("precip_cumsum_14"))
        exprs.append(precip_col.rolling_sum(window_size=30).alias("precip_cumsum_30"))

        # Days since last rain (simplified - complex groupby operation)
        # For now, create a simple indicator
        exprs.append((precip_col > 1.0).cast(pl.Int64).alias("is_rainy_day"))

    # Humidity features
    if humidity_col and humidity_col in features.columns:
        humidity_col_expr = pl.col(humidity_col)

        # Humidity statistics
        exprs.append(
            humidity_col_expr.rolling_mean(window_size=3).alias("humidity_ma_3")
        )
        exprs.append(
            humidity_col_expr.rolling_mean(window_size=7).alias("humidity_ma_7")
        )
        exprs.append(
            humidity_col_expr.rolling_min(window_size=7).alias("humidity_min_7")
        )
        exprs.append(
            humidity_col_expr.rolling_max(window_size=7).alias("humidity_max_7")
        )

    # Combined weather indices
    if (
        temperature_col
        and precipitation_col
        and temperature_col in features.columns
        and precipitation_col in features.columns
    ):
        temp_col = pl.col(temperature_col)
        precip_col = pl.col(precipitation_col)

        # Simple drought index (high temp, low precip)
        temp_mean = features[temperature_col].mean()
        temp_std = features[temperature_col].std()
        precip_mean = features[precipitation_col].mean()
        precip_std = features[precipitation_col].std()

        exprs.append(
            (
                (temp_col - temp_mean) / temp_std
                - (precip_col - precip_mean) / precip_std
            ).alias("drought_index")
        )

    if exprs:
        features = features.with_columns(exprs)

    return features


def create_satellite_quality_features(df: Frame) -> Frame:
    """
    Create features related to satellite data quality and reliability.

    Args:
        df: Polars DataFrame with satellite data

    Returns:
        Polars DataFrame with quality-related features
    """
    if "satellite" not in df.columns:
        return df

    if isinstance(df, pl.LazyFrame):
        features = df.collect()
    else:
        features = df.clone()

    sat_col = pl.col("satellite")
    exprs = []

    # Data availability
    exprs.append(sat_col.is_not_null().cast(pl.Int64).alias("satellite_available"))

    # Stability indicators
    exprs.append(sat_col.rolling_std(window_size=3).alias("satellite_stability_3"))
    exprs.append(sat_col.rolling_std(window_size=7).alias("satellite_stability_7"))

    # Change magnitude
    exprs.append(sat_col.diff().abs().alias("satellite_change_abs"))
    exprs.append(
        sat_col.diff()
        .abs()
        .rolling_mean(window_size=3)
        .alias("satellite_change_abs_ma3")
    )

    # Outlier indicators
    sat_valid = features.filter(sat_col.is_not_null())
    if sat_valid.height > 30:
        q99 = sat_valid["satellite"].quantile(0.99)
        q01 = sat_valid["satellite"].quantile(0.01)
        exprs.append((sat_col > q99).cast(pl.Int64).alias("satellite_outlier_high"))
        exprs.append((sat_col < q01).cast(pl.Int64).alias("satellite_outlier_low"))

    if exprs:
        features = features.with_columns(exprs)

    return features


def select_features(
    df: Frame,
    target_col: str = "in_situ",
    correlation_threshold: float = 0.05,
    max_features: int = 50,
) -> List[str]:
    """
    Select the most relevant features for prediction.

    Args:
        df: Polars DataFrame with features and target
        target_col: Name of target column
        correlation_threshold: Minimum correlation with target
        max_features: Maximum number of features to select

    Returns:
        List of selected feature names
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found")

    # Get numeric columns (exclude target)
    numeric_cols = [
        col
        for col in df.columns
        if col != target_col and df[col].dtype in [pl.Int64, pl.Float64]
    ]

    if not numeric_cols:
        logger.warning("No numeric columns found for feature selection")
        return []

    # Calculate correlations with target using Polars
    correlations = {}
    target_series = df[target_col]

    for col in numeric_cols:
        # Calculate correlation
        corr = df.select([pl.corr(col, target_col).alias("corr")])["corr"][0]

        if corr is not None:
            correlations[col] = abs(corr)

    # Filter by correlation threshold and sort
    significant_features = [
        col
        for col, corr in sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        if corr >= correlation_threshold
    ]

    # Limit number of features
    selected_features = significant_features[:max_features]

    logger.info(
        f"Selected {len(selected_features)} features out of {len(numeric_cols)} total"
    )

    return selected_features


def create_interaction_features(
    df: Frame, feature_pairs: List[Tuple[str, str]]
) -> Frame:
    """
    Create interaction features between specified feature pairs.

    Args:
        df: Input Polars DataFrame
        feature_pairs: List of tuples specifying feature pairs to interact

    Returns:
        Polars DataFrame with interaction features
    """
    if isinstance(df, pl.LazyFrame):
        features = df.collect()
    else:
        features = df.clone()

    exprs = []

    for feat1, feat2 in feature_pairs:
        if feat1 in features.columns and feat2 in features.columns:
            feat1_col = pl.col(feat1)
            feat2_col = pl.col(feat2)

            # Multiplicative interaction
            exprs.append((feat1_col * feat2_col).alias(f"{feat1}_x_{feat2}"))

            # Ratio (avoid division by zero)
            exprs.append(
                (feat1_col / feat2_col.replace(0, None)).alias(f"{feat1}_div_{feat2}")
            )

            # Difference
            exprs.append((feat1_col - feat2_col).alias(f"{feat1}_minus_{feat2}"))

    if exprs:
        features = features.with_columns(exprs)

    return features
