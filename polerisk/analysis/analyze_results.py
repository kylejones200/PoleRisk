#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analysis utilities for soil moisture results.

Now uses Polars for data loading and adapters for plotting.
"""

import os
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

import logging

from .._types import Frame
from ..adapters.plots import to_pandas_for_plots

logger = logging.getLogger(__name__)


def load_results(filepath: Path) -> Frame:
    """Load the match results from the output file.

    Args:
        filepath: Path to the results file

    Returns:
        Polars DataFrame with results
    """
    # Read the results file using Polars
    df = pl.scan_csv(
        str(filepath),
        separator=r"\s+",
        has_header=False,
        new_columns=["date", "in_situ", "satellite"],
        null_values=["NaN", "nan", "NA"],
        try_parse_dates=False,  # We'll parse dates manually
    )

    # Convert date to datetime and sort
    df = (
        df.with_columns(
            pl.col("date")
            .cast(pl.Utf8)
            .str.strptime(pl.Datetime, "%Y%m%d", strict=False)
            .alias("date")
        )
        .sort("date")
        .collect()
    )

    return df


def plot_results(df: Frame, output_file: Optional[Path] = None):
    """Plot the in-situ and satellite soil moisture data.

    Args:
        df: Polars DataFrame with results
        output_file: Optional path to save the plot
    """
    # Convert to pandas for matplotlib (adapter boundary)
    df_pd = to_pandas_for_plots(df)

    plt.figure(figsize=(12, 6))

    # Plot in-situ data
    plt.plot(df_pd["date"], df_pd["in_situ"], "b-", label="In-situ", marker="o")

    # Plot satellite data
    plt.plot(
        df_pd["date"], df_pd["satellite"], "r--", label="Satellite (LPRM)", marker="x"
    )

    # Add labels and title
    plt.title("Comparison of In-situ and Satellite Soil Moisture")
    plt.ylabel("Soil Moisture (m³/m³)")
    plt.xlabel("Date")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save or show the plot
    if output_file:
        plt.savefig(str(output_file), dpi=300, bbox_inches="tight")
        logger.debug(f"Plot saved to {output_file}")
    else:
        plt.show()


def calculate_statistics(df: Frame):
    """Calculate and print basic statistics about the results.

    Args:
        df: Polars DataFrame with results
    """
    logger.debug("\n=== Statistics ===")
    logger.debug(f"Total number of days: {df.height}")
    logger.debug(f"Days with in-situ data: {df['in_situ'].count()}")
    logger.debug(f"Days with satellite data: {df['satellite'].count()}")

    # Days with both measurements using Polars
    valid_data = df.filter(
        pl.col("in_situ").is_not_null() & pl.col("satellite").is_not_null()
    )
    logger.debug(f"Days with both in-situ and satellite data: {valid_data.height}")

    # Calculate correlation (only for days with both measurements)
    if valid_data.height > 1:
        # Convert to numpy for correlation calculation
        in_situ_vals = valid_data["in_situ"].to_numpy()
        satellite_vals = valid_data["satellite"].to_numpy()
        corr = np.corrcoef(in_situ_vals, satellite_vals)[0, 1]
        logger.debug(f"\nCorrelation between in-situ and satellite: {corr:.3f}")

    # Basic statistics using Polars
    logger.debug("\nIn-situ statistics:")
    in_situ_stats = df["in_situ"].describe()
    logger.debug(in_situ_stats)

    logger.debug("\nSatellite statistics:")
    satellite_stats = df["satellite"].describe()
    logger.debug(satellite_stats)


def main():
    # Path to the results file
    results_file = Path("Output") / "match_results.txt"

    # Load the results
    df = load_results(results_file)

    # Print the first few rows
    logger.debug("First few rows of results:")
    logger.debug(df.head())

    # Calculate and print statistics
    calculate_statistics(df)

    # Create output directory if it doesn't exist
    os.makedirs("Analysis", exist_ok=True)

    # Generate and save the plot
    plot_file = Path("Analysis") / "soil_moisture_comparison.png"
    plot_results(df, output_file=plot_file)

    # Save the results to a CSV file for further analysis using Polars
    csv_file = Path("Analysis") / "soil_moisture_data.csv"
    df.write_csv(csv_file)
    logger.debug(f"\nResults saved to {csv_file}")


if __name__ == "__main__":
    main()
