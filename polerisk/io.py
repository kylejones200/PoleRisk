"""
Unified I/O operations for Polars DataFrames.

This module centralizes all file I/O operations, preferring Parquet as the
internal format for performance and type preservation.
"""

import polars as pl
from pathlib import Path
from typing import Union, Optional
from ._convert import to_lf, to_df
from ._types import Frame, LFrame

logger = None
try:
    import logging
    logger = logging.getLogger(__name__)
except ImportError:
    pass


def load_table(path_or_obj: Union[str, Path, pl.LazyFrame, pl.DataFrame]) -> pl.LazyFrame:
    """
    Load a table from a file path or convert an existing frame to LazyFrame.
    
    This is the primary entry point for loading data into the polerisk system.
    All internal code should use this function for data loading.
    
    Args:
        path_or_obj: File path (str or Path) or existing Polars frame
        
    Returns:
        LazyFrame ready for transformations
    """
    return to_lf(path_or_obj)


def write_table(
    df_or_lf: Union[pl.DataFrame, pl.LazyFrame],
    path: Union[str, Path],
    format: str = "parquet",
) -> None:
    """
    Write a DataFrame or LazyFrame to disk.
    
    Prefers Parquet format by default for performance and type preservation.
    Supports CSV for compatibility.
    
    Args:
        df_or_lf: DataFrame or LazyFrame to write
        path: Output file path
        format: Output format, "parquet" (default) or "csv"
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Ensure we have a DataFrame (collect if LazyFrame)
    if isinstance(df_or_lf, pl.LazyFrame):
        df = df_or_lf.collect()
    else:
        df = df_or_lf
    
    if format == "parquet":
        df.write_parquet(str(path))
    elif format == "csv":
        df.write_csv(str(path))
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'parquet' or 'csv'.")


__all__ = ["load_table", "write_table"]

