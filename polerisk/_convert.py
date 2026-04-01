"""
Conversion utilities for Polars DataFrames.

This module provides utilities to convert various input types to Polars LazyFrames
or DataFrames, and to convert Polars DataFrames to numpy arrays for ML libraries.
"""

import polars as pl
import numpy as np
from pathlib import Path
from typing import Union, List, Dict, Any

logger = None
try:
    import logging
    logger = logging.getLogger(__name__)
except ImportError:
    pass


def to_lf(obj: Any) -> pl.LazyFrame:
    """
    Convert various input types to a Polars LazyFrame.
    
    Accepts:
    - pl.LazyFrame: returned as-is
    - pl.DataFrame: converted to LazyFrame
    - dict: single row dict converted to DataFrame then LazyFrame
    - list[dict]: list of dicts converted to DataFrame then LazyFrame
    - path-like: file path, reads based on extension
    
    For file paths:
    - .parquet: uses pl.scan_parquet
    - .csv: uses pl.scan_csv with infer_schema_length and try_parse_dates
    - .json/.ndjson: uses pl.scan_ndjson when possible, otherwise reads and converts
    
    Raises:
        TypeError: if input type is not supported
    """
    if isinstance(obj, pl.LazyFrame):
        return obj
    
    if isinstance(obj, pl.DataFrame):
        return obj.lazy()
    
    if isinstance(obj, dict):
        return pl.DataFrame([obj]).lazy()
    
    if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict):
        return pl.DataFrame(obj).lazy()
    
    if isinstance(obj, (str, Path)):
        path = Path(obj)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        suffix = path.suffix.lower()
        
        if suffix == ".parquet":
            return pl.scan_parquet(str(path))
        
        elif suffix == ".csv":
            return pl.scan_csv(
                str(path),
                infer_schema_length=10000,
                try_parse_dates=True,
            )
        
        elif suffix in (".json", ".ndjson"):
            try:
                return pl.scan_ndjson(str(path))
            except Exception:
                # Fallback: read JSON and convert
                import json
                with open(path, "r") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return pl.DataFrame(data).lazy()
                else:
                    return pl.DataFrame([data]).lazy()
        
        else:
            raise TypeError(f"Unsupported file format: {suffix}")
    
    raise TypeError(f"Cannot convert {type(obj)} to LazyFrame")


def to_df(obj: Any) -> pl.DataFrame:
    """
    Convert various input types to a Polars DataFrame.
    
    This is a convenience wrapper around to_lf() that collects the result.
    """
    return to_lf(obj).collect()


def to_numpy(df: pl.DataFrame, cols: List[str]) -> np.ndarray:
    """
    Convert specified columns from a Polars DataFrame to a numpy array.
    
    Args:
        df: Polars DataFrame
        cols: List of column names to extract
        
    Returns:
        numpy array with shape (n_rows, n_cols)
    """
    return df.select(cols).to_numpy()


__all__ = ["to_lf", "to_df", "to_numpy"]

