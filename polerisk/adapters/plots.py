"""
Adapter for matplotlib and plotting libraries.

This module provides conversion from Polars to pandas for plotting libraries
that expect pandas DataFrames. All plotting code should use this single
conversion point.
"""

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

import polars as pl
from typing import Optional


def to_pandas(df: pl.DataFrame) -> "pd.DataFrame":
    """
    Convert Polars DataFrame to pandas DataFrame for plotting.
    
    This is the single point of pandas conversion for plotting code.
    All matplotlib/plotting code should use this function.
    
    Args:
        df: Polars DataFrame to convert
        
    Returns:
        pandas DataFrame
        
    Raises:
        ImportError: if pandas is not installed
    """
    if not PANDAS_AVAILABLE:
        raise ImportError(
            "pandas is required for plotting. Install with: pip install polerisk[plots]"
        )
    
    return df.to_pandas()


__all__ = ["to_pandas", "PANDAS_AVAILABLE"]

