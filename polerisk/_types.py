"""
Type aliases for Polars DataFrames.

This module provides consistent type aliases for Polars DataFrames and LazyFrames
throughout the codebase.
"""

import polars as pl

# Type aliases for Polars frames
Frame = pl.DataFrame
LFrame = pl.LazyFrame

__all__ = ["Frame", "LFrame"]

